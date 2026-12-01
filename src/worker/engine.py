"""Engine executor for llm-v1: a streaming client of vllm serve's /v1/completions."""

from collections.abc import Callable
from contextlib import suppress
import http.client
import json
import random
import secrets
import socket
from threading import Event, Thread
from time import monotonic_ns
from urllib.parse import urlsplit

from .llm import LlmResult, decode_request
from .state import Attempt, ExecutionLimits


# Prompt token IDs are drawn from this range. Every tokenizer this worker
# targets has ordinary, non-special tokens throughout it.
PROMPT_TOKEN_IDS = range(1_000, 30_000)
CONNECT_TIMEOUT_S = 5


class EngineError(RuntimeError):
    """The engine refused the request or broke off the stream."""


class ExecutionStopped(RuntimeError):
    """The executor closed the stream because the RPC ended or the first token was late."""


class VllmExecutor:
    """Runs llm-v1 attempts on an OpenAI-compatible completions server such as vllm serve.

    Each attempt is one streaming request with exactly prompt_tokens prompt
    tokens, and max_tokens = min_tokens = output_tokens with ignore_eos, so
    the engine generates exactly output_tokens tokens.
    """

    def __init__(self, engine_url: str, model: str):
        parts = urlsplit(engine_url)
        self._host = parts.hostname
        self._port = parts.port or 80
        self._model = model
        # A new salt per worker process gives every attempt a prompt that
        # shares no prefix with any other, even across runs against one
        # engine, so prefix caching never shortens prefill.
        self._salt = secrets.token_hex(8)

    def __call__(self, attempt: Attempt, limits: ExecutionLimits) -> bytes:
        """Stream one attempt and return its encoded LlmResult.

        Raises EngineError for an engine failure, and ExecutionStopped when the
        RPC ended or no token arrived by the deadline.
        """
        # Taken first, so token times count from as close to the state's start as possible.
        started_ns = monotonic_ns()
        request = decode_request(attempt.payload)
        rng = random.Random(f"{self._salt}:{attempt.attempt_id}")
        body = json.dumps({
            "model": self._model,
            "prompt": [rng.choice(PROMPT_TOKEN_IDS) for _ in range(request.prompt_tokens)],
            "max_tokens": request.output_tokens,
            "min_tokens": request.output_tokens,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        first_token = Event()
        connection = http.client.HTTPConnection(self._host, self._port, timeout=CONNECT_TIMEOUT_S)
        try:
            connection.connect()
            # Gaps between tokens are unbounded while the engine is busy.
            connection.sock.settimeout(None)
            Thread(
                target=_close_when_stopped, args=(connection.sock, limits, first_token),
                name=f"engine-watch-{attempt.attempt_id}", daemon=True,
            ).start()
            connection.request(
                "POST", "/v1/completions", body, {"Content-Type": "application/json"},
            )
            return _read_stream(
                connection.getresponse(), started_ns, first_token, limits.first_output,
            ).encode()
        except (OSError, http.client.HTTPException, EngineError) as error:
            # A stream the watcher shut down fails like a broken one, so say why it stopped.
            stop_reason = _stop_reason(limits, first_token_seen=first_token.is_set())
            if stop_reason is not None:
                raise ExecutionStopped(stop_reason) from error
            if isinstance(error, EngineError):
                raise
            raise EngineError(f"engine connection failed: {error}") from error
        finally:
            connection.close()


def _read_stream(
    response, started_ns: int, first_token: Event, first_output: Callable[[], None] | None,
) -> LlmResult:
    """Read server-sent events until [DONE] and return what was measured.

    Sets first_token and calls first_output, if given, when the first token arrives.
    """
    if response.status != 200:
        detail = response.read(500).decode(errors="replace")
        raise EngineError(f"engine returned HTTP {response.status}: {detail}")
    first_token_ns = last_token_ns = output_tokens = None
    for line in response:
        if not line.startswith(b"data: "):
            continue
        data = line[len(b"data: "):].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise EngineError(f"engine stream error: {chunk['error']}")
        if chunk.get("choices"):
            last_token_ns = monotonic_ns() - started_ns
            if first_token_ns is None:
                first_token_ns = last_token_ns
                first_token.set()
                if first_output is not None:
                    first_output()
        if chunk.get("usage"):
            output_tokens = chunk["usage"]["completion_tokens"]
    else:
        raise EngineError("the stream ended without [DONE]")
    if first_token_ns is None or output_tokens is None:
        raise EngineError("the stream had no tokens or no usage report")
    return LlmResult(first_token_ns, last_token_ns, output_tokens)


def _close_when_stopped(sock: socket.socket, limits: ExecutionLimits, first_token: Event) -> None:
    """Shut the engine connection down once the attempt must stop.

    That is when the RPC ends, or at the deadline if no token has arrived by
    then. Shutting the socket down wakes the executor thread's blocked read,
    and the engine aborts a request whose client has gone. The server sets
    the cancel event whenever the RPC ends, so this thread outlives the RPC
    by at most a moment.
    """
    cancel_event = limits.cancel_event if limits.cancel_event is not None else Event()
    if limits.deadline_ns is not None:
        timeout_s = max(0, limits.deadline_ns - monotonic_ns()) / 1_000_000_000
        if cancel_event.wait(timeout_s) or not first_token.is_set():
            _shut_down(sock)
            return
    if limits.cancel_event is not None:
        limits.cancel_event.wait()
        _shut_down(sock)


def _shut_down(sock: socket.socket) -> None:
    # The executor may have closed the socket already; that is harmless.
    with suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


def _stop_reason(limits: ExecutionLimits, *, first_token_seen: bool) -> str | None:
    """Return why the attempt had to stop, or None if it did not have to."""
    if limits.cancel_event is not None and limits.cancel_event.is_set():
        return "the RPC ended"
    if (
        not first_token_seen and limits.deadline_ns is not None
        and monotonic_ns() >= limits.deadline_ns
    ):
        return "no token arrived by the first-token deadline"
    return None
