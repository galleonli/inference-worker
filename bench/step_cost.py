"""Measure engine steps directly from the gaps between streamed tokens.

Run it against vllm serve started with its default flags. For each grid point
(N, C, L), N requests with C-token prompts decode together. Once every one of
them has its first token and 20 more, one request with an L-token prompt and a
single output token is injected. Its prompt fits in one step (L + N is within
the default budget of 2048 tokens), so every decoding stream sees one longer
gap between two tokens: the duration of the step that decoded N requests and
prefilled L tokens. The point's value is the longest gap each stream shows
after the injection, as a median over the N streams. With L = 0 nothing is
injected, and the value is the median over streams of each stream's median
gap over its last 20 tokens. Each point is measured --repeats times and the
median kept, together with the step's context tokens: the decoding requests'
prompt tokens plus the tokens they had generated when the step ran.

This rests on the engine sending one token per streamed chunk, as vLLM does
with its default --stream-interval of 1. The script checks that first, on
--check-streams requests run to completion, and stops if any chunk carried
more than one token. Points whose decoding requests would fill more than
80% of the KV cache, N * (C + output tokens), are skipped; the KV cache size
is read from the engine's log line "GPU KV cache size: <n> tokens".

step_cost.json holds every point, the skipped ones, and the KV cache size;
bench/sim/fit_cost.py fits the engine cost model to it.
"""

import argparse
from contextlib import suppress
import http.client
import json
from pathlib import Path
import random
import re
import secrets
import socket
import statistics
from threading import Condition, Thread
from time import monotonic_ns
from urllib.parse import urlsplit

from bench import engine_metrics
from src.worker.engine import PROMPT_TOKEN_IDS


TOKENS_BEFORE_INJECTION = 20
# Tokens each stream must get after the injected request's first token, so
# that the longer gap has certainly ended.
TOKENS_AFTER_INJECTION = 3
KV_CACHE_SHARE = 0.8
KV_CACHE_LINE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")


def kv_cache_tokens(log_text: str) -> int:
    """Return the KV cache size an engine log reports. Raises ValueError if it has none."""
    match = KV_CACHE_LINE.search(log_text)
    if match is None:
        raise ValueError("the log has no 'GPU KV cache size' line")
    return int(match.group(1).replace(",", ""))


def fits_kv_cache(count: int, prompt_tokens: int, output_tokens: int, capacity: int) -> bool:
    """Return whether count requests of this size use at most KV_CACHE_SHARE of the cache."""
    return count * (prompt_tokens + output_tokens) <= KV_CACHE_SHARE * capacity


def gaps(times: list[int]) -> list[int]:
    return [later - earlier for earlier, later in zip(times, times[1:])]


def injected_step_ns(streams: list[list[int]], injected_ns: int) -> float:
    """Return the median over streams of each stream's longest gap ending after injected_ns."""
    longest = []
    for times in streams:
        longest.append(max(
            later - earlier for earlier, later in zip(times, times[1:]) if later > injected_ns
        ))
    return statistics.median(longest)


def decode_step_ns(streams: list[list[int]], tokens: int) -> float:
    """Return the median over streams of each stream's median gap over its last tokens."""
    return statistics.median(statistics.median(gaps(times[-tokens - 1:])) for times in streams)


class Stream:
    """One streamed completion whose token arrival times are recorded as they come.

    stop() shuts the connection down, which makes the engine abort the request.
    """

    def __init__(self, engine_url: str, model: str, prompt: list[int], output_tokens: int,
                 condition: Condition):
        parts = urlsplit(engine_url)
        self.times: list[int] = []
        self.completion_tokens: int | None = None
        self.error: str | None = None
        self.done = False
        self._condition = condition
        self._connection = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=30)
        self._body = json.dumps({
            "model": model, "prompt": prompt, "max_tokens": output_tokens,
            "min_tokens": output_tokens, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True},
        })
        self._thread = Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._connection.connect()
        self._connection.sock.settimeout(None)
        self._thread.start()

    def stop(self) -> None:
        # http.client drops the socket once a response has been read to the end.
        sock = self._connection.sock
        if sock is not None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        self._thread.join()
        self._connection.close()

    def _run(self) -> None:
        try:
            self._connection.request(
                "POST", "/v1/completions", self._body, {"Content-Type": "application/json"},
            )
            response = self._connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}")
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                data = line[len(b"data: "):].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                now_ns = monotonic_ns()
                with self._condition:
                    if chunk.get("choices"):
                        self.times.append(now_ns)
                    if chunk.get("usage"):
                        self.completion_tokens = chunk["usage"]["completion_tokens"]
                    self._condition.notify_all()
        except (OSError, http.client.HTTPException, RuntimeError, ValueError) as error:
            self.error = str(error)
        finally:
            with self._condition:
                self.done = True
                self._condition.notify_all()


class Measurer:
    """Starts streams against one engine with prompts that share no prefix."""

    def __init__(self, engine_url: str, model: str, output_tokens: int):
        self.engine_url = engine_url
        self.model = model
        self.output_tokens = output_tokens
        self.condition = Condition()
        self._rng = random.Random(secrets.token_hex(8))

    def stream(self, prompt_tokens: int, output_tokens: int) -> Stream:
        prompt = [self._rng.choice(PROMPT_TOKEN_IDS) for _ in range(prompt_tokens)]
        stream = Stream(self.engine_url, self.model, prompt, output_tokens, self.condition)
        stream.start()
        return stream

    def wait_for(self, predicate) -> None:
        with self.condition:
            self.condition.wait_for(predicate)

    def check_one_token_per_chunk(self, count: int, output_tokens: int) -> None:
        """Run count requests to completion; raise SystemExit if a chunk held several tokens."""
        streams = [self.stream(8, output_tokens) for _ in range(count)]
        self.wait_for(lambda: all(stream.done for stream in streams))
        for stream in streams:
            stream.stop()
        for stream in streams:
            if stream.error or stream.completion_tokens != output_tokens:
                raise SystemExit(f"check request failed: {stream.error or 'short output'}")
            if len(stream.times) != stream.completion_tokens:
                raise SystemExit(
                    f"the engine sent {stream.completion_tokens} tokens in {len(stream.times)} "
                    "chunks, so token gaps are not step durations; stopping"
                )

    def measure(self, count: int, context_prompt_tokens: int, prefill_tokens: int) -> dict:
        """Measure one repeat of a grid point and return the step and its context tokens."""
        decoding = [self.stream(context_prompt_tokens, self.output_tokens) for _ in range(count)]
        try:
            self.wait_for(lambda: all(s.times or s.done for s in decoding))
            self._raise_on_error(decoding)
            started = [len(s.times) for s in decoding]
            self.wait_for(lambda: all(
                len(s.times) >= n + TOKENS_BEFORE_INJECTION or s.done
                for s, n in zip(decoding, started)
            ))
            self._raise_on_error(decoding)
            with self.condition:
                generated = sum(len(s.times) for s in decoding)
                streams = [list(s.times) for s in decoding]
            context_tokens = count * context_prompt_tokens + generated
            if prefill_tokens == 0:
                return {"step_ns": decode_step_ns(streams, TOKENS_BEFORE_INJECTION),
                        "context_tokens": context_tokens}
            injected_ns = monotonic_ns()
            injected = self.stream(prefill_tokens, 1)
            self.wait_for(lambda: injected.done)
            injected.stop()
            if injected.error or not injected.times:
                raise SystemExit(f"injected request failed: {injected.error}")
            first_token_ns = injected.times[0]
            self.wait_for(lambda: all(
                sum(t > first_token_ns for t in s.times) >= TOKENS_AFTER_INJECTION or s.done
                for s in decoding
            ))
            self._raise_on_error(decoding)
            with self.condition:
                streams = [list(s.times) for s in decoding]
            return {"step_ns": injected_step_ns(streams, injected_ns),
                    "context_tokens": context_tokens}
        finally:
            for stream in decoding:
                stream.stop()
            engine_metrics.wait_until_idle(self.engine_url)

    def _raise_on_error(self, streams: list[Stream]) -> None:
        for stream in streams:
            if stream.error or (stream.done and len(stream.times) < self.output_tokens):
                raise SystemExit(
                    f"a decoding request failed or ended early: {stream.error or 'short output'}"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="step_cost.json")
    parser.add_argument("--engine-url", required=True)
    parser.add_argument("--engine-log", type=Path, required=True,
                        help="the engine's log, for its KV cache size")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--decoding-counts", nargs="+", type=int, default=[1, 16, 64, 128])
    parser.add_argument("--context-prompt-tokens", nargs="+", type=int, default=[8, 512, 2048])
    parser.add_argument("--prefill-tokens", nargs="+", type=int,
                        default=[0, 128, 256, 512, 1024, 1536])
    parser.add_argument("--output-tokens", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--check-streams", type=int, default=16)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048,
                        help="the engine's budget, which N + L must fit in")
    args = parser.parse_args()
    if min(args.decoding_counts + args.context_prompt_tokens) < 1 or min(args.prefill_tokens) < 0:
        parser.error("counts and prompt lengths must be positive, prefill tokens nonnegative")
    if args.repeats < 1 or args.check_streams < 1:
        parser.error("--repeats and --check-streams must be positive")
    if args.output_tokens < TOKENS_BEFORE_INJECTION + TOKENS_AFTER_INJECTION + 10:
        parser.error("--output-tokens leaves too few tokens around the injection")
    if max(args.decoding_counts) + max(args.prefill_tokens) > args.max_num_batched_tokens:
        parser.error("N + L must fit in one step's budget")
    try:
        capacity = kv_cache_tokens(args.engine_log.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as error:
        parser.error(f"cannot read the KV cache size: {error}")

    measurer = Measurer(args.engine_url, args.model, args.output_tokens)
    measurer.check_one_token_per_chunk(args.check_streams, 64)
    print(f"one token per chunk on {args.check_streams} streams; KV cache {capacity} tokens",
          flush=True)
    points, skipped = [], []
    for count in args.decoding_counts:
        for context_prompt_tokens in args.context_prompt_tokens:
            grid_point = {"decoding_count": count, "context_prompt_tokens": context_prompt_tokens}
            if not fits_kv_cache(count, context_prompt_tokens, args.output_tokens, capacity):
                skipped += [{**grid_point, "prefill_tokens": length}
                            for length in args.prefill_tokens]
                continue
            for length in args.prefill_tokens:
                repeats = [measurer.measure(count, context_prompt_tokens, length)
                           for _ in range(args.repeats)]
                point = {
                    **grid_point, "prefill_tokens": length,
                    "step_ns": statistics.median(r["step_ns"] for r in repeats),
                    "context_tokens": statistics.median(r["context_tokens"] for r in repeats),
                    "repeats": repeats,
                }
                points.append(point)
                print(f"N={count} C={context_prompt_tokens} L={length}: "
                      f"{point['step_ns'] / 1e6:.2f} ms, context {point['context_tokens']:.0f}",
                      flush=True)
    args.output.write_text(json.dumps({
        "kv_cache_tokens": capacity, "kv_cache_share": KV_CACHE_SHARE,
        "output_tokens": args.output_tokens, "repeats": args.repeats,
        "tokens_before_injection": TOKENS_BEFORE_INJECTION,
        "points": points, "skipped": skipped,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
