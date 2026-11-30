"""A stand-in for vllm serve that streams completions at set latencies, without a GPU.

It serves POST /v1/completions with stream=true the way vLLM does: one
server-sent event per output token, a usage event, then [DONE], over chunked
HTTP/1.1. It refuses requests that do not use the parameters the engine
executor relies on, so tests also check the executor's request. Prefill takes
prefill_ns_per_prompt_token * prompt_tokens + prefill_base_ns, and each
further token ns_per_output_token. Requests are served independently, with no
batching, so latency does not grow with load. GET /metrics reports only the
running and waiting request gauges.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Event, Lock, Thread
from time import sleep


class FakeEngine:
    """The stand-in engine at http://127.0.0.1:<port>."""

    def __init__(
        self, *, prefill_ns_per_prompt_token=0, prefill_base_ns=0, ns_per_output_token=0,
        max_model_len=4096, port=0,
    ):
        self.prefill_ns_per_prompt_token = prefill_ns_per_prompt_token
        self.prefill_base_ns = prefill_base_ns
        self.ns_per_output_token = ns_per_output_token
        self.max_model_len = max_model_len
        # Test hooks: each accepted request body is kept, received is set when
        # one arrives, the first token waits for first_token_gate, and aborted
        # is set when a client goes away mid-stream.
        self.requests = []
        self.received = Event()
        self.first_token_gate = Event()
        self.first_token_gate.set()
        self.aborted = Event()
        self.running = 0
        self.waiting = 0
        self._running_lock = Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", port), _handler_for(self))
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def serve(self):
        """Serve requests on the calling thread until stop()."""
        # A short poll interval lets stop() return quickly.
        self._server.serve_forever(poll_interval=0.01)

    def start(self):
        """Serve requests on a background thread."""
        Thread(target=self.serve, name="fake-engine", daemon=True).start()

    def stop(self):
        self.first_token_gate.set()
        self._server.shutdown()
        self._server.server_close()


def request_error(body, max_model_len: int) -> str | None:
    """Return why vLLM would refuse this request, or why the executor should not send it."""
    prompt = body.get("prompt")
    if not isinstance(prompt, list) or not prompt or not all(type(t) is int for t in prompt):
        return "prompt must be a nonempty list of token IDs"
    output_tokens = body.get("max_tokens")
    if type(output_tokens) is not int or output_tokens < 1:
        return "max_tokens must be a positive integer"
    if body.get("min_tokens") != output_tokens or body.get("ignore_eos") is not True:
        return "min_tokens must equal max_tokens, with ignore_eos"
    if body.get("stream") is not True or body.get("stream_options") != {"include_usage": True}:
        return "expected stream with include_usage"
    if not isinstance(body.get("model"), str):
        return "model must be a string"
    if len(prompt) + output_tokens > max_model_len:
        return f"prompt plus max_tokens exceeds the maximum model length {max_model_len}"
    return None


def _handler_for(engine: FakeEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            # One request per connection, as the engine executor sends.
            self.close_connection = True
            if self.path != "/v1/completions":
                self._send_error(404, "unknown path")
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            error = request_error(body, engine.max_model_len)
            if error is not None:
                self._send_error(400, error)
                return
            engine.requests.append(body)
            engine.received.set()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            with engine._running_lock:
                engine.running += 1
            try:
                self._stream(len(body["prompt"]), body["max_tokens"], body["model"])
            except (BrokenPipeError, ConnectionResetError):
                engine.aborted.set()
            finally:
                with engine._running_lock:
                    engine.running -= 1

        def do_GET(self):
            # Only the gauges compare_policies reads; the fake keeps no histograms.
            # waiting is a test hook, since requests here never wait.
            self.close_connection = True
            if self.path != "/metrics":
                self._send_error(404, "unknown path")
                return
            data = (
                f'vllm:num_requests_running{{model_name="fake"}} {engine.running}\n'
                f'vllm:num_requests_waiting{{model_name="fake"}} {engine.waiting}\n'
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, prompt_tokens, output_tokens, model):
            prefill_ns = engine.prefill_ns_per_prompt_token * prompt_tokens + engine.prefill_base_ns
            sleep(prefill_ns / 1e9)
            engine.first_token_gate.wait()
            for index in range(output_tokens):
                if index > 0:
                    sleep(engine.ns_per_output_token / 1e9)
                finish_reason = "length" if index == output_tokens - 1 else None
                self._send_event({
                    "object": "text_completion", "model": model,
                    "choices": [{"index": 0, "text": " t", "finish_reason": finish_reason}],
                    "usage": None,
                })
            self._send_event({
                "object": "text_completion", "model": model, "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens, "completion_tokens": output_tokens,
                    "total_tokens": prompt_tokens + output_tokens,
                },
            })
            self._send_chunk(b"data: [DONE]\n\n")
            self._send_chunk(b"")

        def _send_event(self, data):
            self._send_chunk(b"data: " + json.dumps(data).encode() + b"\n\n")

        def _send_chunk(self, data: bytes):
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def _send_error(self, status, message):
            data = json.dumps({"object": "error", "message": message, "code": status}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prefill-ns-per-prompt-token", type=int, default=0)
    parser.add_argument("--prefill-base-ns", type=int, default=0)
    parser.add_argument("--ns-per-output-token", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    args = parser.parse_args()
    engine = FakeEngine(
        prefill_ns_per_prompt_token=args.prefill_ns_per_prompt_token,
        prefill_base_ns=args.prefill_base_ns, ns_per_output_token=args.ns_per_output_token,
        max_model_len=args.max_model_len, port=args.port,
    )
    print(f"fake engine listening on {engine.url}", flush=True)
    try:
        engine.serve()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
