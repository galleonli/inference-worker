"""Phase B2 checks against a running vllm serve on 127.0.0.1:8000."""

import http.client
import json
import random
import socket
import sys
import time
from threading import Event

sys.path.insert(0, "/root/inference-worker")
from src.worker.engine import VllmExecutor  # noqa: E402
from src.worker.state import Attempt, ExecutionLimits  # noqa: E402

MODEL = "Qwen/Qwen2.5-7B-Instruct"
rng = random.Random(1)


def body(prompt_tokens, output_tokens):
    return json.dumps({
        "model": MODEL, "prompt": [rng.randrange(1000, 30000) for _ in range(prompt_tokens)],
        "max_tokens": output_tokens, "min_tokens": output_tokens, "ignore_eos": True,
        "stream": True, "stream_options": {"include_usage": True},
    })


def open_stream(prompt_tokens, output_tokens):
    connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=600)
    connection.request("POST", "/v1/completions", body(prompt_tokens, output_tokens),
                       {"Content-Type": "application/json"})
    return connection


def metrics():
    connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=10)
    connection.request("GET", "/metrics")
    text = connection.getresponse().read().decode()
    values = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name_labels, value = line.rsplit(" ", 1)
        name = name_labels.split("{", 1)[0]
        if name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            values[name] = values.get(name, 0) + float(value)
        if name == "vllm:request_success_total":
            values[name_labels] = float(value)
    return values


def wait_for(predicate, timeout_s):
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        current = metrics()
        if predicate(current):
            return time.monotonic() - start, current
        time.sleep(0.2)
    return None, metrics()


def check_parameters():
    print("== parameters and usage")
    for prompt_tokens, output_tokens in [(37, 23), (1000, 200), (1, 1), (3000, 1)]:
        connection = open_stream(prompt_tokens, output_tokens)
        response = connection.getresponse()
        chunks, usage = 0, None
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("choices"):
                chunks += 1
            if chunk.get("usage"):
                usage = chunk["usage"]
        connection.close()
        print(f"requested prompt={prompt_tokens} output={output_tokens} status={response.status}"
              f" usage={usage} choice_chunks={chunks}")
    executor = VllmExecutor("http://127.0.0.1:8000", MODEL)
    payload = json.dumps({"prompt_tokens": 500, "output_tokens": 64}).encode()
    result = json.loads(executor(Attempt("r", "a", "g", "llm-v1", payload, 0),
                                 ExecutionLimits(None, Event())))
    print(f"executor result for prompt=500 output=64: {result}")


def check_running_abort():
    print("== running request aborted on disconnect")
    before = metrics()
    connection = open_stream(100, 4000)
    response = connection.getresponse()
    for _ in range(5):
        response.readline()
    running_s, current = wait_for(lambda m: m["vllm:num_requests_running"] >= 1, 10)
    print(f"running before close: {current['vllm:num_requests_running']}")
    connection.sock.shutdown(socket.SHUT_RDWR)
    connection.close()
    seconds, current = wait_for(lambda m: m["vllm:num_requests_running"] == 0, 30)
    print(f"running reached 0 after close: {seconds} s")
    for key, value in current.items():
        if key.startswith("vllm:request_success_total") and value != before.get(key, 0):
            print(f"  {key}: {before.get(key, 0)} -> {value}")


def check_waiting_abort():
    print("== waiting requests aborted on disconnect")
    before = metrics()
    connections = [open_stream(4000, 2000) for _ in range(60)]
    seconds, current = wait_for(lambda m: m["vllm:num_requests_waiting"] >= 10, 60)
    print(f"after {seconds} s: running={current['vllm:num_requests_running']}"
          f" waiting={current['vllm:num_requests_waiting']}")
    for connection in connections:
        connection.sock.shutdown(socket.SHUT_RDWR)
        connection.close()
    seconds, current = wait_for(
        lambda m: m["vllm:num_requests_running"] + m["vllm:num_requests_waiting"] == 0, 60,
    )
    print(f"running+waiting reached 0 after close: {seconds} s;"
          f" running={current['vllm:num_requests_running']}"
          f" waiting={current['vllm:num_requests_waiting']}")
    for key, value in current.items():
        if key.startswith("vllm:request_success_total") and value != before.get(key, 0):
            print(f"  {key}: {before.get(key, 0)} -> {value}")


check_parameters()
check_running_abort()
check_waiting_abort()
