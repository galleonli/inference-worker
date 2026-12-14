"""Client overhead check: a routed replay at 150 req/s against four fake engines.

Before renting the GPU machine, this checks that one client process can send
on schedule to four workers on the same host. Four bench/fake_engine.py
engines stand in for vLLM (prefill 15 ms + 0.09 ms per prompt token, 30 ms per
output token, no batching), each with the token-budget worker round5.py
starts. The workload is window seed 21 rescaled to 150 req/s, above the
heaviest formal run (144 req/s). The router runs predicted_wait with seq
accounting and 50 ms polls. Reports send_lateness_ms p50 and p99.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from bench.trace.burstgpt import read_trace
from round5 import replay, write_workload

ENGINE_PORT_BASE = 8101


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-model", required=True)
    parser.add_argument("--b", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    (args.output_dir / "workloads").mkdir(parents=True, exist_ok=True)
    engines = [
        subprocess.Popen([
            sys.executable, "-m", "bench.fake_engine", "--port", str(ENGINE_PORT_BASE + index),
            "--prefill-base-ns", "15000000", "--prefill-ns-per-prompt-token", "90000",
            "--ns-per-output-token", "30000000", "--max-model-len", "32768",
        ])
        for index in range(4)
    ]
    try:
        trace = read_trace(Path("data/BurstGPT_1.csv"))
        path = write_workload(trace, 21, 150, args.output_dir / "workloads")
        replay(
            "overhead-seed21-rate150", path, "predicted_wait", "seq", 50, 0,
            [f"http://127.0.0.1:{ENGINE_PORT_BASE + index}" for index in range(4)],
            args.step_model, args.b, 1, args.output_dir,
        )
    finally:
        for engine in engines:
            engine.terminate()
            engine.wait()
    summary = json.loads(
        (args.output_dir / "overhead-seed21-rate150.json").read_text()
    )["summary"]
    for key in ("p50_send_lateness_ms", "p99_send_lateness_ms", "p50_decision_us",
                "p99_decision_us", "max_decision_us", "status_counts"):
        print(key, summary[key])


if __name__ == "__main__":
    main()
