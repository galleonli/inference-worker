"""Round 5 driver: routed replays across four engines, each with its own worker.

The engines are already serving (start_engines.sh). For every run the driver
starts four fresh token-budget workers with calibration, one in front of each
engine, replays the workload through bench.multi.replay, and stops the
workers, so no run inherits another's records or calibration samples. A run
whose report already exists is skipped, so the driver can be rerun after an
interruption.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from bench.trace.burstgpt import read_trace
from common5 import QUEUE_CAPACITY, REPLICAS, runs, sha256, slots, workload

LATENCY_MODEL = "bench/results/2026-11-30-rtx4090/calibration-seed114/latency_model.json"
WORKER_PORT_BASE = 50061


def start_workers(engine_urls, step_model, budget, session, log_dir: Path) -> list:
    """Start one worker per engine and return once each is listening."""
    workers = []
    for index, engine_url in enumerate(engine_urls):
        log = (log_dir / f"worker-{index}.log").open("w")
        worker = subprocess.Popen(
            [
                sys.executable, "-m", "src.worker.server",
                "--address", f"127.0.0.1:{WORKER_PORT_BASE + index}",
                "--worker-id", f"worker-{index}", "--session", str(session),
                "--slots", str(slots(budget)), "--queue-capacity", str(QUEUE_CAPACITY),
                "--record-capacity", "16384", "--retention-seconds", "60",
                "--policy", "token-budget", "--step-model", step_model,
                "--tokens-per-step", str(budget), "--calibrate",
                "--engine-url", engine_url, "--latency-model", LATENCY_MODEL,
            ],
            stdout=subprocess.PIPE, stderr=log, text=True,
        )
        # The server prints one line once it listens.
        line = worker.stdout.readline()
        if "listening" not in line:
            raise RuntimeError(f"worker {index} did not start: {line!r}")
        workers.append(worker)
    return workers


def stop_workers(workers) -> None:
    for worker in workers:
        worker.terminate()
    for worker in workers:
        worker.wait(timeout=30)


def replay(name, workload_path, strategy, accounting, poll_interval_ms, seed,
           engine_urls, step_model, budget, session, output_dir: Path) -> None:
    """Run one routed replay with fresh workers; write <name>.json and <name>-requests.csv."""
    log_dir = output_dir / "worker-logs" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    workers = start_workers(engine_urls, step_model, budget, session, log_dir)
    try:
        command = [
            sys.executable, "-m", "bench.multi.replay",
            "--workload", str(workload_path),
            "--output", str(output_dir / f"{name}.partial.json"),
            "--request-timings", str(output_dir / f"{name}-requests.csv"),
            "--session", str(session), "--strategy", strategy, "--accounting", accounting,
            "--poll-interval-ms", str(poll_interval_ms), "--seed", str(seed),
            *(f"--replica=worker-{index}=127.0.0.1:{WORKER_PORT_BASE + index}"
              for index in range(len(engine_urls))),
        ]
        if strategy == "predicted_wait":
            command += ["--step-model", step_model, "--tokens-per-step", str(budget)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    finally:
        stop_workers(workers)
    # The per-request results are in the CSV already; the JSON keeps the rest.
    partial = output_dir / f"{name}.partial.json"
    report = json.loads(partial.read_text())
    del report["results"]
    (output_dir / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    partial.unlink()


def write_workload(trace, seed, rate, directory: Path) -> Path:
    """Write the workload for (seed, rate) once and return its path."""
    path = directory / f"seed{seed}-rate{rate:g}.json"
    if not path.exists():
        _, content = workload(trace, seed, rate)
        path.write_bytes(content)
        print(f"workload {path.name} sha256 {sha256(content)}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-url", action="append", required=True, help="one per engine")
    parser.add_argument("--b", type=int, required=True, help="tokens per step, B*")
    parser.add_argument("--step-model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.engine_url) != REPLICAS:
        parser.error(f"give {REPLICAS} --engine-url")
    (args.output_dir / "workloads").mkdir(parents=True, exist_ok=True)
    trace = read_trace(Path("data/BurstGPT_1.csv"))
    for session, run in enumerate(runs(), start=1):
        if (args.output_dir / f"{run.name}.json").exists():
            continue
        path = write_workload(trace, run.seed, run.rate, args.output_dir / "workloads")
        print(f"== {session} {run.name}", flush=True)
        replay(
            run.name, path, run.strategy, run.accounting, run.poll_interval_ms, run.repeat,
            args.engine_url, args.step_model, args.b, session, args.output_dir,
        )


if __name__ == "__main__":
    main()
