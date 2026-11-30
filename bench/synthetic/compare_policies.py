"""Compare admission policies by replaying the same BurstGPT workloads.

For every (rate, seed) pair this writes one workload file, then replays that
file once per policy against a fresh Worker process, so all policies see
byte-identical input. The seed picks the trace window. Each run becomes one
CSV row with goodput, latency percentiles, the rejection rate, the transport
error and timeout counts, and the count of each rejection reason. A row with
transport errors is not usable: some requests never reached the policy.
"""

import argparse
import asyncio
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from bench.synthetic.replay import replay
from bench.trace.burstgpt import TraceRequest, build_workload, read_trace, select_window


ROOT = Path(__file__).resolve().parents[2]
POLICIES = ["fifo", "work-cap", "deadline"]
SUMMARY_FIELDS = [
    "request_count", "goodput_per_second", "p95_success_latency_ms",
    "p99_success_latency_ms", "rejection_rate",
]
STATUS_FIELDS = ["transport_error", "timeout"]


def pick_start_s(trace: list[TraceRequest], duration_s: float, seed: int) -> float:
    """Return a window start drawn from seed, with the whole window inside the trace."""
    first_s = trace[0].timestamp_s
    last_s = trace[-1].timestamp_s
    if last_s - first_s < duration_s:
        raise ValueError("the trace is shorter than the window")
    return random.Random(seed).uniform(first_s, last_s - duration_s)


def write_workloads(
    trace: list[TraceRequest], args: argparse.Namespace,
) -> list[tuple[float, int, Path]]:
    """Write one workload file per (rate, seed) next to the CSV output.

    Returns (rate, seed, path) for each file. Raises ValueError for an empty
    window or a trace shorter than the window.
    """
    workloads = []
    for seed in args.seeds:
        start_s = pick_start_s(trace, args.duration_s, seed)
        window = select_window(trace, start_s, args.duration_s)
        for rate in args.rates:
            workload = build_workload(
                window, start_s=start_s, duration_s=args.duration_s,
                rate_per_second=rate, ns_per_prompt_token=args.ns_per_prompt_token,
                ns_per_output_token=args.ns_per_output_token, timeout_ms=args.timeout_ms,
            )
            path = args.output.with_name(f"{args.output.stem}-rate{rate:g}-seed{seed}.json")
            path.write_text(json.dumps(workload, indent=2) + "\n", encoding="utf-8")
            workloads.append((rate, seed, path))
    return workloads


def run_policy(policy: str, workload_path: Path, args: argparse.Namespace) -> dict:
    """Replay one workload file against a new Worker running policy.

    Returns the summary fields and rejection reason counts for one CSV row.
    """
    command = [
        sys.executable, "-m", "src.worker.server", "--address", "127.0.0.1:0",
        "--slots", str(args.slots), "--queue-capacity", str(args.queue_capacity),
        "--policy", policy, "--max-queued-work-ms", str(args.max_queued_work_ms),
    ]
    content = workload_path.read_bytes()
    worker = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        # The Worker prints "<id> session=<n> listening on <host>:<port>" once ready.
        ready_line = worker.stdout.readline()
        if not ready_line:
            raise RuntimeError(f"the {policy} Worker exited before listening")
        address = ready_line.split()[-1]
        report = asyncio.run(replay(json.loads(content), address))
    finally:
        worker.terminate()
        worker.wait(timeout=10)
    summary = report["summary"]
    return {
        "policy": policy,
        "workload_sha256": hashlib.sha256(content).hexdigest(),
        **{field: summary[field] for field in SUMMARY_FIELDS},
        **{status: summary["status_counts"].get(status, 0) for status in STATUS_FIELDS},
        **summary["rejection_reasons"],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows with one column per rejection reason seen in any run."""
    fields = [
        "policy", "rate_per_second", "seed", "workload_sha256",
        *SUMMARY_FIELDS, *STATUS_FIELDS,
    ]
    reasons = set()
    for row in rows:
        reasons |= row.keys() - set(fields)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields + sorted(reasons), restval=0)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="CSV file")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--rates", nargs="+", type=float, default=[2, 4, 8])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--duration-s", type=float, default=600)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--queue-capacity", type=int, default=4)
    parser.add_argument("--max-queued-work-ms", type=int, default=1000)
    parser.add_argument("--ns-per-prompt-token", type=int, default=100_000)
    parser.add_argument("--ns-per-output-token", type=int, default=1_000_000)
    parser.add_argument("--timeout-ms", type=int, default=10_000)
    args = parser.parse_args()
    if args.duration_s <= 0 or min(args.rates) <= 0:
        parser.error("--duration-s and every rate must be positive")
    try:
        workloads = write_workloads(read_trace(args.trace), args)
    except (KeyError, ValueError) as error:
        parser.error(f"cannot build workloads: {error}")

    rows = []
    for rate, seed, path in workloads:
        for policy in args.policies:
            row = run_policy(policy, path, args)
            rows.append({"rate_per_second": rate, "seed": seed, **row})
            goodput = row["goodput_per_second"]
            print(f"{policy} rate={rate:g} seed={seed}: goodput {goodput:.2f}/s")
            if row["transport_error"]:
                print(
                    f"WARNING: {policy} rate={rate:g} seed={seed} had "
                    f"{row['transport_error']} transport errors; this row is not usable",
                    file=sys.stderr,
                )
    write_csv(args.output, rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
