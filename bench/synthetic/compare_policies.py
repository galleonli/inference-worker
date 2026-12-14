"""Compare worker configurations by replaying the same BurstGPT workloads.

For every (rate, seed) pair this writes one workload file, then replays that
file once per configuration against a fresh Worker process, so all
configurations see byte-identical input. The seed picks the trace window.
Each run becomes one CSV row with goodput, latency percentiles, the count of
each request status, and the count of each rejection reason. A row with
transport errors is not usable: some requests never reached the policy.

For llm-v1 the workers share one engine that is already running at
--engine-url, and rows add TTFT and TPOT percentiles, and the count, share,
and request and token goodput of the requests that met both SLOs. Each run then starts on an idle engine, the
engine's /metrics is saved before and after it next to the workload, and the
row adds the engine's own histogram percentiles, preemptions, HTTP 503
admission rejections, and sampled waiting requests for that run (engine_*).
The token-budget configurations also save the Worker's prediction log next to
the workload.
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

from bench import engine_metrics
from bench.synthetic.replay import replay
from bench.trace.burstgpt import (
    TraceRequest, add_workload_arguments, build_from_arguments, check_workload_arguments,
    read_trace, select_window,
)


ROOT = Path(__file__).resolve().parents[2]
# Each configuration is a worker policy, optionally with a fixed assumed
# output length (deadline-assumed) or with calibration (token-budget-calibrated).
CONFIG_POLICIES = {
    "passthrough": "fifo", "fifo": "fifo", "work-cap": "work-cap", "deadline": "deadline",
    "deadline-assumed": "deadline", "token-budget": "token-budget",
    "token-budget-calibrated": "token-budget",
}
SUMMARY_FIELDS = [
    "request_count", "goodput_per_second", "p95_success_latency_ms",
    "p99_success_latency_ms", "rejection_rate",
]
LLM_SUMMARY_FIELDS = [
    "slo_goodput_per_second", "slo_met_count", "slo_met_share", "slo_token_goodput_per_second",
    "p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p95_tpot_ms", "p99_tpot_ms",
    "output_token_mismatch_count",
]
# Every status replay can give a request, so each row's counts add up to request_count.
STATUS_FIELDS = [
    "success", "rejected", "execution_failed", "timeout", "expired_before_send",
    "transport_error", "invalid_response", "unknown",
]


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
            workload = build_from_arguments(window, args, start_s, rate)
            path = args.output.with_name(f"{args.output.stem}-rate{rate:g}-seed{seed}.json")
            path.write_text(json.dumps(workload, indent=2) + "\n", encoding="utf-8")
            workloads.append((rate, seed, path))
    return workloads


def worker_limits(config: str, request_count: int, args: argparse.Namespace) -> tuple[int, int]:
    """Return the slots and queue capacity of the Worker for one configuration."""
    # Pass-through is the baseline with no worker-side queueing: one slot per
    # request in the workload, so every request is forwarded the moment it
    # arrives and all waiting happens inside the engine.
    if config == "passthrough":
        return request_count, 0
    return args.slots, args.queue_capacity


def worker_command(
    config: str, slots: int, queue_capacity: int, args: argparse.Namespace,
    prediction_log: Path | None = None,
) -> list[str]:
    """Return the command that starts a Worker for one configuration.

    prediction_log is the file a token-budget Worker logs its predictions to.
    """
    command = [
        sys.executable, "-m", "src.worker.server", "--address", "127.0.0.1:0",
        "--slots", str(slots), "--queue-capacity", str(queue_capacity),
        "--policy", CONFIG_POLICIES[config],
        "--max-queued-work-ms", str(args.max_queued_work_ms),
        "--record-capacity", str(args.record_capacity),
        "--retention-seconds", str(args.retention_seconds),
    ]
    if args.artifact == "llm-v1":
        command += [
            "--engine-url", args.engine_url, "--model", args.model,
            "--latency-model", str(args.latency_model),
        ]
    if config == "deadline-assumed":
        command += ["--assumed-output-tokens", str(args.assumed_output_tokens)]
    if CONFIG_POLICIES[config] == "token-budget":
        command += [
            "--step-model", str(args.step_model), "--tokens-per-step", str(args.tokens_per_step),
            "--prediction-log", str(prediction_log),
        ]
    if config == "token-budget-calibrated":
        command.append("--calibrate")
    return command


def run_config(config: str, workload_path: Path, args: argparse.Namespace) -> dict:
    """Replay one workload file against a new Worker running config.

    Returns the summary fields, status counts, and rejection reason counts for
    one CSV row.
    """
    content = workload_path.read_bytes()
    workload = json.loads(content)
    slots, queue_capacity = worker_limits(config, workload["count"], args)
    prediction_log = workload_path.with_name(f"{workload_path.stem}-{config}-predictions.csv")
    if args.artifact == "llm-v1":
        # Each run starts on an idle engine, and its engine histograms are the
        # difference of the snapshots taken around it.
        engine_metrics.wait_until_idle(args.engine_url)
        engine_before = engine_metrics.fetch(args.engine_url)
    worker = subprocess.Popen(
        worker_command(config, slots, queue_capacity, args, prediction_log),
        cwd=ROOT, stdout=subprocess.PIPE, text=True,
    )
    try:
        # The Worker prints "<id> session=<n> listening on <host>:<port>" once ready.
        ready_line = worker.stdout.readline()
        if not ready_line:
            raise RuntimeError(f"the {config} Worker exited before listening")
        address = ready_line.split()[-1]
        if args.artifact == "llm-v1":
            with engine_metrics.WaitingSampler(args.engine_url) as waiting:
                report = asyncio.run(replay(workload, address))
        else:
            report = asyncio.run(replay(workload, address))
    finally:
        worker.terminate()
        worker.wait(timeout=10)
        worker.stdout.close()
    summary = report["summary"]
    row = {
        "config": config,
        "engine": args.engine_label,
        "slots": slots,
        "queue_capacity": queue_capacity,
        "max_queued_work_ms": args.max_queued_work_ms,
        "workload_sha256": hashlib.sha256(content).hexdigest(),
        **{field: summary[field] for field in summary_fields(args.artifact)},
        **{status: summary["status_counts"].get(status, 0) for status in STATUS_FIELDS},
        **summary["rejection_reasons"],
    }
    if args.artifact == "llm-v1":
        engine_metrics.wait_until_idle(args.engine_url)
        engine_after = engine_metrics.fetch(args.engine_url)
        if config in args.save_request_timings:
            write_request_timings(
                workload_path.with_name(f"{workload_path.stem}-{config}-requests.csv"),
                report["results"],
            )
        snapshot_stem = f"{workload_path.stem}-{config}-engine"
        workload_path.with_name(f"{snapshot_stem}-before.prom").write_text(engine_before)
        workload_path.with_name(f"{snapshot_stem}-after.prom").write_text(engine_after)
        engine_summary = {
            **engine_metrics.summarize(engine_before, engine_after), **waiting.summary(),
        }
        row.update({f"engine_{key}": value for key, value in engine_summary.items()})
    return row


def write_request_timings(path: Path, results: list[dict], extra_fields: tuple[str, ...] = ()) -> None:
    """Write each request's status, TTFT, and TPOT, to set against the engine's histograms.

    attempt_id joins a row to the Worker's prediction log. extra_fields are
    further result keys to write after the usual columns.
    """
    fields = [
        "request_id", "attempt_id", "status", "ttft_ns", "tpot_ns", "prompt_tokens",
        "output_tokens", *extra_fields,
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def summary_fields(artifact: str) -> list[str]:
    return SUMMARY_FIELDS + (LLM_SUMMARY_FIELDS if artifact == "llm-v1" else [])


def engine_fields(artifact: str) -> list[str]:
    if artifact != "llm-v1":
        return []
    fields = [*engine_metrics.SUMMARY_FIELDS, "max_waiting", "waiting_sample_share"]
    return [f"engine_{field}" for field in fields]


def write_csv(path: Path, rows: list[dict], artifact: str) -> None:
    """Write rows with one column per rejection reason seen in any run."""
    fields = [
        "config", "engine", "slots", "queue_capacity", "max_queued_work_ms",
        "rate_per_second", "seed", "workload_sha256",
        *summary_fields(artifact), *STATUS_FIELDS, *engine_fields(artifact),
    ]
    reasons = set()
    for row in rows:
        reasons |= row.keys() - set(fields)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields + sorted(reasons), restval=0)
        writer.writeheader()
        writer.writerows(rows)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="CSV file")
    parser.add_argument(
        "--configs", nargs="+", choices=list(CONFIG_POLICIES),
        default=["fifo", "work-cap", "deadline"],
    )
    parser.add_argument("--rates", nargs="+", type=float, default=[2, 4, 8])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--duration-s", type=float, default=600)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--queue-capacity", type=int, default=4)
    parser.add_argument("--max-queued-work-ms", type=int, default=1000)
    parser.add_argument("--record-capacity", type=int, default=1024)
    parser.add_argument("--retention-seconds", type=int, default=60)
    add_workload_arguments(parser)
    engine = parser.add_argument_group("llm-v1 engine")
    engine.add_argument("--engine-url", help="a vllm serve process that is already running")
    engine.add_argument(
        "--engine-label", default="",
        help="written into each row to name how the engine was launched",
    )
    engine.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    engine.add_argument("--latency-model", type=Path)
    engine.add_argument(
        "--save-request-timings", nargs="*", default=[], choices=list(CONFIG_POLICIES),
        help="configurations whose per-request TTFT and TPOT are saved next to the workload",
    )
    engine.add_argument("--assumed-output-tokens", type=int, help="for deadline-assumed")
    engine.add_argument("--step-model", type=Path, help="for token-budget")
    engine.add_argument("--tokens-per-step", type=int, help="for token-budget")
    args = parser.parse_args()
    if args.duration_s <= 0 or min(args.rates) <= 0:
        parser.error("--duration-s and every rate must be positive")
    check_workload_arguments(parser, args)
    if args.artifact == "llm-v1" and (args.engine_url is None or args.latency_model is None):
        parser.error("llm-v1 needs --engine-url and --latency-model")
    if "deadline-assumed" in args.configs and (
        args.artifact != "llm-v1" or args.assumed_output_tokens is None
    ):
        parser.error("deadline-assumed needs llm-v1 and --assumed-output-tokens")
    if {"token-budget", "token-budget-calibrated"} & set(args.configs) and (
        args.artifact != "llm-v1" or args.step_model is None or args.tokens_per_step is None
    ):
        parser.error("token-budget needs llm-v1, --step-model and --tokens-per-step")
    return args


def main():
    args = parse_arguments()
    try:
        workloads = write_workloads(read_trace(args.trace), args)
    except (KeyError, ValueError) as error:
        sys.exit(f"cannot build workloads: {error}")

    goodput_field = "slo_goodput_per_second" if args.artifact == "llm-v1" else "goodput_per_second"
    rows = []
    for rate, seed, path in workloads:
        for config in args.configs:
            row = run_config(config, path, args)
            rows.append({"rate_per_second": rate, "seed": seed, **row})
            print(f"{config} rate={rate:g} seed={seed}: goodput {row[goodput_field]:.2f}/s")
            if row["transport_error"]:
                print(
                    f"WARNING: {config} rate={rate:g} seed={seed} had "
                    f"{row['transport_error']} transport errors; this row is not usable",
                    file=sys.stderr,
                )
    write_csv(args.output, rows, args.artifact)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
