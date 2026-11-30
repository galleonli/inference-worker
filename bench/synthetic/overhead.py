"""Measure how much the Worker adds to TTFT and TPOT.

Replays one llm-v1 workload twice against the same running engine: first
straight through the engine executor with no Worker, then through a
passthrough Worker. Both runs send the same requests with the same HTTP
client and the same first-token deadlines, so the difference between them is
what the Worker and its gRPC call add, including the outcome's transfer time
that the replay client counts into TTFT. Run it at a low rate, so the engine
is far from saturated and the two runs see the same engine conditions.
"""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
from time import monotonic_ns
import uuid

from bench.synthetic.compare_policies import run_config
from bench.synthetic.replay import (
    LLM, request_payload, summarize_llm, token_timing, validate_workload,
)
from src.worker.engine import EngineError, ExecutionStopped, VllmExecutor
from src.worker.llm import LlmResult
from src.worker.state import Attempt, ExecutionLimits


COMPARED_FIELDS = [
    "success", "slo_met_count",
    "p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p95_tpot_ms", "p99_tpot_ms",
]


def run_direct(executor: VllmExecutor, request: dict, origin_ns: int) -> dict:
    """Send one request straight to the engine and return its replay result."""
    payload = request_payload(LLM, request)
    attempt = Attempt(request["request_id"], str(uuid.uuid4()), "overhead-check", LLM, payload, 0)
    # The first-token deadline the Worker would enforce for this request.
    limits = ExecutionLimits(origin_ns + request["deadline_ns"], Event())
    started_ns = monotonic_ns() - origin_ns
    try:
        measured = LlmResult.decode(executor(attempt, limits))
    except (EngineError, ExecutionStopped):
        return {**request, "status": "execution_failed"}
    return {**request, **token_timing(request, started_ns, measured)}


async def replay_direct(workload: dict, executor: VllmExecutor) -> list[dict]:
    """Replay workload straight to the engine on its arrival schedule and return the results."""
    loop = asyncio.get_running_loop()
    # A thread per request in flight, so a slow request never delays a later arrival.
    with ThreadPoolExecutor(max_workers=workload["count"]) as pool:
        origin_ns = monotonic_ns()
        pending = []
        for request in workload["requests"]:
            delay_ns = origin_ns + request["arrival_ns"] - monotonic_ns()
            if delay_ns > 0:
                await asyncio.sleep(delay_ns / 1_000_000_000)
            pending.append(loop.run_in_executor(pool, run_direct, executor, request, origin_ns))
        return await asyncio.gather(*pending)


def summarize_direct(workload: dict, results: list[dict]) -> dict:
    summary = summarize_llm(workload, results, workload["window_ns"])
    summary["success"] = sum(result["status"] == "success" for result in results)
    return summary


def compare(direct: dict, through_worker: dict) -> dict:
    """Return both runs' compared fields and the Worker run minus the direct run."""
    difference = {}
    for field in COMPARED_FIELDS:
        if direct[field] is not None and through_worker[field] is not None:
            difference[field] = through_worker[field] - direct[field]
        else:
            difference[field] = None
    return {
        "direct": {field: direct[field] for field in COMPARED_FIELDS},
        "worker": {field: through_worker[field] for field in COMPARED_FIELDS},
        "worker_minus_direct": difference,
    }


def measure(workload_path: Path, engine_url: str, model: str, latency_model: Path) -> dict:
    """Run the workload directly, then through a passthrough Worker, and compare."""
    workload = json.loads(workload_path.read_bytes())
    validate_workload(workload)
    if workload["artifact_id"] != LLM:
        raise ValueError("the overhead check needs an llm-v1 workload")
    executor = VllmExecutor(engine_url, model)
    direct = summarize_direct(workload, asyncio.run(replay_direct(workload, executor)))
    worker_args = argparse.Namespace(
        artifact=LLM, engine_url=engine_url, engine_label="", model=model,
        latency_model=latency_model, save_request_timings=[],
        max_queued_work_ms=1000, retention_seconds=60,
        # Room for a record per request, even if every one is still retained.
        record_capacity=workload["count"],
    )
    through_worker = run_config("passthrough", workload_path, worker_args)
    return compare(direct, through_worker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True, help="an llm-v1 schedule")
    parser.add_argument("--output", type=Path, required=True, help="JSON report")
    parser.add_argument("--engine-url", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--latency-model", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = measure(args.workload, args.engine_url, args.model, args.latency_model)
    except ValueError as error:
        parser.exit(1, f"Overhead check failed: {error}\n")
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for field in COMPARED_FIELDS:
        print(
            f"{field:>14}  direct {report['direct'][field]}  worker {report['worker'][field]}"
            f"  difference {report['worker_minus_direct'][field]}"
        )


if __name__ == "__main__":
    main()
