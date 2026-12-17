"""Replay a saved llm-v1 workload across several workers, routed by a Router.

At each request's arrival time the client asks the Router for a replica and
calls that worker's Execute itself, with the same send_request as the
single-worker replay, so timing, statuses and the summary mean the same
here. The client reports each admission receipt and each result back to the
Router, which keeps the replica views it decides from.

The summary adds, beyond the single-worker one: each replica's request count
and SLO goodput; the load imbalance, the largest replica's accepted prompt
tokens divided by the mean over replicas; the p50 and p99 of each request's
send lateness, its actual send time minus its scheduled arrival; the
p50, p99 and maximum time the Router took per decision; and per replica,
how many polls the Router dropped because they ran past their deadline.

With --bypass FRACTION, some requests skip the Router and go straight to
replica 0, as traffic from another source would; the Router never learns of
them. bypassed_request_ids() picks them, the same ones for every strategy.
The summary also has the SLO rate of the routed requests and of the
bypassed ones, each replica's rejection count, and how often and how long
the Router called GetWorkerState.
"""

import argparse
import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from time import monotonic_ns
import uuid

import grpc

from bench.synthetic.compare_policies import write_request_timings
from bench.synthetic.replay import (
    LLM, meets_slos, nearest_rank, send_request, summarize, validate_workload,
)
from src.router.router import ACCOUNTING, STRATEGIES, Replica, Router
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.step_model import StepModel


# Columns the per-request CSV adds to the single-worker ones.
EXTRA_REQUEST_FIELDS = ("replica", "bypassed", "send_lateness_ms")
# Seeds the draws that pick bypassed requests.
BYPASS_SEED = 42


@dataclass(frozen=True)
class ReplicaAddress:
    worker_id: str
    address: str


def bypassed_request_ids(workload, fraction) -> set[str]:
    """Return the IDs of the requests that skip the router.

    Only requests arriving from 25% up to 75% of window_ns can be picked. In
    arrival order, each of them draws once from random.Random(BYPASS_SEED)
    and is picked if the draw is below fraction.
    """
    rng = random.Random(BYPASS_SEED)
    window_ns = workload["window_ns"]
    return {
        request["request_id"] for request in workload["requests"]
        if window_ns <= 4 * request["arrival_ns"] < 3 * window_ns and rng.random() < fraction
    }


async def send_routed(router, stubs, replicas, request, origin, session, run_id, bypassed):
    """Send one request and return its result.

    A routed request goes where the router chooses, and the router hears of
    its receipt and result. A bypassed one goes to replica 0 and the router
    never hears of it. The result is send_request's, plus the replica index,
    bypassed, and send_lateness_ms, which is None for a request whose
    deadline passed before it was sent.
    """
    request_id = request["request_id"]
    if bypassed:
        index, on_receipt = 0, None
    else:
        index = router.choose(request_id, request["prompt_tokens"])
        on_receipt = lambda admission_seq: router.record_receipt(index, request_id, admission_seq)
    result = await send_request(
        stubs[index], request, origin, replicas[index].worker_id, session, run_id, LLM,
        on_receipt=on_receipt,
    )
    if not bypassed:
        router.record_result(index, request_id)
    result["replica"] = index
    result["bypassed"] = bypassed
    result["send_lateness_ms"] = None
    if result["sent_ns"] is not None:
        result["send_lateness_ms"] = (result["sent_ns"] - result["arrival_ns"]) / 1_000_000
    return result


def summarize_replicas(workload, results, replica_count, decision_ns):
    """Return the per-replica, bypass, imbalance, send lateness and decision time fields.

    An SLO rate is the share of requests that met both SLOs; a rejected
    request did not. bypassed_slo_rate is None in a run without bypass.
    """
    window_s = workload["window_ns"] / 1_000_000_000
    request_counts = [0] * replica_count
    rejected_counts = [0] * replica_count
    met_counts = [0] * replica_count
    accepted_prompt_tokens = [0] * replica_count
    # Indexed by bypassed: [routed, bypassed].
    group_counts = [0, 0]
    group_met = [0, 0]
    for result in results:
        index = result["replica"]
        met = meets_slos(workload, result)
        request_counts[index] += 1
        met_counts[index] += met
        group_counts[result["bypassed"]] += 1
        group_met[result["bypassed"]] += met
        if result["admission_status"] == "accepted":
            accepted_prompt_tokens[index] += result["prompt_tokens"]
        elif result["admission_status"] == "rejected":
            rejected_counts[index] += 1
    mean_tokens = sum(accepted_prompt_tokens) / replica_count
    lateness_ms = sorted(
        result["send_lateness_ms"] for result in results if result["send_lateness_ms"] is not None
    )
    decision_us = sorted(duration / 1_000 for duration in decision_ns)
    return {
        "replica_request_counts": request_counts,
        "replica_rejected_counts": rejected_counts,
        "replica_slo_goodput_per_second": [count / window_s for count in met_counts],
        "bypassed_request_count": group_counts[True],
        "routed_slo_rate": group_met[False] / group_counts[False] if group_counts[False] else None,
        "bypassed_slo_rate": group_met[True] / group_counts[True] if group_counts[True] else None,
        "replica_accepted_prompt_tokens": accepted_prompt_tokens,
        "prompt_token_imbalance": (
            max(accepted_prompt_tokens) / mean_tokens if mean_tokens > 0 else None
        ),
        "p50_send_lateness_ms": nearest_rank(lateness_ms, 0.5),
        "p99_send_lateness_ms": nearest_rank(lateness_ms, 0.99),
        "p50_decision_us": nearest_rank(decision_us, 0.5),
        "p99_decision_us": nearest_rank(decision_us, 0.99),
        "max_decision_us": decision_us[-1] if decision_us else None,
    }


def summarize_polls(poll_ns, elapsed_ns):
    """Return the router's GetWorkerState call count, calls per second, and p50 and p99 time.

    elapsed_ns runs from the router's start to its stop.
    """
    poll_ms = sorted(duration / 1_000_000 for duration in poll_ns)
    return {
        "get_worker_state_calls": len(poll_ms),
        "get_worker_state_per_second": len(poll_ms) / (elapsed_ns / 1_000_000_000),
        "p50_get_worker_state_ms": nearest_rank(poll_ms, 0.5),
        "p99_get_worker_state_ms": nearest_rank(poll_ms, 0.99),
    }


async def replay(
    workload, replicas: list[ReplicaAddress], session, strategy, accounting,
    poll_interval_ms, seed, *, bypass=0.0, step_model=None, tokens_per_step=None,
):
    """Replay workload across replicas and return the report.

    bypass is the fraction of the middle half's requests that skip the router.

    The arguments are checked by the caller: an llm-v1 workload, at least two
    replicas, and step_model and tokens_per_step with predicted_wait.
    """
    run_id = str(uuid.uuid4())
    # The router polls from its own thread over blocking channels; requests
    # go over asyncio channels from this event loop.
    poll_channels = [grpc.insecure_channel(replica.address) for replica in replicas]
    send_channels = [grpc.aio.insecure_channel(replica.address) for replica in replicas]
    try:
        for channel in send_channels:
            await asyncio.wait_for(channel.channel_ready(), timeout=5)
        router = Router(
            [
                Replica(replica.worker_id, session, rpc.WorkerServiceStub(channel))
                for replica, channel in zip(replicas, poll_channels)
            ],
            strategy, accounting, poll_interval_ms * 1_000_000, run_id, random.Random(seed),
            step_model=step_model, tokens_per_step=tokens_per_step,
        )
        stubs = [rpc.WorkerServiceStub(channel) for channel in send_channels]
        bypassed = bypassed_request_ids(workload, bypass)
        started_ns = monotonic_ns()
        router.start()
        origin = monotonic_ns()
        tasks = []
        try:
            for request in workload["requests"]:
                delay = origin + request["arrival_ns"] - monotonic_ns()
                if delay > 0:
                    await asyncio.sleep(delay / 1_000_000_000)
                # Waiting for replies here would change the offered arrival schedule.
                tasks.append(asyncio.create_task(send_routed(
                    router, stubs, replicas, request, origin, session, run_id,
                    request["request_id"] in bypassed,
                )))
            results = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            router.stop()
            elapsed_ns = monotonic_ns() - started_ns
    finally:
        for channel in send_channels:
            await channel.close()
        for channel in poll_channels:
            channel.close()
    summary = summarize(workload, results)
    summary.update(summarize_replicas(workload, results, len(replicas), router.decision_ns))
    summary["replica_poll_timeouts"] = router.poll_timeouts
    summary.update(summarize_polls(router.poll_ns, elapsed_ns))
    return {
        "mode": "routed",
        "replicas": [{"worker_id": r.worker_id, "address": r.address} for r in replicas],
        "worker_session": session,
        "run_id": run_id,
        "strategy": strategy,
        "accounting": accounting,
        "poll_interval_ms": poll_interval_ms,
        "seed": seed,
        "bypass": bypass,
        "workload": {key: value for key, value in workload.items() if key != "requests"},
        "summary": summary,
        "results": results,
    }


def parse_replica(text: str) -> ReplicaAddress:
    worker_id, separator, address = text.partition("=")
    if not separator or not 0 < len(worker_id) <= 128 or not address:
        raise argparse.ArgumentTypeError("expected WORKER_ID=HOST:PORT")
    return ReplicaAddress(worker_id, address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON report")
    parser.add_argument("--request-timings", type=Path, help="per-request CSV")
    parser.add_argument(
        "--replica", type=parse_replica, action="append", required=True,
        help="WORKER_ID=HOST:PORT; give one per replica",
    )
    parser.add_argument("--session", type=int, default=1, help="every replica's worker session")
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--accounting", choices=ACCOUNTING, required=True)
    parser.add_argument("--poll-interval-ms", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0, help="for p2c draws and tie breaks")
    parser.add_argument(
        "--bypass", type=float, default=0.0,
        help="fraction of the requests arriving from 25%% to 75%% of the window "
        "that skip the router and go to the first replica",
    )
    parser.add_argument("--step-model", type=Path, help="JSON file; required with predicted_wait")
    parser.add_argument("--tokens-per-step", type=int, help="required with predicted_wait")
    args = parser.parse_args()
    if len(args.replica) < 2:
        parser.error("give at least two --replica")
    if not 0 < args.session < 2**64:
        parser.error("--session must be positive")
    if args.poll_interval_ms <= 0:
        parser.error("--poll-interval-ms must be positive")
    if not 0 <= args.bypass <= 1:
        parser.error("--bypass must be from 0 to 1")
    predicted = args.strategy == "predicted_wait"
    if predicted != (args.step_model is not None) or predicted != (args.tokens_per_step is not None):
        parser.error("--step-model and --tokens-per-step go with --strategy predicted_wait")
    if predicted and args.tokens_per_step < 1:
        parser.error("--tokens-per-step must be positive")
    content = args.workload.read_bytes()
    workload = json.loads(content)
    try:
        validate_workload(workload)
    except ValueError as error:
        parser.error(f"invalid workload: {error}")
    if workload["artifact_id"] != LLM or "window_ns" not in workload:
        parser.error("routing needs an llm-v1 workload with window_ns")
    step_model = StepModel.load(args.step_model) if predicted else None
    try:
        report = asyncio.run(replay(
            workload, args.replica, args.session, args.strategy, args.accounting,
            args.poll_interval_ms, args.seed, bypass=args.bypass,
            step_model=step_model, tokens_per_step=args.tokens_per_step,
        ))
    except asyncio.TimeoutError:
        parser.exit(1, "Replay failed: a worker connection timed out\n")
    report["workload_sha256"] = hashlib.sha256(content).hexdigest()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.request_timings is not None:
        write_request_timings(args.request_timings, report["results"], EXTRA_REQUEST_FIELDS)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
