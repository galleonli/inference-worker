"""Replay an llm-v1 workload across several simulated replicas, routed as src/router routes.

Each replica is an EngineSim with a token-budget worker in front of it, the
same pair bench/sim/replay.py simulates alone. The router is built from the
code the real Router decides with: one ReplicaView per replica, kept under one
of the accounting rules, and a ReplicaPicker running one of the strategies.
The simulation does what the Router's polling thread and the replay client do:

- At time 0 and every poll interval after it, every replica's worker answers
  a snapshot of its state at that instant, and the snapshot goes to its view
  as if its GetWorkerState request was sent at that instant.
- At each arrival the picker chooses a replica from the views and the send
  is put on that view's account, sent at the arrival time. The worker admits
  or rejects it at once; the receipt's admission_seq, or the rejection,
  reaches the view at once.
- When a request ends, as a success, a failure or a timeout, its result
  reaches the view at once.
- With bypass, the requests bench/multi/replay.py's bypassed_request_ids()
  picks go to replica 0's worker at their arrival, and no view hears of them.

So nothing here takes time between the router and the workers: no network,
no decision time, no polling time. Under time accounting a send is dropped by
the first snapshot taken after it, and under seq by the first snapshot after
its admission, which is the same snapshot, so time and seq give identical
runs here. In a real run they differ only through the delays left out.

Events at the same instant run in this order: polls, then arrivals, then
engine steps. As in bench/sim/replay.py, a step's results are applied when
the step starts, so a snapshot taken while a step runs already shows them.
With one replica the requests get exactly the results bench/sim/replay.py
gives them.

The report has the fields bench/multi/replay.py reports, with the same
summary. Send lateness is 0 for every request and no decision times are
measured.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

from bench.multi.replay import EXTRA_REQUEST_FIELDS, bypassed_request_ids, summarize_replicas
from bench.sim.engine_cost import EngineCost
from bench.sim.replay import EngineConfig, SimulatedReplica, TokenBudgetWorker, empty_result
from bench.synthetic.compare_policies import write_request_timings
from bench.synthetic.replay import summarize
from src.router.router import ACCOUNTING, STRATEGIES, ReplicaPicker, ReplicaView
from src.worker.step_model import StepModel


def simulate_routed(
    workload: dict, cost: EngineCost, engine_config: EngineConfig, worker: TokenBudgetWorker,
    replica_count: int, strategy: str, accounting: str, poll_interval_ns: int, seed: int,
    bypassed: set[str] = frozenset(),
) -> list[dict]:
    """Replay workload across replica_count replicas and return its per-request results.

    Every replica runs engine_config with worker in front. The picker
    predicts with worker's step model and tokens per step, and draws from
    random.Random(seed). The requests in bypassed go to replica 0 unrouted.
    Each result has the replica it was sent to and whether it was bypassed.
    """
    results = {
        request["request_id"]: {
            **empty_result(request), "replica": None,
            "bypassed": request["request_id"] in bypassed, "send_lateness_ms": 0.0,
        }
        for request in workload["requests"]
    }
    by_id = {request["request_id"]: request for request in workload["requests"]}
    replicas = [
        SimulatedReplica(cost, engine_config, worker, results, by_id) for _ in range(replica_count)
    ]
    picker = ReplicaPicker(
        strategy, random.Random(seed),
        step_model=worker.step_model, tokens_per_step=worker.tokens_per_step,
    )
    views = [ReplicaView(accounting, replica.worker.snapshot()) for replica in replicas]
    next_poll_ns = poll_interval_ns
    arrivals = iter(workload["requests"])
    arrival = next(arrivals, None)
    while True:
        arrival_ns = math.inf if arrival is None else arrival["arrival_ns"]
        step_ns, stepping = min(
            ((replica.engine.next_step_ns(), index) for index, replica in enumerate(replicas)
             if replica.engine.next_step_ns() is not None),
            default=(math.inf, None),
        )
        if arrival is None and stepping is None:
            break
        if next_poll_ns <= min(arrival_ns, step_ns):
            for replica, view in zip(replicas, views):
                view.apply_snapshot(replica.worker.snapshot(), next_poll_ns)
            next_poll_ns += poll_interval_ns
        elif arrival is not None and arrival_ns <= step_ns:
            if results[arrival["request_id"]]["bypassed"]:
                _admit(arrival, replicas[0], 0, results)
            else:
                _route(arrival, picker, replicas, views, results)
            arrival = next(arrivals, None)
        else:
            replicas[stepping].step()
            _drop_ended(views[stepping], results)
    return list(results.values())


def _route(request, picker, replicas, views, results) -> None:
    """Choose a replica for an arriving request, send it there, and report back to its view."""
    request_id = request["request_id"]
    index = picker.pick(views, request["prompt_tokens"])
    view = views[index]
    view.record_send(request_id, request["prompt_tokens"], request["arrival_ns"])
    admission_seq = _admit(request, replicas[index], index, results)
    if admission_seq is not None:
        view.record_receipt(request_id, admission_seq)
    _drop_ended(view, results)


def _admit(request, replica, index, results) -> int | None:
    """Hand a request to replica, which is replicas[index]; return its admission_seq, or None if rejected."""
    result = results[request["request_id"]]
    result["replica"] = index
    admission_seq = replica.worker.arrive(request)
    result["admission_status"] = "rejected" if admission_seq is None else "accepted"
    return admission_seq


def _drop_ended(view: ReplicaView, results: dict) -> None:
    """Report to view every send in flight whose request has ended."""
    for request_id in [key for key in view.in_flight if results[key]["status"] != "unknown"]:
        view.record_result(request_id)


def report(
    workload: dict, cost: EngineCost, engine_config: EngineConfig, worker: TokenBudgetWorker,
    replica_count: int, strategy: str, accounting: str, poll_interval_ms: int, seed: int,
    bypass: float = 0.0,
) -> dict:
    """Simulate one routed run and return its report, shaped as bench/multi/replay.py's."""
    results = simulate_routed(
        workload, cost, engine_config, worker, replica_count, strategy, accounting,
        poll_interval_ms * 1_000_000, seed, bypassed_request_ids(workload, bypass),
    )
    summary = summarize(workload, results)
    summary.update(summarize_replicas(workload, results, replica_count, decision_ns=[]))
    return {
        "mode": "simulated-routed",
        "replica_count": replica_count,
        "strategy": strategy,
        "accounting": accounting,
        "poll_interval_ms": poll_interval_ms,
        "seed": seed,
        "bypass": bypass,
        "workload": {key: value for key, value in workload.items() if key != "requests"},
        "summary": summary,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--engine-cost", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON report")
    parser.add_argument("--request-timings", type=Path, help="per-request CSV")
    parser.add_argument("--replicas", type=int, required=True)
    parser.add_argument("--strategy", choices=STRATEGIES, required=True)
    parser.add_argument("--accounting", choices=ACCOUNTING, required=True)
    parser.add_argument("--poll-interval-ms", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0, help="for p2c draws and tie breaks")
    parser.add_argument(
        "--bypass", type=float, default=0.0,
        help="fraction of the requests arriving from 25%% to 75%% of the window "
        "that skip the router and go to the first replica",
    )
    parser.add_argument("--max-num-batched-tokens", type=int, required=True)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    worker = parser.add_argument_group("each replica's token-budget worker")
    worker.add_argument("--step-model", type=Path, required=True)
    worker.add_argument("--tokens-per-step", type=int, required=True)
    worker.add_argument("--calibrate", action="store_true")
    worker.add_argument("--slots", type=int, default=256)
    worker.add_argument("--queue-capacity", type=int, default=64)
    args = parser.parse_args()
    if args.replicas < 1 or (args.strategy == "p2c" and args.replicas < 2):
        parser.error("give at least one replica, and two for p2c")
    if args.poll_interval_ms <= 0:
        parser.error("--poll-interval-ms must be positive")
    if not 0 <= args.bypass <= 1:
        parser.error("--bypass must be from 0 to 1")
    if min(args.max_num_batched_tokens, args.max_num_seqs, args.slots, args.tokens_per_step) < 1:
        parser.error("engine limits, slots and tokens per step must be positive")
    if args.queue_capacity < 0:
        parser.error("--queue-capacity must be nonnegative")
    if args.max_num_batched_tokens < args.max_num_seqs:
        parser.error("vLLM requires --max-num-batched-tokens >= --max-num-seqs")
    content = args.workload.read_bytes()
    workload = json.loads(content)
    if workload.get("artifact_id") != "llm-v1" or "window_ns" not in workload:
        parser.error("the workload must be llm-v1 with window_ns")
    try:
        cost = EngineCost.load(args.engine_cost)
        step_model = StepModel.load(args.step_model)
    except (OSError, ValueError) as error:
        parser.error(f"cannot read a model: {error}")
    result = report(
        workload, cost, EngineConfig(args.max_num_batched_tokens, args.max_num_seqs),
        TokenBudgetWorker(
            step_model, args.tokens_per_step, args.calibrate, args.slots, args.queue_capacity,
        ),
        args.replicas, args.strategy, args.accounting, args.poll_interval_ms, args.seed,
        args.bypass,
    )
    result["workload_sha256"] = hashlib.sha256(content).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.request_timings is not None:
        write_request_timings(args.request_timings, result["results"], EXTRA_REQUEST_FIELDS)
    print(f"SLO goodput {result['summary']['slo_goodput_per_second']:.2f}/s")


if __name__ == "__main__":
    main()
