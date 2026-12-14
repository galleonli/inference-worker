"""Replay an llm-v1 workload against a simulated engine, without a GPU.

The engine is an EngineSim timed by an EngineCost. In front of it sits either
a passthrough worker, which forwards every request the moment it arrives, or a
token-budget worker that admits with the real TokenBudgetDeadline policy from
src/worker/policy.py and predicts with a StepModel. The worker predicts with
step_model.json and the engine runs on engine_cost.json, kept apart on
purpose as they are in a real run.

The simulated token-budget worker keeps what WorkerState keeps for that
policy: slots held until a request finishes or is given up, a queue served in
arrival order once every slot is held, the prompt tokens of records without a
first output, and the records that are decoding. It reports each predicted
record's actual wait to the policy as WorkerState does: at its first token,
or at its deadline if it never got one. TokenBudgetDeadline reads neither the
slots' remaining work nor the records' estimated work, so both are given as 0.
For the multi-replica simulator (bench/sim/routed.py) it also numbers its
admissions and snapshots with a state sequence and answers snapshots.

Requests get the statuses the real replay gives them: success, rejected by
the worker, execution_failed when the engine refused the request (HTTP 503) or
it was given up at its first-token deadline, and timeout when it waited in
the worker's queue past its deadline. A success's TTFT counts from arrival to
the end of the step that produced its first token, and its TPOT is the mean
gap between its later tokens. Network and worker overheads are not modelled.

The output is a row with the columns compare_policies.py writes, and the same
per-request timing CSV, so the analysis scripts read simulated runs like real
ones. Engine histograms are not simulated and their columns are left empty.
"""

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from bench.sim.engine import EngineSim
from bench.sim.engine_cost import EngineCost
from bench.synthetic.compare_policies import (
    STATUS_FIELDS, engine_fields, summary_fields, write_csv, write_request_timings,
)
from bench.synthetic.replay import summarize
from src.worker.generated import worker_pb2 as pb
from src.worker.policy import Load, Prediction, RecordEstimate, TokenBudgetDeadline
from src.worker.step_model import StepModel


@dataclass(frozen=True)
class EngineConfig:
    """The vllm serve flags the simulated engine runs with."""
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 256
    max_num_queued_tokens: int | None = None


@dataclass(frozen=True)
class TokenBudgetWorker:
    """A worker running TokenBudgetDeadline, as the server's --policy token-budget builds it."""
    step_model: StepModel
    tokens_per_step: int
    calibrate: bool
    slots: int = 256
    queue_capacity: int = 64


@dataclass(eq=False)
class _Record:
    request: dict
    prediction: Prediction
    first_output_ns: int | None = None


class _Worker:
    """The token-budget worker's slots, queue and policy; see the module docstring."""

    def __init__(self, config: TokenBudgetWorker, engine: EngineSim, results: dict):
        self.policy = TokenBudgetDeadline(
            config.queue_capacity, config.step_model, config.tokens_per_step,
            calibrate=config.calibrate,
        )
        self.slot_count = config.slots
        self.engine = engine
        self.results = results
        self.slots: dict[str, _Record] = {}
        self.queue: deque[_Record] = deque()
        # WorkerState's state_seq, advanced only by admissions and snapshots:
        # the router compares nothing else.
        self.state_seq = 0

    def arrive(self, request: dict) -> int | None:
        """Admit or reject a request at its arrival, and forward it if a slot is free.

        Returns the admission's state sequence, or None if it was rejected.
        """
        now_ns = request["arrival_ns"]
        load = Load(
            now_ns=now_ns,
            free_slot_count=self.slot_count - len(self.slots),
            slot_remaining_work_ns=[0] * len(self.slots),
            queued=[_estimate(record.request) for record in self.queue],
            pending_prompt_tokens=self.pending_prompt_tokens(),
            decoding_count=self.decoding_count(),
        )
        decision = self.policy.decide(load, _estimate(request))
        if decision.rejection is not None:
            self.results[request["request_id"]].update(
                status="rejected", reason=decision.rejection, finished_ns=now_ns,
            )
            return None
        self.state_seq += 1
        admission_seq = self.state_seq
        record = _Record(request, decision.prediction)
        if len(self.slots) < self.slot_count:
            self._forward(record, now_ns)
        else:
            self.queue.append(record)
        return admission_seq

    def pending_prompt_tokens(self) -> int:
        """The prompt tokens of records without a first output, queued or holding a slot."""
        return sum(
            record.request["prompt_tokens"] for record in [*self.slots.values(), *self.queue]
            if record.first_output_ns is None
        )

    def decoding_count(self) -> int:
        """The records holding a slot that have their first output."""
        return sum(record.first_output_ns is not None for record in self.slots.values())

    def snapshot(self) -> pb.WorkerSnapshot:
        """Answer GetWorkerState with the load fields the router reads."""
        self.state_seq += 1
        return pb.WorkerSnapshot(
            state_seq=self.state_seq, pending_prompt_tokens=self.pending_prompt_tokens(),
            decoding_count=self.decoding_count(), wait_correction=self.policy.correction(),
        )

    def first_output(self, request_id: str, now_ns: int) -> None:
        record = self.slots[request_id]
        record.first_output_ns = now_ns
        self._report_wait(record, now_ns)

    def ended(self, request_id: str, now_ns: int) -> None:
        """Free the slot of a request that ended at now_ns and fill it from the queue.

        A request that ended without a first output once its deadline had
        passed was stopped at the deadline, and its wait is reported then.
        """
        record = self.slots.pop(request_id)
        if record.first_output_ns is None and now_ns >= record.request["deadline_ns"]:
            self._report_wait(record, now_ns)
        while self.queue and len(self.slots) < self.slot_count:
            queued = self.queue.popleft()
            if now_ns >= queued.request["deadline_ns"]:
                # Expired in the queue, as WorkerState.start() cancels it.
                self._report_wait(queued, now_ns)
                self.results[queued.request["request_id"]].update(
                    status="timeout", finished_ns=now_ns,
                )
                continue
            self._forward(queued, now_ns)

    def _forward(self, record: _Record, now_ns: int) -> None:
        request = record.request
        self.slots[request["request_id"]] = record
        if not _submit(self.engine, request, now_ns, self.results):
            self.ended(request["request_id"], now_ns)

    def _report_wait(self, record: _Record, now_ns: int) -> None:
        admitted_ns = record.request["arrival_ns"]
        self.policy.record_wait(
            record.prediction.wait_ns, now_ns - admitted_ns,
            record.request["deadline_ns"] - admitted_ns,
        )


def _estimate(request: dict) -> RecordEstimate:
    return RecordEstimate(0, request["deadline_ns"], prompt_tokens=request["prompt_tokens"])


def _submit(engine: EngineSim, request: dict, now_ns: int, results: dict) -> bool:
    """Send a request to the engine; record a 503 as a failed execution and return False."""
    accepted = engine.submit(
        request["request_id"], now_ns, request["prompt_tokens"], request["output_tokens"],
        request["deadline_ns"],
    )
    if not accepted:
        results[request["request_id"]].update(
            status="execution_failed", reason="engine refused the request", finished_ns=now_ns,
        )
    return accepted


class SimulatedReplica:
    """One engine and the worker in front of it: a token-budget worker, or passthrough if None.

    step() runs the engine's next step and applies what it did all at once:
    results, the worker's first outputs and freed slots. Arrivals are the
    caller's to hand to the engine or the worker.
    """

    def __init__(
        self, cost: EngineCost, engine_config: EngineConfig, worker: TokenBudgetWorker | None,
        results: dict, by_id: dict,
    ):
        self.engine = EngineSim(
            cost, engine_config.max_num_batched_tokens, engine_config.max_num_seqs,
            engine_config.max_num_queued_tokens,
        )
        self.worker = None if worker is None else _Worker(worker, self.engine, results)
        self.results = results
        self.by_id = by_id
        self.first_token_ns = {}
        # The most requests the engine held waiting at the start of a step.
        self.max_waiting = 0

    def step(self) -> None:
        self.max_waiting = max(self.max_waiting, self.engine.waiting_count())
        step = self.engine.step()
        for request_id in step.first_tokens:
            self.first_token_ns[request_id] = step.end_ns
            if self.worker is not None:
                self.worker.first_output(request_id, step.end_ns)
        for request_id in step.finished:
            _finish(self.results[request_id], self.by_id[request_id],
                    self.first_token_ns[request_id], step.end_ns)
        for request_id in step.given_up:
            self.results[request_id].update(
                status="execution_failed", reason="no first token by the deadline",
                finished_ns=self.by_id[request_id]["deadline_ns"],
            )
        if self.worker is not None:
            for request_id in step.finished:
                self.worker.ended(request_id, step.end_ns)
            for request_id in step.given_up:
                self.worker.ended(request_id, self.by_id[request_id]["deadline_ns"])


def simulate(
    workload: dict, cost: EngineCost, engine_config: EngineConfig,
    worker: TokenBudgetWorker | None = None,
) -> tuple[list[dict], dict]:
    """Replay workload and return its per-request results and the engine's counters.

    worker None is the passthrough worker. The counters are the engine's 503
    refusals and the most requests it held waiting. An arrival at the instant
    a step starts is handed over before the step runs, so it can take part.
    """
    results = {request["request_id"]: empty_result(request) for request in workload["requests"]}
    by_id = {request["request_id"]: request for request in workload["requests"]}
    replica = SimulatedReplica(cost, engine_config, worker, results, by_id)
    arrivals = iter(workload["requests"])
    arrival = next(arrivals, None)
    while True:
        step_ns = replica.engine.next_step_ns()
        if step_ns is not None and (arrival is None or step_ns < arrival["arrival_ns"]):
            replica.step()
        elif arrival is not None:
            if replica.worker is None:
                _submit(replica.engine, arrival, arrival["arrival_ns"], results)
            else:
                replica.worker.arrive(arrival)
            arrival = next(arrivals, None)
        else:
            break
    rows = list(results.values())
    counters = {
        "admission_rejections": sum(row["reason"] == "engine refused the request" for row in rows),
        "max_waiting": replica.max_waiting,
    }
    return rows, counters


def empty_result(request: dict) -> dict:
    """Return a request's result row in the shape bench.synthetic.replay gives it."""
    return {
        **request,
        "attempt_id": request["request_id"],
        "sent_ns": request["arrival_ns"],
        "receipt_ns": None,
        "finished_ns": None,
        "admission_status": "simulated",
        "admission_seq": None,
        "execution_state_seq": None,
        "status": "unknown",
        "reason": None,
        "request_bytes": 0,
        "response_bytes": 0,
        "ttft_ns": None,
        "tpot_ns": None,
        "output_tokens_received": None,
    }


def _finish(result: dict, request: dict, first_token_ns: int, last_token_ns: int) -> None:
    output_tokens = request["output_tokens"]
    tpot_ns = None
    if output_tokens > 1:
        tpot_ns = (last_token_ns - first_token_ns) / (output_tokens - 1)
    result.update(
        status="success", finished_ns=last_token_ns,
        ttft_ns=first_token_ns - request["arrival_ns"], tpot_ns=tpot_ns,
        output_tokens_received=output_tokens,
    )


def run_row(
    workload: dict, workload_sha256: str, seed: int, config: str, engine_label: str,
    cost: EngineCost, engine_config: EngineConfig, worker: TokenBudgetWorker | None,
) -> tuple[dict, list[dict]]:
    """Simulate one run and return its compare_policies.py row and per-request results."""
    results, counters = simulate(workload, cost, engine_config, worker)
    summary = summarize(workload, results)
    slots = workload["count"] if worker is None else worker.slots
    row = {
        "config": config, "engine": engine_label, "slots": slots,
        "queue_capacity": 0 if worker is None else worker.queue_capacity,
        "max_queued_work_ms": None, "rate_per_second": workload["rate_per_second"],
        "seed": seed, "workload_sha256": workload_sha256,
        **{field: summary[field] for field in summary_fields("llm-v1")},
        **{status: summary["status_counts"].get(status, 0) for status in STATUS_FIELDS},
        **summary["rejection_reasons"],
        **{field: None for field in engine_fields("llm-v1")},
        "engine_admission_rejections": counters["admission_rejections"],
        "engine_preemptions": 0,
        "engine_max_waiting": counters["max_waiting"],
    }
    return row, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--engine-cost", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="CSV with one row")
    parser.add_argument("--request-timings", type=Path, help="per-request CSV")
    parser.add_argument("--config", default="simulated")
    parser.add_argument("--engine-label", default="")
    parser.add_argument("--seed", type=int, default=0, help="the trace window, for the row")
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-queued-tokens", type=int)
    worker = parser.add_argument_group("token-budget worker; passthrough without --step-model")
    worker.add_argument("--step-model", type=Path)
    worker.add_argument("--tokens-per-step", type=int)
    worker.add_argument("--calibrate", action="store_true")
    worker.add_argument("--slots", type=int, default=256)
    worker.add_argument("--queue-capacity", type=int, default=64)
    args = parser.parse_args()
    if min(args.max_num_batched_tokens, args.max_num_seqs, args.slots) < 1 or args.queue_capacity < 0:
        parser.error("engine limits and slots must be positive, the queue capacity nonnegative")
    if args.max_num_batched_tokens < args.max_num_seqs:
        parser.error("vLLM requires --max-num-batched-tokens >= --max-num-seqs")
    if (args.step_model is None) != (args.tokens_per_step is None):
        parser.error("--step-model and --tokens-per-step go together")
    if args.step_model is None and args.calibrate:
        parser.error("--calibrate needs the token-budget worker")
    content = args.workload.read_bytes()
    workload = json.loads(content)
    if workload.get("artifact_id") != "llm-v1":
        parser.error("the workload must be llm-v1")
    try:
        cost = EngineCost.load(args.engine_cost)
        step_model = None if args.step_model is None else StepModel.load(args.step_model)
    except (OSError, ValueError) as error:
        parser.error(f"cannot read a model: {error}")
    worker_config = None
    if step_model is not None:
        worker_config = TokenBudgetWorker(
            step_model, args.tokens_per_step, args.calibrate, args.slots, args.queue_capacity,
        )
    engine_config = EngineConfig(
        args.max_num_batched_tokens, args.max_num_seqs, args.max_num_queued_tokens,
    )
    row, results = run_row(
        workload, hashlib.sha256(content).hexdigest(), args.seed, args.config,
        args.engine_label, cost, engine_config, worker_config,
    )
    write_csv(args.output, [row], "llm-v1")
    if args.request_timings is not None:
        write_request_timings(args.request_timings, results)
    print(f"{args.config}: SLO goodput {row['slo_goodput_per_second']:.2f}/s")


if __name__ == "__main__":
    main()
