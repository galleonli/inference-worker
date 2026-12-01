import hashlib
import json
from threading import Event
import unittest
from unittest.mock import patch

import grpc

from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.policy import (
    BoundedFifo, DeadlineAware, Load, RecordEstimate, WorkCapFifo,
)
from src.worker.executor import execute_synthetic
from src.worker.server import WorkerServer
from src.worker.state import AdmissionRejected, Attempt, WorkerState


def make_attempt(attempt_id, work_ns=10, first_token_ns=None):
    return Attempt(
        request_id=f"request-{attempt_id}",
        attempt_id=attempt_id,
        gateway_session="gateway-1",
        artifact_id="v1",
        payload=attempt_id.encode(),
        estimated_work_ns=work_ns,
        estimated_first_token_ns=first_token_ns,
    )


def full_load(*queued, now_ns=0, slot_remaining_work_ns=(10,)):
    """A load with every slot held and the given records queued."""
    return Load(
        now_ns=now_ns, free_slot_count=0,
        slot_remaining_work_ns=list(slot_remaining_work_ns), queued=list(queued),
    )


def run_order(state, names):
    """Start and finish records one at a time and return the order they ran in."""
    order = []
    for _ in names:
        attempt = state.start()
        order.append(attempt.attempt_id)
        state.finish(attempt.attempt_id, output=b"")
    return order


class BoundedFifoTests(unittest.TestCase):
    def test_accepts_into_free_slot_even_with_zero_queue(self):
        policy = BoundedFifo(queue_capacity=0)
        load = Load(now_ns=0, free_slot_count=1, slot_remaining_work_ns=[], queued=[])

        reason = policy.decide(load, RecordEstimate(10, None)).rejection

        self.assertIsNone(reason)

    def test_rejects_when_slots_are_held_and_queue_is_full(self):
        policy = BoundedFifo(queue_capacity=1)

        reason = policy.decide(full_load(RecordEstimate(10, None)), RecordEstimate(10, None)).rejection

        self.assertEqual(reason, "OVERLOADED")

    def test_runs_queued_records_in_acceptance_order(self):
        state = WorkerState("worker-1", 1, 0, policy=BoundedFifo(queue_capacity=3))
        for name in "abcd":
            state.admit(make_attempt(name), 1)

        order = run_order(state, "abcd")

        self.assertEqual(order, ["a", "b", "c", "d"])


class WorkCapFifoTests(unittest.TestCase):
    def test_accepts_when_queued_work_reaches_cap_exactly(self):
        policy = WorkCapFifo(queue_capacity=4, max_queued_work_ns=30)

        reason = policy.decide(full_load(RecordEstimate(20, None)), RecordEstimate(10, None)).rejection

        self.assertIsNone(reason)

    def test_rejects_when_queued_work_would_exceed_cap(self):
        policy = WorkCapFifo(queue_capacity=4, max_queued_work_ns=30)

        reason = policy.decide(full_load(RecordEstimate(20, None)), RecordEstimate(11, None)).rejection

        self.assertEqual(reason, "OVERLOADED")

    def test_rejects_when_queue_is_full_even_under_work_cap(self):
        policy = WorkCapFifo(queue_capacity=1, max_queued_work_ns=1_000)

        reason = policy.decide(full_load(RecordEstimate(1, None)), RecordEstimate(1, None)).rejection

        self.assertEqual(reason, "OVERLOADED")

    def test_accepts_any_work_into_free_slot(self):
        policy = WorkCapFifo(queue_capacity=0, max_queued_work_ns=0)
        load = Load(now_ns=0, free_slot_count=1, slot_remaining_work_ns=[], queued=[])

        reason = policy.decide(load, RecordEstimate(1_000, None)).rejection

        self.assertIsNone(reason)

    def test_state_rejects_by_queued_work_below_queue_capacity(self):
        policy = WorkCapFifo(queue_capacity=10, max_queued_work_ns=30)
        state = WorkerState("worker-1", 1, 0, policy=policy)
        state.admit(make_attempt("running", 100), 1)
        for name in "abc":
            state.admit(make_attempt(name, 10), 1)

        with self.assertRaises(AdmissionRejected) as rejected:
            state.admit(make_attempt("d", 1), 1)

        self.assertEqual(rejected.exception.reason, "OVERLOADED")
        self.assertEqual(state.snapshot().queued_count, 3)

    def test_runs_queued_records_in_acceptance_order(self):
        policy = WorkCapFifo(queue_capacity=4, max_queued_work_ns=100)
        state = WorkerState("worker-1", 1, 0, policy=policy)
        for name, work_ns in [("a", 10), ("b", 30), ("c", 20)]:
            state.admit(make_attempt(name, work_ns), 1)

        order = run_order(state, "abc")

        self.assertEqual(order, ["a", "b", "c"])


class DeadlineAwareTests(unittest.TestCase):
    def test_accepts_when_every_planned_record_meets_its_deadline(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(RecordEstimate(10, 30))

        # Planned: candidate 10..20, then the queued record 20..30.
        reason = policy.decide(load, RecordEstimate(10, 20)).rejection

        self.assertIsNone(reason)

    def test_rejects_candidate_that_would_miss_its_own_deadline(self):
        policy = DeadlineAware(queue_capacity=4)
        load = Load(now_ns=100, free_slot_count=1, slot_remaining_work_ns=[], queued=[])

        reason = policy.decide(load, RecordEstimate(50, 149)).rejection

        self.assertEqual(reason, "DEADLINE_INFEASIBLE")

    def test_rejects_earlier_deadline_that_would_make_queued_record_late(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(RecordEstimate(10, 25))

        # The candidate would run 10..20 and push the queued record to 20..30.
        reason = policy.decide(load, RecordEstimate(10, 20)).rejection

        self.assertEqual(reason, "DEADLINE_INFEASIBLE")

    def test_rejects_full_queue_as_overloaded(self):
        policy = DeadlineAware(queue_capacity=1)
        load = full_load(RecordEstimate(10, None))

        reason = policy.decide(load, RecordEstimate(10, None)).rejection

        self.assertEqual(reason, "OVERLOADED")

    def test_plans_on_the_slot_that_frees_first(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(slot_remaining_work_ns=(100, 10))

        # Only the slot free at 10 lets the candidate end by 70.
        reason = policy.decide(load, RecordEstimate(50, 70)).rejection

        self.assertIsNone(reason)

    def test_record_without_deadline_is_planned_last(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(RecordEstimate(10, 30))

        reason = policy.decide(load, RecordEstimate(1_000, None)).rejection

        self.assertIsNone(reason)

    def test_freed_slot_goes_to_earliest_deadline_then_acceptance_order(self):
        state = WorkerState("worker-1", 1, 0, policy=DeadlineAware(queue_capacity=4))
        deadlines_ns = {"late": 900, "none": None, "tie-1": 500, "tie-2": 500}
        with patch("src.worker.state.monotonic_ns", return_value=0):
            state.admit(make_attempt("running"), 1)
            for name, deadline_ns in deadlines_ns.items():
                state.admit_with_status(make_attempt(name), 1, deadline_ns=deadline_ns)

            order = run_order(state, ["running", "tie-1", "tie-2", "late", "none"])

        self.assertEqual(order, ["running", "tie-1", "tie-2", "late", "none"])


class FirstTokenDeadlineTests(unittest.TestCase):
    def test_first_token_by_the_deadline_is_enough(self):
        policy = DeadlineAware(queue_capacity=4)

        # Planned: the candidate starts at 10 and its first token comes at 15;
        # its work runs to 110, past the deadline, which does not matter.
        reason = policy.decide(
            full_load(slot_remaining_work_ns=(10,)),
            RecordEstimate(100, 20, estimated_first_token_ns=5),
        ).rejection

        self.assertIsNone(reason)

    def test_slot_stays_held_for_the_whole_work_of_earlier_records(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(
            RecordEstimate(100, 20, estimated_first_token_ns=5), slot_remaining_work_ns=(10,),
        )

        # The queued record runs 10..110, so the candidate's first token comes at 120.
        reason = policy.decide(load, RecordEstimate(10, 50, estimated_first_token_ns=10)).rejection

        self.assertEqual(reason, "DEADLINE_INFEASIBLE")

    def test_without_a_first_token_estimate_the_whole_work_must_fit(self):
        policy = DeadlineAware(queue_capacity=4)

        reason = policy.decide(full_load(slot_remaining_work_ns=(10,)), RecordEstimate(100, 20)).rejection

        self.assertEqual(reason, "DEADLINE_INFEASIBLE")

    def test_state_passes_the_first_token_estimate_to_the_policy(self):
        state = WorkerState("worker-1", 1, 0, policy=DeadlineAware(queue_capacity=4))
        with patch("src.worker.state.monotonic_ns", return_value=0):
            state.admit(make_attempt("running", work_ns=100), 1)

            result = state.admit_with_status(
                make_attempt("streaming", work_ns=1_000, first_token_ns=10), 1, deadline_ns=150,
            )

        self.assertFalse(result.duplicate)
        self.assertEqual(state.snapshot().queued_count, 1)


class ActiveBoundTests(unittest.TestCase):
    def test_active_records_never_exceed_slots_plus_queue_capacity(self):
        policies = [
            BoundedFifo(queue_capacity=3),
            WorkCapFifo(queue_capacity=3, max_queued_work_ns=10**12),
            DeadlineAware(queue_capacity=3),
        ]
        for policy in policies:
            with self.subTest(policy=type(policy).__name__):
                state = WorkerState("worker-1", 1, 0, slots=2, policy=policy)
                active_counts = []
                reasons = []

                for index in range(10):
                    try:
                        state.admit(make_attempt(f"attempt-{index}"), 1)
                    except AdmissionRejected as rejected:
                        reasons.append(rejected.reason)
                    snapshot = state.snapshot()
                    active_counts.append(snapshot.running_count + snapshot.queued_count)

                self.assertEqual(max(active_counts), 5)
                self.assertEqual(reasons, ["OVERLOADED"] * 5)


def request(attempt_id, work_ns, budget_ns):
    payload = json.dumps({"work_ns": work_ns}).encode()
    return pb.ExecuteRequest(
        worker_id="worker-1", expected_worker_session=1,
        identity=pb.AttemptIdentity(
            request_id=f"request-{attempt_id}", attempt_id=attempt_id,
            gateway_session="gateway-1", artifact_id="synthetic-v1",
            input_sha256=hashlib.sha256(payload).digest(),
        ),
        payload=payload, remaining_budget_ns=budget_ns,
    )


class PolicyServerTests(unittest.TestCase):
    def test_deadline_infeasible_reaches_the_client(self):
        server = WorkerServer("127.0.0.1:0", policy=DeadlineAware(queue_capacity=4))
        server.start()
        self.addCleanup(server.stop)
        channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
        self.addCleanup(channel.close)
        stub = rpc.WorkerServiceStub(channel)

        messages = list(stub.Execute(request("a", 2_000_000_000, 1_000_000_000), timeout=5))

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].rejection.reason, pb.DEADLINE_INFEASIBLE)

    def test_streams_are_sized_from_the_policy_queue_capacity(self):
        release = Event()
        policy = WorkCapFifo(queue_capacity=80, max_queued_work_ns=10**12)
        server = WorkerServer(
            "127.0.0.1:0", queue_capacity=0, policy=policy,
            execute=lambda attempt: execute_synthetic(attempt, release=release),
        )
        server.start()
        self.addCleanup(server.stop)
        self.addCleanup(release.set)
        channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
        self.addCleanup(channel.close)
        stub = rpc.WorkerServiceStub(channel)

        # One slot and 80 queued records fill the policy, so one of 82
        # concurrent streams is rejected by the policy, not by the transport.
        # Sizing from the server's queue_capacity of 0 would allow only 65.
        streams = [
            stub.Execute(request(f"attempt-{index}", 0, 5_000_000_000), timeout=5)
            for index in range(82)
        ]
        first_messages = [next(stream) for stream in streams]
        release.set()

        admissions = [m.admission.disposition for m in first_messages if m.HasField("admission")]
        rejections = [m.rejection.reason for m in first_messages if m.HasField("rejection")]
        self.assertEqual(admissions, [pb.ACCEPTED] * 81)
        self.assertEqual(rejections, [pb.OVERLOADED])


if __name__ == "__main__":
    unittest.main()
