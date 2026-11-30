import hashlib
import json
import unittest
from unittest.mock import patch

import grpc

from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.policy import (
    BoundedFifo, DeadlineAware, Load, RecordEstimate, WorkCapFifo,
)
from src.worker.server import WorkerServer
from src.worker.state import AdmissionRejected, Attempt, WorkerState


def make_attempt(attempt_id, work_ns=10):
    return Attempt(
        request_id=f"request-{attempt_id}",
        attempt_id=attempt_id,
        gateway_session="gateway-1",
        artifact_id="v1",
        payload=attempt_id.encode(),
        estimated_work_ns=work_ns,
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

        reason = policy.rejection(load, RecordEstimate(10, None))

        self.assertIsNone(reason)

    def test_rejects_when_slots_are_held_and_queue_is_full(self):
        policy = BoundedFifo(queue_capacity=1)

        reason = policy.rejection(full_load(RecordEstimate(10, None)), RecordEstimate(10, None))

        self.assertEqual(reason, "OVERLOADED")

    def test_runs_queued_records_in_acceptance_order(self):
        state = WorkerState("worker-1", 1, 0, policy=BoundedFifo(queue_capacity=3))
        for name in "abcd":
            state.admit(make_attempt(name), 1)

        order = run_order(state, "abcd")

        self.assertEqual(order, ["a", "b", "c", "d"])


class WorkCapFifoTests(unittest.TestCase):
    def test_accepts_when_queued_work_reaches_cap_exactly(self):
        policy = WorkCapFifo(max_queued_work_ns=30)

        reason = policy.rejection(full_load(RecordEstimate(20, None)), RecordEstimate(10, None))

        self.assertIsNone(reason)

    def test_rejects_when_queued_work_would_exceed_cap(self):
        policy = WorkCapFifo(max_queued_work_ns=30)

        reason = policy.rejection(full_load(RecordEstimate(20, None)), RecordEstimate(11, None))

        self.assertEqual(reason, "OVERLOADED")

    def test_accepts_any_work_into_free_slot(self):
        policy = WorkCapFifo(max_queued_work_ns=0)
        load = Load(now_ns=0, free_slot_count=1, slot_remaining_work_ns=[], queued=[])

        reason = policy.rejection(load, RecordEstimate(1_000, None))

        self.assertIsNone(reason)

    def test_state_rejects_by_queued_work_not_queue_length(self):
        state = WorkerState("worker-1", 1, 0, policy=WorkCapFifo(max_queued_work_ns=30))
        state.admit(make_attempt("running", 100), 1)
        for name in "abc":
            state.admit(make_attempt(name, 10), 1)

        with self.assertRaises(AdmissionRejected) as rejected:
            state.admit(make_attempt("d", 1), 1)

        self.assertEqual(rejected.exception.reason, "OVERLOADED")
        self.assertEqual(state.snapshot().queued_count, 3)

    def test_runs_queued_records_in_acceptance_order(self):
        state = WorkerState("worker-1", 1, 0, policy=WorkCapFifo(max_queued_work_ns=100))
        for name, work_ns in [("a", 10), ("b", 30), ("c", 20)]:
            state.admit(make_attempt(name, work_ns), 1)

        order = run_order(state, "abc")

        self.assertEqual(order, ["a", "b", "c"])


class DeadlineAwareTests(unittest.TestCase):
    def test_accepts_when_every_planned_record_meets_its_deadline(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(RecordEstimate(10, 30))

        # Planned: candidate 10..20, then the queued record 20..30.
        reason = policy.rejection(load, RecordEstimate(10, 20))

        self.assertIsNone(reason)

    def test_rejects_candidate_that_would_miss_its_own_deadline(self):
        policy = DeadlineAware(queue_capacity=4)
        load = Load(now_ns=100, free_slot_count=1, slot_remaining_work_ns=[], queued=[])

        reason = policy.rejection(load, RecordEstimate(50, 149))

        self.assertEqual(reason, "DEADLINE_INFEASIBLE")

    def test_rejects_earlier_deadline_that_would_make_queued_record_late(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(RecordEstimate(10, 25))

        # The candidate would run 10..20 and push the queued record to 20..30.
        reason = policy.rejection(load, RecordEstimate(10, 20))

        self.assertEqual(reason, "DEADLINE_INFEASIBLE")

    def test_rejects_full_queue_as_overloaded(self):
        policy = DeadlineAware(queue_capacity=1)
        load = full_load(RecordEstimate(10, None))

        reason = policy.rejection(load, RecordEstimate(10, None))

        self.assertEqual(reason, "OVERLOADED")

    def test_plans_on_the_slot_that_frees_first(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(slot_remaining_work_ns=(100, 10))

        # Only the slot free at 10 lets the candidate end by 70.
        reason = policy.rejection(load, RecordEstimate(50, 70))

        self.assertIsNone(reason)

    def test_record_without_deadline_is_planned_last(self):
        policy = DeadlineAware(queue_capacity=4)
        load = full_load(RecordEstimate(10, 30))

        reason = policy.rejection(load, RecordEstimate(1_000, None))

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


if __name__ == "__main__":
    unittest.main()
