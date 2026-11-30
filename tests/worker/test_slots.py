import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import patch

import grpc

from src.worker.executor import execute_synthetic, run_worker
from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.server import WorkerServer
from src.worker.state import AdmissionRejected, Attempt, WorkerState


def make_attempt(attempt_id, work_ns=20):
    return Attempt(
        request_id=f"request-{attempt_id}",
        attempt_id=attempt_id,
        gateway_session="gateway-1",
        artifact_id="v1",
        payload=attempt_id.encode(),
        estimated_work_ns=work_ns,
    )


class BlockingExecutor:
    """Records each started attempt and holds it until release is set."""

    def __init__(self):
        self.started = {}
        self.release = Event()

    def expect(self, *attempt_ids):
        for attempt_id in attempt_ids:
            self.started[attempt_id] = Event()

    def __call__(self, attempt):
        self.started[attempt.attempt_id].set()
        return execute_synthetic(attempt, release=self.release)


class SlotStateTests(unittest.TestCase):
    def test_total_capacity_is_slots_plus_queue_capacity(self):
        state = WorkerState("worker-1", 1, queue_capacity=1, slots=2)
        for name in "abc":
            state.admit(make_attempt(name), 1)

        with self.assertRaises(AdmissionRejected) as rejected:
            state.admit(make_attempt("d"), 1)

        self.assertEqual(rejected.exception.reason, "OVERLOADED")
        snapshot = state.snapshot()
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (2, 1))

    def test_start_claims_reserved_records_in_reservation_order(self):
        state = WorkerState("worker-1", 1, queue_capacity=0, slots=2)
        state.admit(make_attempt("a"), 1)
        state.admit(make_attempt("b"), 1)

        first, second, third = state.start(), state.start(), state.start()

        self.assertEqual([first.attempt_id, second.attempt_id], ["a", "b"])
        self.assertIsNone(third)

    def test_finish_moves_queue_head_into_freed_slot(self):
        state = WorkerState("worker-1", 1, queue_capacity=1, slots=2)
        for name in "abc":
            state.admit(make_attempt(name), 1)
        state.start()
        state.start()

        state.finish("a", output=b"a")

        self.assertEqual(state.start().attempt_id, "c")
        snapshot = state.snapshot()
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (2, 0))

    def test_cancelling_reserved_record_moves_queue_head_into_slot(self):
        state = WorkerState("worker-1", 1, queue_capacity=1, slots=2)
        for name in "abc":
            state.admit(make_attempt(name), 1)
        state.start()

        cancelled = state.cancel("b")

        self.assertTrue(cancelled)
        self.assertEqual(state.start().attempt_id, "c")
        self.assertEqual(state.snapshot().queued_count, 0)

    def test_snapshot_sums_remaining_work_over_slots(self):
        state = WorkerState("worker-1", 1, queue_capacity=1, slots=2)
        state.admit(make_attempt("a", 20), 1)
        state.admit(make_attempt("b", 30), 1)
        state.admit(make_attempt("c", 40), 1)

        with patch("src.worker.state.monotonic_ns", side_effect=[100, 105]):
            state.start()
            snapshot = state.snapshot()

        # A started 5 ns ago has 15 left; reserved B counts in full.
        self.assertEqual(snapshot.remaining_running_work_ns, 15 + 30)
        self.assertEqual(snapshot.running_count, 2)
        self.assertEqual(snapshot.queued_work_ns, 40)


class SlotLoopTests(unittest.TestCase):
    def test_each_slot_executes_at_the_same_time(self):
        state = WorkerState("worker-1", 1, queue_capacity=0, slots=3)
        execute = BlockingExecutor()
        execute.expect("a", "b", "c")
        for name in "abc":
            state.admit(make_attempt(name), 1)

        with ThreadPoolExecutor(max_workers=3) as pool:
            loops = [pool.submit(run_worker, state, execute) for _ in range(3)]
            try:
                all_started = all(event.wait(timeout=5) for event in execute.started.values())
                running = state.snapshot().running_count
            finally:
                state.close()
                execute.release.set()
            for loop in loops:
                loop.result(timeout=5)

        self.assertTrue(all_started)
        self.assertEqual(running, 3)

    def test_close_drains_slots_and_queue(self):
        state = WorkerState("worker-1", 1, queue_capacity=2, slots=2)
        execute = BlockingExecutor()
        execute.expect("a", "b", "c", "d")
        for name in "abcd":
            state.admit(make_attempt(name), 1)

        with ThreadPoolExecutor(max_workers=2) as pool:
            loops = [pool.submit(run_worker, state, execute) for _ in range(2)]
            try:
                slots_started = all(execute.started[name].wait(timeout=5) for name in "ab")
                state.close()
            finally:
                execute.release.set()
            for loop in loops:
                loop.result(timeout=5)

        self.assertTrue(slots_started)
        for name in "abcd":
            self.assertEqual(state.outcome(name).output, name.encode())
        snapshot = state.snapshot()
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (0, 0))


def request(attempt_id):
    payload = json.dumps({"work_ns": 0}).encode()
    return pb.ExecuteRequest(
        worker_id="worker-1", expected_worker_session=1,
        identity=pb.AttemptIdentity(
            request_id=f"request-{attempt_id}", attempt_id=attempt_id,
            gateway_session="gateway-1", artifact_id="synthetic-v1",
            input_sha256=hashlib.sha256(payload).digest(),
        ),
        payload=payload, remaining_budget_ns=5_000_000_000,
    )


class SlotServerTests(unittest.TestCase):
    def test_server_runs_one_executor_thread_per_slot(self):
        execute = BlockingExecutor()
        execute.expect("a", "b")
        server = WorkerServer("127.0.0.1:0", queue_capacity=0, execute=execute, slots=2)
        server.start()
        self.addCleanup(server.stop)
        self.addCleanup(execute.release.set)
        channel = grpc.insecure_channel(f"127.0.0.1:{server.port}")
        self.addCleanup(channel.close)
        stub = rpc.WorkerServiceStub(channel)

        streams = [stub.Execute(request(name), timeout=5) for name in "ab"]
        admissions = [next(stream).admission.disposition for stream in streams]
        both_started = all(event.wait(timeout=5) for event in execute.started.values())
        execute.release.set()
        outcomes = [next(stream).outcome.code for stream in streams]

        self.assertEqual(admissions, [pb.ACCEPTED, pb.ACCEPTED])
        self.assertTrue(both_started)
        self.assertEqual(outcomes, [pb.SUCCESS, pb.SUCCESS])


if __name__ == "__main__":
    unittest.main()
