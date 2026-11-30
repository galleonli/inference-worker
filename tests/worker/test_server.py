import hashlib
import json
from threading import Event
from time import monotonic_ns
import unittest
from unittest.mock import patch

import grpc

from src.worker.executor import execute_synthetic
from src.worker.generated import worker_pb2 as pb
from src.worker.generated import worker_pb2_grpc as rpc
from src.worker.server import WorkerServer, WorkerService


def request(attempt_id="a", work_ns=0, text="hello", budget_ns=5_000_000_000):
    payload = json.dumps({"work_ns": work_ns, "text": text}).encode()
    return pb.ExecuteRequest(
        worker_id="worker-1", expected_worker_session=1,
        identity=pb.AttemptIdentity(
            request_id=f"request-{attempt_id}", attempt_id=attempt_id,
            gateway_session="gateway-1", artifact_id="synthetic-v1",
            input_sha256=hashlib.sha256(payload).digest(),
        ),
        payload=payload, remaining_budget_ns=budget_ns,
    )


class WorkerRPCTests(unittest.TestCase):
    def setUp(self):
        self.started, self.release, self.compute_finished = Event(), Event(), Event()
        self.recorded_finish = Event()
        self.receipt_ready, self.send_receipt = Event(), Event()
        self.release.set()
        self.executed = []
        self.fail_attempts = set()
        self.server = None

    def hold_receipt(self, drop=False):
        original_execute = WorkerService.Execute

        def execute(service, req, context):
            events = original_execute(service, req, context)
            try:
                for event in events:
                    if (
                        req.identity.attempt_id == "a"
                        and event.HasField("admission")
                        and event.admission.disposition == pb.ACCEPTED
                    ):
                        # Admission is committed, but gRPC has not sent the receipt.
                        self.held_receipt = event.admission.receipt
                        self.receipt_ready.set()
                        if not self.send_receipt.wait(timeout=5):
                            context.abort(grpc.StatusCode.INTERNAL, "receipt barrier timed out")
                        if drop:
                            context.abort(grpc.StatusCode.UNAVAILABLE, "injected reply loss")
                    yield event
            finally:
                events.close()

        patcher = patch.object(WorkerService, "Execute", execute)
        patcher.start()
        self.addCleanup(patcher.stop)

    def start_worker(self, queue_capacity=0, **options):
        def execute(attempt):
            self.executed.append(attempt.attempt_id)
            if attempt.attempt_id in self.fail_attempts:
                raise RuntimeError("test failure")
            return execute_synthetic(
                attempt, started=self.started, release=self.release,
                finished=self.compute_finished,
            )

        self.server = WorkerServer("127.0.0.1:0", queue_capacity=queue_capacity, execute=execute, **options)
        original_finish = self.server.state.finish

        def finish(*args, **kwargs):
            result = original_finish(*args, **kwargs)
            self.recorded_finish.set()
            return result

        self.finish_patch = patch.object(self.server.state, "finish", side_effect=finish)
        self.finish_patch.start()
        self.server.start()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{self.server.port}")
        grpc.channel_ready_future(self.channel).result(timeout=5)
        self.stub = rpc.WorkerServiceStub(self.channel)

    def tearDown(self):
        self.send_receipt.set()
        self.release.set()
        if self.server is not None:
            self.channel.close()
            self.server.stop()
            self.finish_patch.stop()

    def snapshot(self, poll_id="poll-1", session=1):
        return self.stub.GetWorkerState(pb.GetWorkerStateRequest(
            worker_id="worker-1", expected_worker_session=session,
            poll_id=poll_id, gateway_session="gateway-1",
        ), timeout=5)

    def test_expired_records_allow_new_rpc_without_restart(self):
        offset = 0

        def now():
            return monotonic_ns() + offset

        with patch("src.worker.state.monotonic_ns", side_effect=now), \
                patch("src.worker.server.monotonic_ns", side_effect=now):
            self.start_worker(record_capacity=1, retention_ns=10_000_000)
            original = list(self.stub.Execute(request("a"), timeout=5))
            duplicate = list(self.stub.Execute(request("a"), timeout=5))
            self.assertEqual(duplicate[0].admission.disposition, pb.DUPLICATE_COMPLETED)
            self.assertEqual(duplicate[0].admission.receipt, original[0].admission.receipt)
            self.assertEqual(duplicate[1].outcome, original[1].outcome)
            rejected = list(self.stub.Execute(request("b"), timeout=5))
            self.assertEqual(rejected[0].rejection.reason, pb.METADATA_CAPACITY)

            # Advance both local clocks beyond the original five-second budget.
            offset = 6_000_000_000
            accepted = list(self.stub.Execute(request("b"), timeout=5))
            self.assertEqual(accepted[0].admission.disposition, pb.ACCEPTED)
            self.assertEqual(accepted[1].outcome.code, pb.SUCCESS)
            self.assertEqual(self.executed, ["a", "b"])

    def test_receipt_result_and_fresh_snapshot(self):
        self.start_worker()
        req = request()
        messages = list(self.stub.Execute(req, timeout=5))
        self.assertEqual([m.WhichOneof("event") for m in messages], ["admission", "outcome"])
        self.assertEqual(messages[0].admission.disposition, pb.ACCEPTED)
        self.assertEqual(messages[1].outcome.code, pb.SUCCESS)
        self.assertEqual(messages[1].outcome.state, pb.EXECUTION_FINISHED)
        self.assertTrue(messages[1].outcome.HasField("execution_duration_ns"))
        self.assertEqual(messages[1].outcome.output, req.payload)
        for message in messages:
            self.assertEqual(message.identity, req.identity)
            self.assertEqual((message.worker_id, message.worker_session), ("worker-1", 1))
        first, second = self.snapshot(), self.snapshot("poll-2")
        self.assertEqual(second.poll_id, "poll-2")
        self.assertEqual(second.gateway_session, "gateway-1")
        self.assertGreater(first.state_seq, messages[1].outcome.state_seq)
        self.assertGreater(second.state_seq, first.state_seq)
        self.assertEqual((second.running_count, second.queued_count), (0, 0))
        self.assertEqual(second.artifacts[0].artifact_id, "synthetic-v1")
        self.assertTrue(second.artifacts[0].ready)

    def test_active_duplicate_closes_without_cancelling_original(self):
        self.start_worker()
        self.release.clear()
        req = request()
        original = self.stub.Execute(req, timeout=5)
        admission = next(original).admission
        self.assertTrue(self.started.wait(timeout=5))
        duplicate = list(self.stub.Execute(req, timeout=5))
        self.assertEqual(len(duplicate), 1)
        self.assertEqual(duplicate[0].admission.disposition, pb.DUPLICATE_ACTIVE)
        self.assertEqual(duplicate[0].admission.receipt, admission.receipt)
        # A fresh poll can cover admission while the computation is held.
        snapshot = self.snapshot()
        self.assertGreater(snapshot.state_seq, admission.receipt.admission_seq)
        self.assertEqual(snapshot.running_count, 1)
        self.assertFalse(self.compute_finished.is_set())
        self.release.set()
        self.assertEqual(next(original).outcome.code, pb.SUCCESS)
        self.assertEqual(list(original), [])
        self.assertEqual(self.executed, ["a"])

    def test_completed_duplicate_replays_result(self):
        self.start_worker()
        req = request()
        first = list(self.stub.Execute(req, timeout=5))
        second = list(self.stub.Execute(req, timeout=5))
        self.assertEqual(second[0].admission.disposition, pb.DUPLICATE_COMPLETED)
        self.assertEqual(second[0].admission.receipt, first[0].admission.receipt)
        self.assertEqual(second[1].outcome, first[1].outcome)
        self.assertEqual(self.executed, ["a"])

    def test_snapshot_and_completion_before_delayed_receipt(self):
        self.hold_receipt()
        self.start_worker()
        self.release.clear()
        req = request()
        original = self.stub.Execute(req, timeout=5)
        self.assertTrue(self.receipt_ready.wait(timeout=5))
        self.assertTrue(self.started.wait(timeout=5))

        covering = self.snapshot()
        self.assertGreater(covering.state_seq, self.held_receipt.admission_seq)
        self.assertEqual((covering.running_count, covering.queued_count), (1, 0))
        self.assertFalse(self.compute_finished.is_set())

        # Execution can finish even while its first reply is held.
        self.release.set()
        self.assertTrue(self.recorded_finish.wait(timeout=5))
        self.assertTrue(self.compute_finished.is_set())
        completed = self.snapshot("poll-2")
        self.assertEqual((completed.running_count, completed.queued_count), (0, 0))
        self.send_receipt.set()

        messages = list(original)
        self.assertEqual([m.WhichOneof("event") for m in messages], ["admission", "outcome"])
        self.assertEqual(messages[0].admission.receipt, self.held_receipt)
        self.assertEqual(messages[1].outcome.code, pb.SUCCESS)
        self.assertEqual(messages[1].outcome.output, req.payload)
        self.assertGreater(messages[1].outcome.state_seq, covering.state_seq)
        self.assertGreater(completed.state_seq, messages[1].outcome.state_seq)
        self.assertEqual(self.executed, ["a"])

    def test_lost_receipt_keeps_execution_and_replays_duplicate(self):
        self.hold_receipt(drop=True)
        self.start_worker()
        self.release.clear()
        req = request()
        original = self.stub.Execute(req, timeout=5)
        self.assertTrue(self.receipt_ready.wait(timeout=5))
        self.assertTrue(self.started.wait(timeout=5))
        cancelled = Event()
        original_cancel = self.server.state.cancel

        def cancel(attempt_id, *, admission_seq=None):
            result = original_cancel(attempt_id, admission_seq=admission_seq)
            if attempt_id == "a":
                cancelled.set()
            return result

        with patch.object(self.server.state, "cancel", side_effect=cancel):
            self.send_receipt.set()
            with self.assertRaises(grpc.RpcError) as lost:
                next(original)
            self.assertEqual(lost.exception.code(), grpc.StatusCode.UNAVAILABLE)
            self.assertTrue(cancelled.wait(timeout=5))

        self.assertFalse(self.compute_finished.is_set())
        snapshot = self.snapshot()
        self.assertEqual((snapshot.running_count, snapshot.queued_count), (1, 0))
        self.assertGreater(snapshot.state_seq, self.held_receipt.admission_seq)
        rejected = list(self.stub.Execute(request("b"), timeout=5))
        self.assertEqual(rejected[0].rejection.reason, pb.OVERLOADED)
        duplicate = list(self.stub.Execute(req, timeout=5))
        self.assertEqual(len(duplicate), 1)
        self.assertEqual(duplicate[0].admission.disposition, pb.DUPLICATE_ACTIVE)
        self.assertEqual(duplicate[0].admission.receipt, self.held_receipt)
        self.assertEqual(self.executed, ["a"])

        self.release.set()
        self.assertTrue(self.recorded_finish.wait(timeout=5))
        self.assertTrue(self.compute_finished.is_set())
        replay = list(self.stub.Execute(req, timeout=5))
        self.assertEqual(replay[0].admission.disposition, pb.DUPLICATE_COMPLETED)
        self.assertEqual(replay[0].admission.receipt, self.held_receipt)
        self.assertEqual(replay[1].outcome.code, pb.SUCCESS)
        self.assertEqual(replay[1].outcome.output, req.payload)
        self.assertEqual(self.executed, ["a"])
        self.assertEqual(self.snapshot("poll-2").running_count, 0)
        result = list(self.stub.Execute(request("c"), timeout=5))
        self.assertEqual(result[-1].outcome.code, pb.SUCCESS)
        self.assertEqual(self.executed, ["a", "c"])

    def test_conflicting_duplicate_is_not_overload(self):
        self.start_worker()
        self.release.clear()
        original = self.stub.Execute(request(), timeout=5)
        next(original)
        conflict = list(self.stub.Execute(request(text="different"), timeout=5))
        self.assertEqual(conflict[0].rejection.reason, pb.ATTEMPT_ID_CONFLICT)
        self.release.set()
        self.assertEqual(next(original).outcome.code, pb.SUCCESS)

    def test_running_rpc_cancellation_keeps_slot(self):
        self.start_worker()
        self.release.clear()
        original = self.stub.Execute(request(), timeout=5)
        next(original)
        self.assertTrue(self.started.wait(timeout=5))
        cancelled = Event()
        original_cancel = self.server.state.cancel

        def cancel(attempt_id, *, admission_seq=None):
            result = original_cancel(attempt_id, admission_seq=admission_seq)
            if attempt_id == "a":
                cancelled.set()
            return result

        with patch.object(self.server.state, "cancel", side_effect=cancel):
            original.cancel()
            self.assertTrue(cancelled.wait(timeout=5))
        self.assertFalse(self.compute_finished.is_set())
        self.assertEqual(self.snapshot().running_count, 1)
        rejected = list(self.stub.Execute(request("b"), timeout=5))
        self.assertEqual(rejected[0].rejection.reason, pb.OVERLOADED)
        self.assertEqual(self.executed, ["a"])
        self.release.set()
        self.assertTrue(self.recorded_finish.wait(timeout=5))
        self.assertTrue(self.compute_finished.is_set())
        result = list(self.stub.Execute(request("c"), timeout=5))
        self.assertEqual(result[-1].outcome.code, pb.SUCCESS)

    def test_queued_budget_expiry_prevents_execution(self):
        self.start_worker(queue_capacity=1)
        self.release.clear()
        original = self.stub.Execute(request(), timeout=5)
        next(original)
        self.assertTrue(self.started.wait(timeout=5))
        queued = self.stub.Execute(request("b", budget_ns=100_000_000), timeout=5)
        self.assertEqual(next(queued).admission.disposition, pb.ACCEPTED)
        with self.assertRaises(grpc.RpcError) as expired:
            list(queued)
        self.assertEqual(expired.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertEqual(self.snapshot().queued_count, 0)
        self.release.set()
        self.assertEqual(next(original).outcome.code, pb.SUCCESS)
        self.assertEqual(self.executed, ["a"])

    def test_invalid_requests_are_rejected_before_admission(self):
        self.start_worker()
        cases = []
        req = request()
        req.expected_worker_session = 2
        cases.append((req, pb.SESSION_MISMATCH))
        req = request()
        req.identity.input_sha256 = b"bad"
        cases.append((req, pb.INVALID_INPUT))
        req = request()
        req.identity.artifact_id = "unknown"
        cases.append((req, pb.ARTIFACT_UNAVAILABLE))
        req = request(budget_ns=0)
        cases.append((req, pb.DEADLINE_EXHAUSTED))
        req = request(work_ns=-1)
        cases.append((req, pb.INVALID_INPUT))
        req = request()
        req.ClearField("identity")
        cases.append((req, pb.INVALID_INPUT))
        for req, reason in cases:
            with self.subTest(reason=reason, request=req):
                messages = list(self.stub.Execute(req, timeout=5))
                self.assertEqual(len(messages), 1)
                self.assertEqual(messages[0].rejection.reason, reason)
        self.assertEqual(self.executed, [])
        self.assertEqual(self.snapshot().running_count, 0)

    def test_queued_rpc_cancellation_removes_task(self):
        self.start_worker(queue_capacity=1)
        self.release.clear()
        original = self.stub.Execute(request(), timeout=5)
        next(original)
        self.assertTrue(self.started.wait(timeout=5))
        queued = self.stub.Execute(request("b"), timeout=5)
        next(queued)
        cancelled = Event()
        original_cancel = self.server.state.cancel

        def cancel(attempt_id, *, admission_seq=None):
            result = original_cancel(attempt_id, admission_seq=admission_seq)
            if attempt_id == "b":
                cancelled.set()
            return result

        with patch.object(self.server.state, "cancel", side_effect=cancel):
            queued.cancel()
            self.assertTrue(cancelled.wait(timeout=5))
        self.assertEqual(self.snapshot().queued_count, 0)
        self.release.set()
        self.assertEqual(next(original).outcome.code, pb.SUCCESS)
        self.assertEqual(self.executed, ["a"])

    def test_rpc_deadline_keeps_running_slot(self):
        self.start_worker()
        self.release.clear()
        original = self.stub.Execute(request(), timeout=0.2)
        next(original)
        self.assertTrue(self.started.wait(timeout=5))
        with self.assertRaises(grpc.RpcError) as expired:
            list(original)
        self.assertEqual(expired.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertFalse(self.compute_finished.is_set())
        rejected = list(self.stub.Execute(request("b"), timeout=5))
        self.assertEqual(rejected[0].rejection.reason, pb.OVERLOADED)

    def test_execution_failure_is_an_outcome(self):
        self.start_worker()
        self.fail_attempts.add("a")
        messages = list(self.stub.Execute(request(), timeout=5))
        self.assertEqual(messages[0].admission.disposition, pb.ACCEPTED)
        self.assertEqual(messages[1].outcome.state, pb.EXECUTION_FINISHED)
        self.assertEqual(messages[1].outcome.code, pb.EXECUTION_FAILED)
        self.assertFalse(messages[1].outcome.HasField("output"))
        self.assertEqual(list(self.stub.Execute(request("b"), timeout=5))[-1].outcome.code, pb.SUCCESS)

    def test_old_session_poll_has_no_snapshot(self):
        self.start_worker()
        with self.assertRaises(grpc.RpcError) as rejected:
            self.snapshot(session=2)
        self.assertEqual(rejected.exception.code(), grpc.StatusCode.FAILED_PRECONDITION)


if __name__ == "__main__":
    unittest.main()
