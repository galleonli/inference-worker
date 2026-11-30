import unittest
from unittest.mock import patch

import grpc

from bench.synthetic.replay import replay, send_request, summarize, validate_workload
from bench.synthetic.workload import generate_workload
from src.worker.executor import execute_synthetic
from src.worker.server import WorkerServer, WorkerService


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    def start_worker(self, execute=execute_synthetic, queue_capacity=0):
        server = WorkerServer("127.0.0.1:0", execute=execute, queue_capacity=queue_capacity)
        server.start()
        self.addCleanup(server.stop)
        return f"127.0.0.1:{server.port}"

    async def test_successful_replay_preserves_schedule(self):
        address = self.start_worker()
        workload = generate_workload(count=3, interval_ms=50, short_ms=0, long_ms=0)
        report = await replay(workload, address)
        self.assertEqual(report["mode"], "direct-worker")
        self.assertEqual(report["summary"]["status_counts"], {"success": 3})
        self.assertEqual(report["summary"]["goodput_per_second"], 20)
        self.assertEqual(report["summary"]["receipt_count"], 3)
        self.assertEqual(len({r["attempt_id"] for r in report["results"]}), 3)
        for request, result in zip(workload["requests"], report["results"]):
            self.assertEqual(result["arrival_ns"], request["arrival_ns"])
            self.assertEqual(result["deadline_ns"], request["deadline_ns"])
            self.assertGreaterEqual(result["sent_ns"], result["arrival_ns"])
            self.assertLess(result["finished_ns"], result["deadline_ns"])
            self.assertEqual(result["admission_status"], "accepted")
            self.assertGreater(result["execution_state_seq"], result["admission_seq"])
            self.assertGreater(result["response_bytes"], 0)

    async def test_new_arrival_does_not_wait_for_previous_completion(self):
        address = self.start_worker()
        workload = generate_workload(
            count=2, interval_ms=30, short_ms=250, long_ms=250,
        )
        report = await replay(workload, address)
        first, second = report["results"]
        self.assertEqual(first["status"], "success")
        self.assertEqual(second["status"], "rejected")
        self.assertEqual(second["reason"], "OVERLOADED")
        self.assertLess(second["sent_ns"], first["finished_ns"])
        self.assertEqual(report["summary"]["rejection_rate"], 0.5)

    async def test_timeout_keeps_admission_evidence(self):
        address = self.start_worker()
        workload = generate_workload(
            count=1, short_ms=250, long_ms=250, timeout_ms=100,
        )
        report = await replay(workload, address)
        result = report["results"][0]
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["admission_status"], "accepted")
        self.assertEqual(report["summary"]["goodput_per_second"], 0)
        self.assertEqual(report["summary"]["timeout_rate"], 1)
        self.assertIsNone(report["summary"]["p95_success_latency_ms"])

    async def test_expired_request_is_not_sent(self):
        request = generate_workload(count=1)["requests"][0]
        with patch("bench.synthetic.replay.monotonic_ns", return_value=2_000_000_000):
            result = await send_request(None, request, 0, "worker-1", 1, "run-1")
        self.assertEqual(result["status"], "expired_before_send")
        self.assertEqual(result["admission_status"], "not_sent")
        self.assertIsNone(result["sent_ns"])
        self.assertEqual(result["request_bytes"], 0)
        self.assertEqual(result["deadline_ns"], 1_000_000_000)

    async def test_sending_late_reduces_budget(self):
        class Stub:
            def Execute(self, message, timeout):
                self.budget = message.remaining_budget_ns
                self.timeout = timeout
                return Call()

        class Call:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

            def cancel(self):
                pass

        stub = Stub()
        request = generate_workload(count=1)["requests"][0]
        with patch("bench.synthetic.replay.monotonic_ns", return_value=400_000_000):
            result = await send_request(stub, request, 0, "worker-1", 1, "run-1")
        self.assertEqual(stub.budget, 600_000_000)
        self.assertEqual(stub.timeout, 0.6)
        self.assertEqual(result["status"], "unknown")

    async def test_missing_reply_is_not_rejection(self):
        def fail(service, request, context):
            context.abort(grpc.StatusCode.UNAVAILABLE, "test reply failure")

        with patch.object(WorkerService, "Execute", fail):
            address = self.start_worker()
            report = await replay(generate_workload(count=1), address)
        result = report["results"][0]
        self.assertEqual(result["status"], "transport_error")
        self.assertEqual(result["reason"], "UNAVAILABLE")
        self.assertEqual(result["admission_status"], "unknown")
        self.assertEqual(report["summary"]["rejection_rate"], 0)

    async def test_wrong_output_is_not_success(self):
        address = self.start_worker(execute=lambda attempt: b"wrong output")
        report = await replay(generate_workload(count=1), address)
        self.assertEqual(report["results"][0]["status"], "invalid_response")
        self.assertEqual(report["summary"]["goodput_per_second"], 0)

    async def test_snapshots_observe_queued_work(self):
        address = self.start_worker(queue_capacity=1)
        workload = generate_workload(count=2, interval_ms=20, short_ms=150, long_ms=150)
        report = await replay(workload, address, poll_interval_ms=10)
        samples = report["snapshots"]
        self.assertEqual(report["summary"]["status_counts"], {"success": 2})
        self.assertEqual(report["summary"]["max_sampled_queued_count"], 1)
        self.assertEqual(report["summary"]["snapshot_error_count"], 0)
        self.assertGreater(report["summary"]["snapshot_request_bytes"], 0)
        self.assertGreater(report["summary"]["snapshot_response_bytes"], 0)
        sequences = [sample["state_seq"] for sample in samples]
        self.assertEqual(sequences, sorted(set(sequences)))
        for sample in samples:
            self.assertEqual(sample["scheduled_ns"] % 10_000_000, 0)
            self.assertGreaterEqual(sample["received_ns"], sample["sent_ns"])
            if sample["queued_count"] == 1:
                self.assertEqual(sample["queued_work_ns"], 150_000_000)
                self.assertEqual(sample["running_count"], 1)

    async def test_invalid_snapshots_do_not_report_zero_load(self):
        original = WorkerService.GetWorkerState

        def wrong_session(service, request, context):
            snapshot = original(service, request, context)
            snapshot.worker_session += 1
            return snapshot

        with patch.object(WorkerService, "GetWorkerState", wrong_session):
            address = self.start_worker()
            report = await replay(generate_workload(count=1), address)
        self.assertEqual(report["summary"]["status_counts"], {"success": 1})
        self.assertEqual(report["summary"]["snapshot_count"], 0)
        self.assertGreater(report["summary"]["snapshot_error_count"], 0)
        self.assertIsNone(report["summary"]["max_sampled_queued_count"])
        for sample in report["snapshots"]:
            self.assertEqual(sample["status"], "invalid_response")
            self.assertNotIn("queued_work_ns", sample)

    async def test_poll_failure_does_not_stop_requests(self):
        def unavailable(service, request, context):
            context.abort(grpc.StatusCode.UNAVAILABLE, "test poll failure")

        with patch.object(WorkerService, "GetWorkerState", unavailable):
            address = self.start_worker()
            report = await replay(generate_workload(count=1), address)
        self.assertEqual(report["summary"]["status_counts"], {"success": 1})
        self.assertEqual(report["summary"]["snapshot_count"], 0)
        self.assertGreater(report["summary"]["snapshot_error_count"], 0)
        self.assertIsNone(report["summary"]["max_sampled_queued_count"])
        self.assertEqual(report["snapshots"][0]["reason"], "UNAVAILABLE")


class SummaryTests(unittest.TestCase):
    def test_goodput_uses_arrival_window_and_latency_includes_waiting(self):
        workload = generate_workload(count=2, interval_ms=10)
        results = [
            dict(
                arrival_ns=0, sent_ns=1_000_000, receipt_ns=2_000_000,
                finished_ns=30_000_000, status="success", reason=None,
                request_bytes=10, response_bytes=20,
            ),
            dict(
                arrival_ns=10_000_000, sent_ns=None, receipt_ns=None,
                finished_ns=2_000_000_000, status="expired_before_send", reason=None,
                request_bytes=0, response_bytes=0,
            ),
        ]
        summary = summarize(workload, results)
        self.assertEqual(summary["goodput_per_second"], 50)
        self.assertEqual(summary["p95_success_latency_ms"], 30)
        self.assertEqual(summary["max_send_lag_ms"], 1)
        self.assertEqual(summary["timeout_rate"], 0.5)

    def test_invalid_trace_fails_before_connecting(self):
        workload = generate_workload(count=2)
        workload["requests"][1]["request_id"] = workload["requests"][0]["request_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_workload(workload)
        with self.assertRaisesRegex(ValueError, "JSON object"):
            validate_workload([])


if __name__ == "__main__":
    unittest.main()
