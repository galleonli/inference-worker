import unittest

from bench.synthetic.replay import replay, summarize, validate_workload
from src.worker.server import WorkerServer


def irregular_workload(arrivals_ns, window_ns=1_000_000_000):
    return {
        "artifact_id": "synthetic-v1",
        "count": len(arrivals_ns),
        "window_ns": window_ns,
        "requests": [
            {
                "request_id": f"request-{index}",
                "arrival_ns": arrival_ns,
                "estimated_work_ns": 0,
                "deadline_ns": arrival_ns + 1_000_000_000,
            }
            for index, arrival_ns in enumerate(arrivals_ns)
        ],
    }


def success(arrival_ns, finished_ns):
    return dict(
        arrival_ns=arrival_ns, sent_ns=arrival_ns, receipt_ns=arrival_ns,
        finished_ns=finished_ns, status="success", reason=None,
        request_bytes=0, response_bytes=0,
    )


class IrregularValidationTests(unittest.TestCase):
    def test_window_allows_bursts_and_gaps(self):
        workload = irregular_workload([0, 0, 5_000_000, 900_000_000])

        validate_workload(workload)

    def test_decreasing_arrivals_are_rejected(self):
        workload = irregular_workload([0, 10_000_000, 5_000_000])

        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            validate_workload(workload)

    def test_arrival_at_window_end_is_rejected(self):
        workload = irregular_workload([0, 1_000_000_000])

        with self.assertRaisesRegex(ValueError, "inside window_ns"):
            validate_workload(workload)


class IrregularSummaryTests(unittest.TestCase):
    def test_goodput_uses_window_ns(self):
        workload = irregular_workload([0, 0], window_ns=500_000_000)
        results = [success(0, 1_000_000), success(0, 2_000_000)]

        summary = summarize(workload, results)

        self.assertEqual(summary["measurement_window_ns"], 500_000_000)
        self.assertEqual(summary["goodput_per_second"], 4)

    def test_p99_is_the_nearest_rank_success_latency(self):
        workload = irregular_workload([0] * 100)
        results = [success(0, (index + 1) * 1_000_000) for index in range(100)]

        summary = summarize(workload, results)

        self.assertEqual(summary["p95_success_latency_ms"], 95)
        self.assertEqual(summary["p99_success_latency_ms"], 99)


class IrregularReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_replay_sends_irregular_arrivals_on_schedule(self):
        server = WorkerServer("127.0.0.1:0", queue_capacity=4)
        server.start()
        self.addCleanup(server.stop)
        workload = irregular_workload([0, 0, 120_000_000], window_ns=200_000_000)

        report = await replay(workload, f"127.0.0.1:{server.port}")

        self.assertEqual(report["summary"]["status_counts"], {"success": 3})
        self.assertEqual(report["summary"]["goodput_per_second"], 15)
        last = report["results"][2]
        self.assertGreaterEqual(last["sent_ns"], 120_000_000)


if __name__ == "__main__":
    unittest.main()
