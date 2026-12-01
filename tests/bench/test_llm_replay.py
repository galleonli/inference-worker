import json
import unittest

from bench.fake_engine import FakeEngine
from bench.synthetic.replay import llm_timing, replay, summarize
from src.worker.engine import VllmExecutor
from src.worker.generated import worker_pb2 as pb
from src.worker.llm import LatencyModel, LlmArtifact
from src.worker.server import WorkerServer


def llm_workload(*token_counts, ttft_slo_ns=2_000_000_000, tpot_slo_ns=50_000_000):
    return {
        "artifact_id": "llm-v1",
        "count": len(token_counts),
        "window_ns": 1_000_000_000,
        "ttft_slo_ns": ttft_slo_ns,
        "tpot_slo_ns": tpot_slo_ns,
        "requests": [
            {
                "request_id": f"request-{index}",
                "arrival_ns": 0,
                "deadline_ns": ttft_slo_ns,
                "finish_deadline_ns": 10_000_000_000,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
            }
            for index, (prompt_tokens, output_tokens) in enumerate(token_counts)
        ],
    }


def success(ttft_ms, tpot_ms, output_tokens=10, prompt_tokens=1):
    return dict(
        arrival_ns=0, sent_ns=0, receipt_ns=0, finished_ns=0, status="success", reason=None,
        request_bytes=0, response_bytes=0, prompt_tokens=prompt_tokens, output_tokens=output_tokens,
        output_tokens_received=output_tokens, ttft_ns=ttft_ms * 1_000_000,
        tpot_ns=None if tpot_ms is None else tpot_ms * 1_000_000,
    )


class TimingTests(unittest.TestCase):
    def test_ttft_counts_from_arrival_and_tpot_averages_later_gaps(self):
        result = json.dumps({
            "first_token_ns": 30_000_000, "last_token_ns": 120_000_000, "output_tokens": 10,
        }).encode()
        outcome = pb.ExecutionOutcome(output=result, execution_duration_ns=150_000_000)

        # Received at 1.0 s after 150 ms of execution, so execution began at 850 ms.
        timing = llm_timing({"arrival_ns": 500_000_000}, outcome, received_ns=1_000_000_000)

        self.assertEqual(timing["ttft_ns"], 850_000_000 + 30_000_000 - 500_000_000)
        self.assertEqual(timing["tpot_ns"], 10_000_000)
        self.assertEqual(timing["status"], "success")

    def test_malformed_result_is_an_invalid_response(self):
        outcome = pb.ExecutionOutcome(output=b'{"output_tokens": 1}', execution_duration_ns=0)

        timing = llm_timing({"arrival_ns": 0}, outcome, received_ns=0)

        self.assertEqual(timing["status"], "invalid_response")


class LlmSummaryTests(unittest.TestCase):
    def test_goodput_counts_requests_that_meet_both_slos(self):
        workload = llm_workload((1, 10), (1, 10), (1, 10), (1, 1))
        results = [
            success(ttft_ms=1_000, tpot_ms=40),
            success(ttft_ms=2_500, tpot_ms=40),
            success(ttft_ms=1_000, tpot_ms=60),
            success(ttft_ms=1_000, tpot_ms=None, output_tokens=1),
        ]

        summary = summarize(workload, results)

        self.assertEqual(summary["slo_met_count"], 2)
        self.assertEqual(summary["slo_goodput_per_second"], 2)
        self.assertEqual(summary["slo_met_share"], 0.5)

    def test_token_goodput_counts_prompt_and_output_tokens_of_requests_that_meet_both_slos(self):
        workload = llm_workload((100, 10), (300, 20), (500, 30))
        results = [
            success(ttft_ms=1_000, tpot_ms=40, prompt_tokens=100, output_tokens=10),
            success(ttft_ms=1_000, tpot_ms=40, prompt_tokens=300, output_tokens=20),
            success(ttft_ms=2_500, tpot_ms=40, prompt_tokens=500, output_tokens=30),
        ]

        summary = summarize(workload, results)

        self.assertEqual(summary["slo_token_goodput_per_second"], 100 + 10 + 300 + 20)

    def test_percentiles_cover_ttft_and_tpot(self):
        workload = llm_workload(*[(1, 10)] * 100)
        results = [success(ttft_ms=index + 1, tpot_ms=index + 1) for index in range(100)]

        summary = summarize(workload, results)

        self.assertEqual(
            [summary[f"p{percent}_ttft_ms"] for percent in (50, 95, 99)], [50, 95, 99],
        )
        self.assertEqual(
            [summary[f"p{percent}_tpot_ms"] for percent in (50, 95, 99)], [50, 95, 99],
        )


class LlmReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_replay_measures_ttft_and_tpot_through_the_worker(self):
        engine = FakeEngine(ns_per_output_token=2_000_000)
        engine.start()
        self.addCleanup(engine.stop)
        executor = VllmExecutor(engine.url, "test-model")
        model = LatencyModel(1_000, 1_000_000, 2_000_000)
        server = WorkerServer("127.0.0.1:0", llm=LlmArtifact(model, executor))
        server.start()
        self.addCleanup(server.stop)

        report = await replay(llm_workload((20, 5), (30, 1)), f"127.0.0.1:{server.port}")

        summary = report["summary"]
        self.assertEqual(summary["status_counts"], {"success": 2})
        self.assertEqual(summary["slo_met_count"], 2)
        self.assertEqual(summary["output_token_mismatch_count"], 0)
        first, second = report["results"]
        self.assertGreaterEqual(first["tpot_ns"], 2_000_000)
        self.assertIsNone(second["tpot_ns"])
        self.assertGreater(first["ttft_ns"], 0)


if __name__ == "__main__":
    unittest.main()
