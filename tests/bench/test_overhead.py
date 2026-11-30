import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.fake_engine import FakeEngine
from bench.synthetic.overhead import COMPARED_FIELDS, measure, replay_direct
from src.worker.engine import VllmExecutor


def workload(arrivals_ms, deadline_ms=2_000):
    return {
        "artifact_id": "llm-v1",
        "count": len(arrivals_ms),
        "window_ns": 1_000_000_000,
        "ttft_slo_ns": 2_000_000_000,
        "tpot_slo_ns": 50_000_000,
        "requests": [
            {
                "request_id": f"request-{index}",
                "arrival_ns": arrival_ms * 1_000_000,
                "deadline_ns": (arrival_ms + deadline_ms) * 1_000_000,
                "finish_deadline_ns": (arrival_ms + 10_000) * 1_000_000,
                "prompt_tokens": 20,
                "output_tokens": 5,
            }
            for index, arrival_ms in enumerate(arrivals_ms)
        ],
    }


class OverheadTests(unittest.TestCase):
    def start_engine(self, **settings):
        engine = FakeEngine(**settings)
        engine.start()
        self.addCleanup(engine.stop)
        return engine

    def test_direct_and_worker_runs_send_the_same_requests(self):
        engine = self.start_engine(prefill_base_ns=5_000_000, ns_per_output_token=1_000_000)
        with TemporaryDirectory() as directory:
            workload_path = Path(directory) / "workload.json"
            latency_model = Path(directory) / "latency.json"
            workload_path.write_text(json.dumps(workload([0, 10, 20, 30])), encoding="utf-8")
            latency_model.write_text(json.dumps({
                "prefill_ns_per_prompt_token": 0, "prefill_base_ns": 5_000_000,
                "ns_per_output_token": 1_000_000,
            }), encoding="utf-8")

            report = measure(workload_path, engine.url, "test-model", latency_model)

        self.assertEqual((report["direct"]["success"], report["worker"]["success"]), (4, 4))
        self.assertEqual([len(body["prompt"]) for body in engine.requests], [20] * 8)
        self.assertGreaterEqual(report["direct"]["p50_ttft_ms"], 5)
        self.assertNotIn(None, [report["worker_minus_direct"][field] for field in COMPARED_FIELDS])

    def test_direct_request_with_a_late_first_token_fails(self):
        engine = self.start_engine()
        engine.first_token_gate.clear()

        results = asyncio.run(replay_direct(
            workload([0], deadline_ms=50), VllmExecutor(engine.url, "test-model"),
        ))

        self.assertEqual(results[0]["status"], "execution_failed")


if __name__ == "__main__":
    unittest.main()
