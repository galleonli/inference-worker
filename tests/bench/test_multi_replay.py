"""Routing a workload across workers, and the routed summary."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.fake_engine import FakeEngine
from bench.multi.replay import (
    EXTRA_REQUEST_FIELDS, ReplicaAddress, replay, summarize_replicas,
)
from bench.synthetic.compare_policies import write_request_timings
from src.worker.engine import VllmExecutor
from src.worker.llm import LatencyModel, LlmArtifact
from src.worker.policy import TokenBudgetDeadline
from src.worker.server import WorkerServer
from src.worker.step_model import StepModel


WORKLOAD = {"window_ns": 2_000_000_000, "ttft_slo_ns": 1_000_000_000, "tpot_slo_ns": 50_000_000}


def result(replica, status="success", admission="accepted", prompt_tokens=100,
           ttft_ms=100, sent_ns=0, arrival_ns=0):
    return {
        "replica": replica, "status": status, "admission_status": admission,
        "prompt_tokens": prompt_tokens, "ttft_ns": ttft_ms * 1_000_000, "tpot_ns": None,
        "arrival_ns": arrival_ns, "sent_ns": sent_ns,
        "send_lateness_ms": None if sent_ns is None else (sent_ns - arrival_ns) / 1_000_000,
    }


class ReplicaSummaryTests(unittest.TestCase):
    def test_counts_goodput_and_imbalance_per_replica(self):
        results = [
            result(0, prompt_tokens=300),
            result(0, ttft_ms=1_500, prompt_tokens=100),
            result(1, status="rejected", admission="rejected", prompt_tokens=900),
            result(1, prompt_tokens=200),
            result(2, status="expired_before_send", admission="not_sent", sent_ns=None),
        ]

        summary = summarize_replicas(WORKLOAD, results, 3, decision_ns=[2_000, 4_000])

        self.assertEqual(summary["replica_request_counts"], [2, 2, 1])
        # One SLO success each on replicas 0 and 1, over a 2 s window.
        self.assertEqual(summary["replica_slo_goodput_per_second"], [0.5, 0.5, 0.0])
        # Rejected prompts are not accepted load: 400, 200 and 0, mean 200.
        self.assertEqual(summary["replica_accepted_prompt_tokens"], [400, 200, 0])
        self.assertEqual(summary["prompt_token_imbalance"], 2.0)
        self.assertEqual((summary["p50_decision_us"], summary["max_decision_us"]), (2.0, 4.0))

    def test_send_lateness_percentiles_skip_unsent_requests(self):
        results = [result(0, sent_ns=ms * 1_000_000) for ms in range(1, 101)]
        results.append(result(1, sent_ns=None))

        summary = summarize_replicas(WORKLOAD, results, 2, decision_ns=[])

        self.assertEqual((summary["p50_send_lateness_ms"], summary["p99_send_lateness_ms"]), (50, 99))
        self.assertIsNone(summary["p99_decision_us"])


def llm_workload(count, prompt_tokens=20, output_tokens=4):
    return {
        "artifact_id": "llm-v1",
        "count": count,
        "window_ns": 1_000_000_000,
        "ttft_slo_ns": 2_000_000_000,
        "tpot_slo_ns": 50_000_000,
        "requests": [
            {
                "request_id": f"request-{index}",
                "arrival_ns": index * 10_000_000,
                "deadline_ns": index * 10_000_000 + 2_000_000_000,
                "finish_deadline_ns": 10_000_000_000,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
            }
            for index in range(count)
        ],
    }


class RoutedReplayTests(unittest.IsolatedAsyncioTestCase):
    def start_replicas(self, count, policy=None):
        engine = FakeEngine(ns_per_output_token=1_000_000)
        engine.start()
        self.addCleanup(engine.stop)
        replicas = []
        for index in range(count):
            server = WorkerServer(
                "127.0.0.1:0", worker_id=f"worker-{index}", slots=4,
                policy=policy() if policy else None,
                llm=LlmArtifact(LatencyModel(1_000, 1_000_000, 1_000_000),
                                VllmExecutor(engine.url, "test-model")),
            )
            server.start()
            self.addCleanup(server.stop)
            replicas.append(ReplicaAddress(f"worker-{index}", f"127.0.0.1:{server.port}"))
        return replicas

    async def test_round_robin_spreads_requests_and_writes_the_extra_columns(self):
        replicas = self.start_replicas(2)

        report = await replay(llm_workload(6), replicas, 1, "round_robin", "seq", 10, seed=0)

        summary = report["summary"]
        self.assertEqual(summary["status_counts"], {"success": 6})
        self.assertEqual([r["replica"] for r in report["results"]], [0, 1, 0, 1, 0, 1])
        self.assertEqual(summary["replica_request_counts"], [3, 3])
        self.assertEqual(summary["replica_poll_timeouts"], [0, 0])
        self.assertEqual(summary["prompt_token_imbalance"], 1.0)
        self.assertGreaterEqual(summary["p50_send_lateness_ms"], 0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "requests.csv"
            write_request_timings(path, report["results"], EXTRA_REQUEST_FIELDS)
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(list(rows[0])[-2:], ["replica", "send_lateness_ms"])

    async def test_predicted_wait_runs_against_token_budget_workers(self):
        step_model = StepModel(1_000_000, 0, 0)
        replicas = self.start_replicas(
            2, lambda: TokenBudgetDeadline(4, step_model, tokens_per_step=256, calibrate=True),
        )

        report = await replay(
            llm_workload(4), replicas, 1, "predicted_wait", "time", 10, seed=0,
            step_model=step_model, tokens_per_step=256,
        )

        self.assertEqual(report["summary"]["status_counts"], {"success": 4})
        self.assertEqual(len(report["results"]), 4)


if __name__ == "__main__":
    unittest.main()
