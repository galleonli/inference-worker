"""The multi-replica simulator: one replica, the accounting rules, bypass, and its output."""

import csv
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.multi.replay import EXTRA_REQUEST_FIELDS
from bench.sim.engine_cost import EngineCost
from bench.sim.replay import EngineConfig, TokenBudgetWorker, simulate
from bench.sim.routed import report, simulate_routed
from src.worker.step_model import StepModel


ROOT = Path(__file__).resolve().parents[2]
SECOND = 1_000_000_000
MS = 1_000_000
# One millisecond per step plus 10 microseconds per prompt token; the worker
# predicts with the same numbers, at 2048 tokens per step, so a step that
# prefills 2048 tokens takes 21.48 ms.
COST = EngineCost(1_000_000, 0, 0, 10_000, 0)
ENGINE = EngineConfig(2048, 256)
WORKER = TokenBudgetWorker(StepModel(1_000_000, 0, 10_000), 2048, calibrate=False)


def request(index, arrival_ns, prompt_tokens=100, output_tokens=3):
    return {
        "request_id": f"request-{index}", "arrival_ns": arrival_ns,
        "deadline_ns": arrival_ns + 2 * SECOND, "finish_deadline_ns": arrival_ns + 300 * SECOND,
        "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
    }


def workload(*requests, window_ns=10 * SECOND):
    return {
        "artifact_id": "llm-v1", "rate_per_second": 1.0, "count": len(requests),
        "window_ns": window_ns, "ttft_slo_ns": 2 * SECOND, "tpot_slo_ns": 50_000_000,
        "requests": list(requests),
    }


def busy_workload(count=300, seed=7):
    """Requests at about 100 per second with mixed lengths: enough to queue and reject."""
    draw = random.Random(seed)
    requests, now_ns = [], 0
    for index in range(count):
        now_ns += int(draw.expovariate(100) * SECOND)
        requests.append(request(
            index, now_ns, prompt_tokens=draw.randint(10, 3_000),
            output_tokens=draw.randint(1, 1_500),
        ))
    return workload(*requests, window_ns=now_ns)


def replicas_chosen(window, accounting, poll_interval_ns, strategy="least_pending"):
    results = simulate_routed(
        window, COST, ENGINE, WORKER, 2, strategy, accounting, poll_interval_ns, seed=0,
    )
    return [result["replica"] for result in results]


class OneReplicaTests(unittest.TestCase):
    def test_one_replica_gives_the_single_replica_results(self):
        # Two slots and a short queue, so requests also queue, time out and
        # are rejected.
        small = TokenBudgetWorker(WORKER.step_model, 2048, True, slots=2, queue_capacity=4)
        window = busy_workload()

        alone, _ = simulate(window, COST, ENGINE, small)
        for strategy in ("round_robin", "least_pending", "predicted_wait"):
            with self.subTest(strategy=strategy):
                routed = simulate_routed(
                    window, COST, ENGINE, small, 1, strategy, "seq", 10 * MS, seed=0,
                )

                # The routed simulator also sets accepted or rejected.
                compared = [key for key in alone[0] if key != "admission_status"]
                self.assertEqual(
                    [{key: result[key] for key in compared} for result in routed],
                    [{key: result[key] for key in compared} for result in alone],
                )
                self.assertEqual({result["replica"] for result in routed}, {0})
        self.assertLessEqual(
            {"success", "rejected", "timeout"}, {result["status"] for result in alone},
        )


class AccountingTests(unittest.TestCase):
    # request-0 lands on a replica and is still prefilling its 5000 tokens
    # when the poll at 10 ms snapshots it. Then three 3000-token requests
    # arrive before the next poll.
    STALE = workload(
        request(0, 1 * MS, prompt_tokens=5_000, output_tokens=100),
        *(request(i, (10 + i) * MS, prompt_tokens=3_000, output_tokens=100) for i in (1, 2, 3)),
    )

    def test_seq_and_time_count_own_sends_on_top_of_the_snapshot(self):
        for accounting in ("seq", "time"):
            with self.subTest(accounting=accounting):
                first, *rest = replicas_chosen(self.STALE, accounting, 10 * MS)

                # The other replica takes 3000 and then 6000 tokens; with
                # request-0 counted once, at 5000, the third goes back. Had
                # the poll not dropped request-0's send, it would count
                # 10000 and the third would stay away.
                other = 1 - first
                self.assertEqual(rest, [other, other, first])

    def test_none_herds_to_the_replica_that_looked_lightest(self):
        first, *rest = replicas_chosen(self.STALE, "none", 10 * MS)

        self.assertEqual(rest, [1 - first] * 3)

    def test_a_send_is_dropped_once_its_request_ends_or_is_rejected(self):
        # request-1 sits on account on one replica with 500 tokens; request-0
        # goes to the other, and either finishes in its first step or is
        # rejected (200,000 tokens are predicted to take over 2 s). No poll
        # comes before request-2, so only request-0's result can take it off
        # the account; then request-2 joins it, at 0 against 500. local_count
        # sees the same: one request in flight against none.
        for (strategy, accounting), prompt_tokens in [
            (pair, tokens) for pair in (("least_pending", "seq"), ("local_count", "none"))
            for tokens in (1_000, 200_000)
        ]:
            with self.subTest(strategy=strategy, prompt_tokens=prompt_tokens):
                window = workload(
                    request(1, MS // 2, prompt_tokens=500, output_tokens=1_000),
                    request(0, 1 * MS, prompt_tokens=prompt_tokens, output_tokens=1),
                    request(2, 50 * MS, prompt_tokens=10),
                )

                results = simulate_routed(
                    window, COST, ENGINE, WORKER, 2, strategy, accounting, SECOND, seed=0,
                )

                held, ended, later = (result["replica"] for result in results)
                self.assertNotEqual(held, ended)
                self.assertEqual(later, ended)
                self.assertIn(results[1]["status"], ("success", "rejected"))

    def test_time_and_seq_give_the_same_run_without_delays(self):
        window = busy_workload()

        runs = [
            simulate_routed(window, COST, ENGINE, WORKER, 3, "predicted_wait", accounting,
                            20 * MS, seed=3)
            for accounting in ("time", "seq")
        ]

        self.assertEqual(runs[0], runs[1])


class BypassTests(unittest.TestCase):
    def test_bypassed_requests_go_to_replica_0_unseen_by_the_router(self):
        # Arrivals every 100 ms over a 4 s window: 10 to 29 arrive from 1 s to 3 s.
        window = workload(
            *(request(index, index * 100 * MS) for index in range(40)), window_ns=4 * SECOND,
        )

        result = report(window, COST, ENGINE, WORKER, 2, "round_robin", "none", 50, 0, bypass=1.0)

        chosen = [row["replica"] for row in result["results"]]
        # Round robin goes on where it left off after the bypassed stretch.
        self.assertEqual(chosen, [0, 1] * 5 + [0] * 20 + [0, 1] * 5)
        self.assertEqual(
            [row["bypassed"] for row in result["results"]], [False] * 10 + [True] * 20 + [False] * 10,
        )
        self.assertEqual(result["summary"]["bypassed_request_count"], 20)
        self.assertEqual(result["summary"]["bypassed_slo_rate"], 1.0)
        self.assertEqual(result["summary"]["routed_slo_rate"], 1.0)

    def test_no_bypass_flags_no_request(self):
        result = report(busy_workload(), COST, ENGINE, WORKER, 2, "local_count", "none", 50, 0)

        self.assertFalse(any(row["bypassed"] for row in result["results"]))
        self.assertIsNone(result["summary"]["bypassed_slo_rate"])


class OutputTests(unittest.TestCase):
    def test_report_has_the_routed_replay_summary(self):
        result = report(busy_workload(), COST, ENGINE, WORKER, 2, "p2c", "seq", 50, seed=0)

        summary = result["summary"]
        self.assertEqual(sum(summary["replica_request_counts"]), 300)
        self.assertGreaterEqual(summary["prompt_token_imbalance"], 1)
        self.assertEqual(summary["p99_send_lateness_ms"], 0)
        self.assertIsNone(summary["p99_decision_us"])
        self.assertIn("slo_goodput_per_second", summary)

    def test_command_line_writes_the_report_and_the_request_timings(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "workload.json").write_text(json.dumps(workload(
                request(0, 0), request(1, MS), request(2, 2 * MS),
            )))
            (directory / "engine_cost.json").write_text(json.dumps({
                "base_ns": 1_000_000, "ns_per_decoding_sequence": 0,
                "ns_per_decoding_sequence_squared": 0, "ns_per_prefill_token": 10_000,
                "ns_per_context_token": 0,
            }))
            (directory / "step_model.json").write_text(json.dumps({
                "step_base_ns": 1_000_000, "ns_per_decoding_sequence": 0,
                "ns_per_prefill_token": 10_000,
            }))
            subprocess.run([
                sys.executable, "-m", "bench.sim.routed",
                "--workload", str(directory / "workload.json"),
                "--engine-cost", str(directory / "engine_cost.json"),
                "--output", str(directory / "report.json"),
                "--request-timings", str(directory / "requests.csv"),
                "--replicas", "2", "--strategy", "round_robin", "--accounting", "seq",
                "--poll-interval-ms", "50", "--max-num-batched-tokens", "2048",
                "--step-model", str(directory / "step_model.json"), "--tokens-per-step", "2048",
            ], cwd=ROOT, check=True, capture_output=True, timeout=60)

            written = json.loads((directory / "report.json").read_text())
            with (directory / "requests.csv").open(newline="") as file:
                timings = list(csv.DictReader(file))

        self.assertEqual(written["summary"]["replica_request_counts"], [2, 1])
        self.assertEqual(list(timings[0])[-3:], list(EXTRA_REQUEST_FIELDS))
        self.assertEqual([row["replica"] for row in timings], ["0", "1", "0"])


if __name__ == "__main__":
    unittest.main()
