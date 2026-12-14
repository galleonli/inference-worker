import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.sim.engine_cost import EngineCost
from bench.sim.replay import EngineConfig, TokenBudgetWorker, run_row, simulate
from src.worker.step_model import StepModel


ROOT = Path(__file__).resolve().parents[2]
SECOND = 1_000_000_000
# One millisecond per step plus 10 microseconds per prompt token.
COST = EngineCost(1_000_000, 0, 0, 10_000, 0)


def request(index, arrival_ns, prompt_tokens=100, output_tokens=3, ttft_slo_ns=2 * SECOND):
    return {
        "request_id": f"request-{index}", "arrival_ns": arrival_ns,
        "deadline_ns": arrival_ns + ttft_slo_ns, "finish_deadline_ns": arrival_ns + 300 * SECOND,
        "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
    }


def workload(*requests, window_ns=10 * SECOND):
    return {
        "artifact_id": "llm-v1", "rate_per_second": 1.0, "count": len(requests),
        "window_ns": window_ns, "ttft_slo_ns": 2 * SECOND, "tpot_slo_ns": 50_000_000,
        "requests": list(requests),
    }


def by_id(results):
    return {result["request_id"]: result for result in results}


class PassthroughTests(unittest.TestCase):
    def test_a_lone_request_gets_the_steps_of_the_engine_model(self):
        results, _ = simulate(workload(request(0, 0, prompt_tokens=100, output_tokens=3)),
                              COST, EngineConfig())

        result = results[0]
        # Prefill of 100 tokens takes 2 ms; each later token 1 ms.
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["ttft_ns"], 2_000_000)
        self.assertEqual(result["tpot_ns"], 1_000_000)
        self.assertEqual(result["finished_ns"], 4_000_000)

    def test_a_request_without_a_first_token_by_its_deadline_fails(self):
        slow = EngineCost(3 * SECOND, 0, 0, 0, 0)

        results, _ = simulate(workload(request(0, 0)), slow, EngineConfig())

        self.assertEqual(results[0]["status"], "execution_failed")
        self.assertEqual(results[0]["finished_ns"], 2 * SECOND)

    def test_an_engine_refusal_is_a_failed_execution_and_counted(self):
        queued_limited = EngineConfig(max_num_queued_tokens=100)

        results, counters = simulate(
            workload(request(0, 0), request(1, 0)), COST, queued_limited,
        )

        self.assertEqual([r["status"] for r in results], ["success", "execution_failed"])
        self.assertEqual(counters["admission_rejections"], 1)


# The worker's step model: 0.5 s per step whatever it holds, so a lone prompt
# of up to 100 tokens is predicted to wait 0.5 s, 101-200 tokens 1 s, and
# 201-300 tokens 1.5 s, at 100 tokens per step.
STEP_MODEL = StepModel(500_000_000, 0, 0)


def token_budget(calibrate, slots=256, queue_capacity=64):
    return TokenBudgetWorker(STEP_MODEL, 100, calibrate, slots, queue_capacity)


class TokenBudgetWorkerTests(unittest.TestCase):
    def test_the_real_policy_rejects_a_request_predicted_after_its_deadline(self):
        # 450 tokens take five predicted steps, 2.5 s, past the 2 s budget.
        results, _ = simulate(
            workload(request(0, 0, prompt_tokens=450)), COST, EngineConfig(),
            token_budget(calibrate=False),
        )

        self.assertEqual((results[0]["status"], results[0]["reason"]),
                         ("rejected", "DEADLINE_INFEASIBLE"))

    def test_a_queued_request_is_forwarded_when_a_slot_frees(self):
        results, _ = simulate(
            workload(request(0, 0, output_tokens=5), request(1, 0)), COST, EngineConfig(),
            token_budget(calibrate=False, slots=1),
        )

        first, second = results
        self.assertEqual((first["status"], second["status"]), ("success", "success"))
        # The second request reaches the engine only when the first finishes.
        self.assertGreater(second["ttft_ns"], first["finished_ns"])

    def test_a_request_expiring_in_the_queue_times_out(self):
        long = EngineCost(1_000_000, 0, 0, 0, 0)
        results, _ = simulate(
            workload(request(0, 0, output_tokens=3_000), request(1, 0)), long, EngineConfig(),
            token_budget(calibrate=False, slots=1),
        )

        self.assertEqual([r["status"] for r in results], ["success", "timeout"])

    def test_calibration_corrects_predictions_from_the_waits_the_engine_produced(self):
        # Sixteen 150-token requests are predicted to wait 1 s, at least half
        # their 2 s budget, and the engine takes 1.5 s for each: the correction
        # becomes 1.5. A 250-token request predicted at 1.5 s then fits the
        # budget only without calibration.
        slow_prefill = EngineCost(0, 0, 0, 10_000_000, 0)
        requests = [request(i, 3 * SECOND * i, prompt_tokens=150, output_tokens=1)
                    for i in range(16)]
        requests.append(request(16, 3 * SECOND * 16, prompt_tokens=250, output_tokens=1))
        window = workload(*requests, window_ns=60 * SECOND)

        uncalibrated, _ = simulate(window, slow_prefill, EngineConfig(), token_budget(False))
        calibrated, _ = simulate(window, slow_prefill, EngineConfig(), token_budget(True))

        self.assertEqual(uncalibrated[-1]["status"], "execution_failed")
        self.assertEqual((calibrated[-1]["status"], calibrated[-1]["reason"]),
                         ("rejected", "DEADLINE_INFEASIBLE"))
        self.assertTrue(all(r["status"] == "success" for r in calibrated[:16]))


class OutputTests(unittest.TestCase):
    def test_row_has_the_comparison_columns(self):
        row, results = run_row(
            workload(request(0, 0), request(1, SECOND)), "abc", 21, "a0", "default",
            COST, EngineConfig(), None,
        )

        self.assertEqual((row["config"], row["seed"], row["success"]), ("a0", 21, 2))
        self.assertEqual(row["slo_met_count"], 2)
        self.assertEqual(row["engine_admission_rejections"], 0)
        self.assertIsNone(row["engine_time_to_first_token_p99_ms"])
        self.assertEqual(len(results), 2)

    def test_command_line_writes_the_row_and_the_request_timings(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "workload.json").write_text(json.dumps(workload(request(0, 0))))
            (directory / "engine_cost.json").write_text(json.dumps({
                "base_ns": 1_000_000, "ns_per_decoding_sequence": 0,
                "ns_per_decoding_sequence_squared": 0, "ns_per_prefill_token": 10_000,
                "ns_per_context_token": 0,
            }))
            subprocess.run([
                sys.executable, "-m", "bench.sim.replay",
                "--workload", str(directory / "workload.json"),
                "--engine-cost", str(directory / "engine_cost.json"),
                "--output", str(directory / "row.csv"),
                "--request-timings", str(directory / "requests.csv"),
                "--config", "g-B", "--seed", "24", "--max-num-batched-tokens", "327",
            ], cwd=ROOT, check=True, capture_output=True, timeout=60)

            with (directory / "row.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            with (directory / "requests.csv").open(newline="") as file:
                timings = list(csv.DictReader(file))

        self.assertEqual((rows[0]["config"], rows[0]["seed"], rows[0]["success"]),
                         ("g-B", "24", "1"))
        self.assertEqual((timings[0]["status"], timings[0]["ttft_ns"]), ("success", "2000000"))


if __name__ == "__main__":
    unittest.main()
