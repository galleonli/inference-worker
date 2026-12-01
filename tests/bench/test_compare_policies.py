import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.fake_engine import FakeEngine
from bench.synthetic.compare_policies import STATUS_FIELDS


ROOT = Path(__file__).resolve().parents[2]


def write_trace(path):
    lines = ["Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type"]
    for timestamp_s in range(21):
        lines.append(f"{timestamp_s},ChatGPT,20,2,22,Conversation log")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class ComparePoliciesTests(unittest.TestCase):
    def test_small_comparison_writes_one_row_per_policy_on_identical_input(self):
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.csv"
            output = Path(directory) / "comparison.csv"
            write_trace(trace)
            command = [
                sys.executable, "-m", "bench.synthetic.compare_policies",
                "--trace", str(trace), "--output", str(output),
                "--duration-s", "10", "--rates", "50", "--seeds", "3",
                "--ns-per-prompt-token", "1000", "--ns-per-output-token", "1000",
            ]

            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=60)

            with output.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            workload_files = sorted(path.name for path in Path(directory).glob("*.json"))

        self.assertEqual([row["config"] for row in rows], ["fifo", "work-cap", "deadline"])
        self.assertEqual(len({row["workload_sha256"] for row in rows}), 1)
        self.assertEqual({row["request_count"] for row in rows}, {"10"})
        self.assertEqual({(row["transport_error"], row["timeout"]) for row in rows}, {("0", "0")})
        self.assertEqual(workload_files, ["comparison-rate50-seed3.json"])

    def test_llm_comparison_uses_a_running_engine_and_reports_slo_goodput(self):
        engine = FakeEngine(ns_per_output_token=1_000_000)
        engine.start()
        self.addCleanup(engine.stop)
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.csv"
            output = Path(directory) / "comparison.csv"
            latency_model = Path(directory) / "latency.json"
            write_trace(trace)
            latency_model.write_text(json.dumps({
                "prefill_ns_per_prompt_token": 1_000, "prefill_base_ns": 1_000_000,
                "ns_per_output_token": 1_000_000,
            }), encoding="utf-8")
            command = [
                sys.executable, "-m", "bench.synthetic.compare_policies",
                "--trace", str(trace), "--output", str(output),
                "--duration-s", "10", "--rates", "50", "--seeds", "3",
                "--artifact", "llm-v1", "--engine-url", engine.url,
                "--latency-model", str(latency_model), "--assumed-output-tokens", "2",
                "--configs", "passthrough", "fifo", "deadline-assumed",
                "--record-capacity", "64", "--retention-seconds", "5", "--engine-label", "fake",
                "--save-request-timings", "passthrough",
            ]

            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=60)

            with output.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            snapshots = sorted(path.name for path in Path(directory).glob("*.prom"))
            timings_path = Path(directory) / "comparison-rate50-seed3-passthrough-requests.csv"
            with timings_path.open(newline="") as file:
                timings = list(csv.DictReader(file))
            other_timings = list(Path(directory).glob("*-fifo-requests.csv"))

        configs = [row["config"] for row in rows]
        self.assertEqual(configs, ["passthrough", "fifo", "deadline-assumed"])
        self.assertEqual(len(snapshots), 6)
        self.assertIn("comparison-rate50-seed3-passthrough-engine-before.prom", snapshots)
        # The fake engine keeps no histograms, so only the preemption count is known.
        self.assertEqual({row["engine_preemptions"] for row in rows}, {"0"})
        self.assertEqual({row["engine_max_waiting"] for row in rows}, {"0.0"})
        self.assertEqual({row["engine"] for row in rows}, {"fake"})
        self.assertEqual(len(timings), 10)
        self.assertEqual({timing["status"] for timing in timings}, {"success"})
        self.assertTrue(all(int(timing["prompt_tokens"]) >= 1 for timing in timings))
        self.assertEqual(other_timings, [])
        passthrough = rows[0]
        self.assertEqual((passthrough["slots"], passthrough["queue_capacity"]), ("10", "0"))
        self.assertEqual(passthrough["success"], "10")
        for row in rows:
            statuses = sum(int(row[status]) for status in STATUS_FIELDS)
            self.assertEqual(statuses, int(row["request_count"]))
            self.assertEqual(int(row["success"]) + int(row["rejected"]), 10)
            self.assertEqual(row["output_token_mismatch_count"], "0")
            self.assertNotEqual(row["p50_ttft_ms"], "")
        self.assertEqual(len(engine.requests), sum(int(row["success"]) for row in rows))

    def test_token_budget_workers_serve_requests_that_fit_the_budget_and_log_predictions(self):
        engine = FakeEngine(ns_per_output_token=1_000_000)
        engine.start()
        self.addCleanup(engine.stop)
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.csv"
            output = Path(directory) / "comparison.csv"
            latency_model = Path(directory) / "latency.json"
            step_model = Path(directory) / "step_model.json"
            write_trace(trace)
            latency_model.write_text(json.dumps({
                "prefill_ns_per_prompt_token": 1_000, "prefill_base_ns": 1_000_000,
                "ns_per_output_token": 1_000_000,
            }), encoding="utf-8")
            # One step takes 1 ms however full, so every first token is predicted
            # well inside the 2 s deadline.
            step_model.write_text(json.dumps({
                "step_base_ns": 1_000_000, "ns_per_decoding_sequence": 0,
                "ns_per_prefill_token": 0,
            }), encoding="utf-8")
            command = [
                sys.executable, "-m", "bench.synthetic.compare_policies",
                "--trace", str(trace), "--output", str(output),
                "--duration-s", "10", "--rates", "50", "--seeds", "3",
                "--artifact", "llm-v1", "--engine-url", engine.url,
                "--latency-model", str(latency_model),
                "--configs", "token-budget", "token-budget-calibrated",
                "--step-model", str(step_model), "--tokens-per-step", "256",
                "--slots", "4", "--queue-capacity", "16", "--record-capacity", "64",
            ]

            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=60)

            with output.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            predictions = {}
            for config in ("token-budget", "token-budget-calibrated"):
                path = Path(directory) / f"comparison-rate50-seed3-{config}-predictions.csv"
                with path.open(newline="", encoding="utf-8") as file:
                    predictions[config] = list(csv.DictReader(file))

        self.assertEqual(
            [row["config"] for row in rows], ["token-budget", "token-budget-calibrated"],
        )
        self.assertEqual([row["success"] for row in rows], ["10", "10"])
        for logged in predictions.values():
            self.assertEqual(len(logged), 10)
            self.assertEqual({row["ending"] for row in logged}, {"completed"})
            self.assertTrue(all(row["actual_wait_ns"] != "" for row in logged))


if __name__ == "__main__":
    unittest.main()
