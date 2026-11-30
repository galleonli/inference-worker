import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.calibrate import fit
from bench.fake_engine import FakeEngine


ROOT = Path(__file__).resolve().parents[2]


def write_trace(path):
    lines = ["Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type"]
    for timestamp_s in range(41):
        prompt_tokens = 100 + 50 * (timestamp_s % 5)
        output_tokens = 2 + timestamp_s % 4
        lines.append(f"{timestamp_s},ChatGPT,{prompt_tokens},{output_tokens},0,Conversation log")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class FitTests(unittest.TestCase):
    def test_fit_recovers_exact_linear_latency(self):
        rows = [
            {"prompt_tokens": p, "output_tokens": o, "ttft_ns": 2_000 * p + 1_000_000,
             "decode_ns": 30_000 * (o - 1)}
            for p, o in [(10, 1), (100, 5), (400, 20), (800, 3)]
        ]

        model = fit(rows)

        self.assertAlmostEqual(model["prefill_ns_per_prompt_token"], 2_000)
        self.assertAlmostEqual(model["prefill_base_ns"], 1_000_000, delta=1e-3)
        self.assertAlmostEqual(model["ns_per_output_token"], 30_000)
        self.assertAlmostEqual(model["slot_time_mape"], 0)


class CalibrateTests(unittest.TestCase):
    def test_calibration_against_the_fake_engine_writes_a_loadable_model(self):
        engine = FakeEngine(
            prefill_ns_per_prompt_token=100_000, prefill_base_ns=2_000_000,
            ns_per_output_token=2_000_000,
        )
        engine.start()
        self.addCleanup(engine.stop)
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.csv"
            write_trace(trace)
            command = [
                sys.executable, "-m", "bench.calibrate", "--trace", str(trace),
                "--output-dir", directory, "--engine-url", engine.url, "--model", "m",
                "--levels", "1", "4", "--duration-s", "40", "--min-requests-per-level", "20",
                "--tpot-slo-ms", "50",
            ]

            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=60)

            model = json.loads((Path(directory) / "latency_model.json").read_text())
            rows = (Path(directory) / "calibration_requests.csv").read_text().splitlines()

        # The fake engine does not batch, so its latency is the same at every level.
        self.assertEqual(model["slots"], 4)
        self.assertEqual([level["measured"] for level in model["calibration"]["levels"]], [18, 16])
        self.assertEqual(len(rows), 1 + 18 + 16)
        # Sleeps in the fake engine overshoot, so measured times only run long.
        self.assertTrue(2_000_000 <= model["ns_per_output_token"] < 4_000_000)
        self.assertAlmostEqual(model["prefill_ns_per_prompt_token"], 100_000, delta=20_000)
        self.assertEqual(model["median_output_tokens"], 3.5)


if __name__ == "__main__":
    unittest.main()
