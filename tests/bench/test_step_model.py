import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.fake_engine import FakeEngine
from bench.step_model import fit_line, tokens_per_step


ROOT = Path(__file__).resolve().parents[2]


class FitLineTests(unittest.TestCase):
    def test_exact_line_is_recovered_with_zero_error(self):
        fit = fit_line([1, 16, 64], [16e6 + 90_000 * n for n in (1, 16, 64)])

        self.assertAlmostEqual(fit["slope_ns"], 90_000, places=3)
        self.assertAlmostEqual(fit["intercept_ns"], 16e6, places=1)
        self.assertAlmostEqual(fit["mape"], 0, places=9)
        self.assertEqual([point["x"] for point in fit["points"]], [1, 16, 64])

    def test_negative_error_means_the_line_underestimates(self):
        # The last point lies above the line through the first two.
        fit = fit_line([0, 1, 2], [10.0, 20.0, 40.0])

        self.assertLess(fit["points"][-1]["error"], 0)


class TokensPerStepTests(unittest.TestCase):
    def test_budget_fills_ninety_percent_of_the_slo_after_the_base_time(self):
        # 0.9 * 50 ms = 45 ms; 45 - 16 = 29 ms of tokens at 0.1 ms each.
        self.assertEqual(tokens_per_step(16_000_000, 100_000, tpot_slo_ms=50), 290)

    def test_budget_rounds_down(self):
        self.assertEqual(tokens_per_step(16_000_000, 99_999_000, tpot_slo_ms=50), 0)


class StepModelScriptTests(unittest.TestCase):
    def test_measurement_against_the_fake_engine_writes_every_fit_point(self):
        engine = FakeEngine(
            prefill_ns_per_prompt_token=10_000, prefill_base_ns=1_000_000,
            ns_per_output_token=1_000_000,
        )
        engine.start()
        self.addCleanup(engine.stop)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "step_model.json"
            command = [
                sys.executable, "-m", "bench.step_model", "--output", str(output),
                "--engine-url", engine.url, "--model", "m",
                "--decode-counts", "1", "3", "--decode-output-tokens", "3",
                "--prefill-lengths", "10", "50", "--prefill-repeats", "2",
            ]

            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=60)

            model = json.loads(output.read_text())

        self.assertEqual([p["x"] for p in model["decode_fit"]["points"]], [1, 3])
        self.assertEqual([p["x"] for p in model["prefill_fit"]["points"]], [10, 50])
        self.assertEqual(model["decode_fit"]["prompt_tokens"], 8)
        # The fake engine does not batch, so the fitted slopes are timing noise
        # around zero; only the model's shape is checked.
        for name in ("step_base_ns", "ns_per_decoding_sequence", "ns_per_prefill_token"):
            self.assertIsInstance(model[name], float)
        self.assertIsInstance(model["tokens_per_step"], int)
        self.assertEqual(model["tpot_slo_ms"], 50)


if __name__ == "__main__":
    unittest.main()
