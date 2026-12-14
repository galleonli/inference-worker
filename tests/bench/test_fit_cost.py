import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.sim.engine_cost import EngineCost
from bench.sim.fit_cost import fit, least_squares


ROOT = Path(__file__).resolve().parents[2]
TRUE_COST = EngineCost(15_000_000, 60_000, 100, 90_000, 30)


def grid_points(cost=TRUE_COST):
    """Points laid out like bench/step_cost.py's grid, measured exactly by cost."""
    points = []
    for count in (1, 16, 64, 128):
        for prompt in (8, 512, 2048):
            for length in (0, 128, 512, 1536):
                context = count * (prompt + 40)
                points.append({
                    "decoding_count": count, "context_prompt_tokens": prompt,
                    "prefill_tokens": length, "context_tokens": context,
                    "step_ns": cost.step_ns(count, length, context),
                })
    return points


class LeastSquaresTests(unittest.TestCase):
    def test_recovers_an_exact_linear_relation(self):
        rows = [[1, x, x * x] for x in range(6)]
        targets = [3 - 2 * x + 0.5 * x * x for x in range(6)]

        coefficients = least_squares(rows, targets)

        for got, want in zip(coefficients, [3, -2, 0.5]):
            self.assertAlmostEqual(got, want, places=9)

    def test_dependent_columns_are_an_error(self):
        with self.assertRaises(ValueError):
            least_squares([[1, 2], [2, 4], [3, 6]], [1, 2, 3])


class FitTests(unittest.TestCase):
    def test_recovers_the_parameters_that_produced_the_points(self):
        result = fit(grid_points())

        self.assertAlmostEqual(result["base_ns"], 15_000_000, delta=1_000)
        self.assertAlmostEqual(result["ns_per_decoding_sequence"], 60_000, delta=10)
        self.assertAlmostEqual(result["ns_per_decoding_sequence_squared"], 100, delta=0.1)
        self.assertAlmostEqual(result["ns_per_prefill_token"], 90_000, delta=1)
        self.assertAlmostEqual(result["ns_per_context_token"], 30, delta=0.01)
        self.assertLess(result["max_abs_residual"], 1e-6)

    def test_each_point_reports_measured_fitted_and_residual(self):
        points = grid_points()
        points[0]["step_ns"] *= 1.1

        result = fit(points)

        first = result["points"][0]
        self.assertEqual(first["measured_ns"], points[0]["step_ns"])
        self.assertAlmostEqual(
            first["residual"], (first["fitted_ns"] - first["measured_ns"]) / first["measured_ns"],
        )
        self.assertLess(first["residual"], 0)
        self.assertEqual(len(result["points"]), len(points))

    def test_the_output_loads_as_an_engine_cost(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "step_cost.json").write_text(json.dumps({"points": grid_points()}))
            subprocess.run([
                sys.executable, "-m", "bench.sim.fit_cost",
                "--step-cost", str(directory / "step_cost.json"),
                "--output", str(directory / "engine_cost.json"),
            ], cwd=ROOT, check=True, capture_output=True, timeout=60)

            cost = EngineCost.load(directory / "engine_cost.json")

        self.assertAlmostEqual(cost.ns_per_prefill_token, 90_000, delta=1)


if __name__ == "__main__":
    unittest.main()
