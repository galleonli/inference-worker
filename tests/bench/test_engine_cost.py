import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.sim.engine_cost import EngineCost


PARAMETERS = {
    "base_ns": 10_000_000, "ns_per_decoding_sequence": 50_000,
    "ns_per_decoding_sequence_squared": 100, "ns_per_prefill_token": 90_000,
    "ns_per_context_token": 20,
}


def write_json(directory, data):
    path = Path(directory) / "engine_cost.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class EngineCostTests(unittest.TestCase):
    def test_step_adds_every_term(self):
        cost = EngineCost(**PARAMETERS)

        step = cost.step_ns(decoding_count=10, prefill_tokens=100, context_tokens=5_000)

        self.assertEqual(
            step, 10_000_000 + 50_000 * 10 + 100 * 10**2 + 90_000 * 100 + 20 * 5_000,
        )

    def test_step_is_rounded_to_whole_nanoseconds(self):
        cost = EngineCost(0.4, 0, 0, 0.3, 0)

        self.assertEqual(cost.step_ns(0, 1, 0), 1)

    def test_load_reads_the_five_parameters_and_ignores_other_keys(self):
        with TemporaryDirectory() as directory:
            path = write_json(directory, {**PARAMETERS, "points": [], "mape": 0.05})

            cost = EngineCost.load(path)

        self.assertEqual(cost, EngineCost(**PARAMETERS))

    def test_load_accepts_negative_fitted_parameters(self):
        with TemporaryDirectory() as directory:
            path = write_json(directory, {**PARAMETERS, "ns_per_decoding_sequence_squared": -3})

            cost = EngineCost.load(path)

        self.assertEqual(cost.ns_per_decoding_sequence_squared, -3)

    def test_load_rejects_a_missing_or_non_numeric_parameter(self):
        for broken in (
            {key: value for key, value in PARAMETERS.items() if key != "base_ns"},
            {**PARAMETERS, "ns_per_context_token": "20"},
            {**PARAMETERS, "ns_per_context_token": True},
        ):
            with self.subTest(broken=broken), TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    EngineCost.load(write_json(directory, broken))

    def test_load_rejects_a_non_object(self):
        with TemporaryDirectory() as directory, self.assertRaises(ValueError):
            EngineCost.load(write_json(directory, [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
