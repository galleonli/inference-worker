import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.worker.step_model import StepModel


def load(data):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "step_model.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return StepModel.load(path)


class StepModelTests(unittest.TestCase):
    def test_loads_parameters_and_ignores_fit_details(self):
        model = load({
            "step_base_ns": 16_000_000, "ns_per_decoding_sequence": 90_000,
            "ns_per_prefill_token": 85_000, "tokens_per_step": 300, "decode_points": [],
        })

        self.assertEqual(model, StepModel(16_000_000, 90_000, 85_000))

    def test_missing_or_negative_parameter_is_rejected(self):
        for data in (
            {"step_base_ns": 1, "ns_per_decoding_sequence": 1},
            {"step_base_ns": 1, "ns_per_decoding_sequence": -1, "ns_per_prefill_token": 1},
            {"step_base_ns": "1", "ns_per_decoding_sequence": 1, "ns_per_prefill_token": 1},
            [1, 2, 3],
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                load(data)

    def test_step_adds_each_decoding_sequence_and_each_prefill_token(self):
        model = StepModel(16_000_000, 90_000, 85_000)

        step_ns = model.step_ns(decoding_count=10, prefill_tokens=200)

        self.assertEqual(step_ns, 16_000_000 + 10 * 90_000 + 200 * 85_000)

    def test_empty_step_takes_the_base_time(self):
        model = StepModel(16_000_000, 90_000, 85_000)

        self.assertEqual(model.step_ns(0, 0), 16_000_000)


if __name__ == "__main__":
    unittest.main()
