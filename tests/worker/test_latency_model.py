import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.worker.llm import LatencyModel


def load(data):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "latency.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return LatencyModel.load(path)


class LatencyModelTests(unittest.TestCase):
    def test_loads_parameters_and_ignores_fit_statistics(self):
        model = load({
            "prefill_ns_per_prompt_token": 50_000, "prefill_base_ns": 20_000_000,
            "ns_per_output_token": 25_000_000, "fit_rmse_ns": 1_000_000,
        })

        self.assertEqual(model, LatencyModel(50_000, 20_000_000, 25_000_000))

    def test_missing_or_negative_parameter_is_rejected(self):
        for data in (
            {"prefill_ns_per_prompt_token": 1, "prefill_base_ns": 1},
            {"prefill_ns_per_prompt_token": 1, "prefill_base_ns": -1, "ns_per_output_token": 1},
            {"prefill_ns_per_prompt_token": "1", "prefill_base_ns": 1, "ns_per_output_token": 1},
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                load(data)

    def test_first_token_is_linear_in_prompt_tokens(self):
        model = LatencyModel(50_000, 20_000_000, 25_000_000)

        first_token_ns = model.first_token_ns(prompt_tokens=1_000)

        self.assertEqual(first_token_ns, 1_000 * 50_000 + 20_000_000)

    def test_slot_time_adds_one_decode_step_per_token_after_the_first(self):
        model = LatencyModel(50_000, 20_000_000, 25_000_000)

        slot_ns = model.slot_ns(prompt_tokens=1_000, output_tokens=11)

        self.assertEqual(slot_ns, 70_000_000 + 10 * 25_000_000)

    def test_single_output_token_holds_the_slot_only_for_prefill(self):
        model = LatencyModel(50_000, 20_000_000, 25_000_000)

        self.assertEqual(model.slot_ns(1_000, 1), model.first_token_ns(1_000))


if __name__ == "__main__":
    unittest.main()
