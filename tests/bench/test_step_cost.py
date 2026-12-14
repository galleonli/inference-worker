import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.fake_engine import FakeEngine
from bench.step_cost import (
    decode_step_ns, fits_kv_cache, injected_step_ns, kv_cache_tokens,
)


ROOT = Path(__file__).resolve().parents[2]


class StepValueTests(unittest.TestCase):
    def test_injected_step_is_the_median_of_each_streams_longest_later_gap(self):
        streams = [
            [0, 10, 20, 50, 60],    # longest gap after 15: 30
            [5, 15, 25, 65, 75],    # 40
            [-90, 10, 12, 32, 42],  # the 100 gap ends before 15, so 20
        ]

        self.assertEqual(injected_step_ns(streams, injected_ns=15), 30)

    def test_decode_step_is_the_median_of_each_streams_median_recent_gap(self):
        streams = [[0, 100, 110, 120, 130], [0, 10, 20, 40, 60]]

        # Over the last 3 gaps: medians 10 and 20.
        self.assertEqual(decode_step_ns(streams, tokens=3), 15)

    def test_kv_cache_size_is_read_from_the_engine_log(self):
        log = "INFO [kv_cache_utils.py:1168] GPU KV cache size: 118,784 tokens, Maximum ..."

        self.assertEqual(kv_cache_tokens(log), 118_784)

    def test_a_log_without_the_size_is_an_error(self):
        with self.assertRaises(ValueError):
            kv_cache_tokens("nothing here")

    def test_points_over_eighty_percent_of_the_cache_are_skipped(self):
        self.assertTrue(fits_kv_cache(64, 512, 300, capacity=118_784))
        self.assertFalse(fits_kv_cache(128, 512, 300, capacity=118_784))


class StepCostScriptTests(unittest.TestCase):
    def test_measures_every_point_that_fits_and_lists_the_skipped_ones(self):
        engine = FakeEngine(ns_per_output_token=2_000_000)
        engine.start()
        self.addCleanup(engine.stop)
        with TemporaryDirectory() as directory:
            log = Path(directory) / "engine.log"
            # 80% of 300 is 240: two requests of 100 + 40 tokens do not fit.
            log.write_text("GPU KV cache size: 300 tokens\n", encoding="utf-8")
            output = Path(directory) / "step_cost.json"
            subprocess.run([
                sys.executable, "-m", "bench.step_cost", "--output", str(output),
                "--engine-url", engine.url, "--engine-log", str(log),
                "--decoding-counts", "1", "2", "--context-prompt-tokens", "8", "100",
                "--prefill-tokens", "0", "16", "--output-tokens", "40", "--repeats", "1",
                "--check-streams", "2",
            ], cwd=ROOT, check=True, capture_output=True, timeout=120)
            result = json.loads(output.read_text())

        measured = [(p["decoding_count"], p["context_prompt_tokens"], p["prefill_tokens"])
                    for p in result["points"]]
        self.assertEqual(measured, [(1, 8, 0), (1, 8, 16), (1, 100, 0), (1, 100, 16),
                                    (2, 8, 0), (2, 8, 16)])
        self.assertEqual(len(result["skipped"]), 2)
        self.assertEqual(result["kv_cache_tokens"], 300)
        # The fake engine does not batch, so every gap is about one token time.
        for point in result["points"]:
            self.assertGreater(point["step_ns"], 1_000_000)
            self.assertLess(point["step_ns"], 50_000_000)
            self.assertGreaterEqual(point["context_tokens"], point["decoding_count"] * 8)


if __name__ == "__main__":
    unittest.main()
