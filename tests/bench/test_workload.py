import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from bench.synthetic.workload import generate_workload


class WorkloadTests(unittest.TestCase):
    def test_seed_repeats_work_mix(self):
        first = generate_workload(count=100, seed=17)
        self.assertEqual(first, generate_workload(count=100, seed=17))
        other = generate_workload(count=100, seed=18)
        self.assertNotEqual(
            [r["estimated_work_ns"] for r in first["requests"]],
            [r["estimated_work_ns"] for r in other["requests"]],
        )
        self.assertEqual(
            [r["arrival_ns"] for r in first["requests"]],
            [r["arrival_ns"] for r in other["requests"]],
        )

    def test_arrivals_and_deadlines(self):
        workload = generate_workload(
            count=4, interval_ms=7, short_ms=2, long_ms=9, timeout_ms=20,
        )
        requests = workload["requests"]
        self.assertEqual(len(requests), 4)
        self.assertEqual(len({r["request_id"] for r in requests}), 4)
        self.assertEqual(
            [r["arrival_ns"] for r in requests],
            [0, 7_000_000, 14_000_000, 21_000_000],
        )
        self.assertEqual(
            [r["deadline_ns"] for r in requests],
            [20_000_000, 27_000_000, 34_000_000, 41_000_000],
        )
        self.assertEqual(workload["interval_ns"], 7_000_000)
        self.assertEqual(workload["timeout_ns"], 20_000_000)
        for request in requests:
            self.assertIn(request["estimated_work_ns"], (2_000_000, 9_000_000))

    def test_all_short_or_all_long(self):
        for fraction, expected in [(0, 3_000_000), (1, 8_000_000)]:
            with self.subTest(fraction=fraction):
                workload = generate_workload(
                    count=10, short_ms=3, long_ms=8, long_fraction=fraction,
                )
                self.assertEqual(
                    [r["estimated_work_ns"] for r in workload["requests"]],
                    [expected] * 10,
                )

    def test_invalid_settings(self):
        cases = [
            {"count": 0}, {"interval_ms": 0}, {"short_ms": -1},
            {"short_ms": 101}, {"long_ms": 5001},
            {"long_fraction": -0.1}, {"long_fraction": 1.1},
            {"long_fraction": float("nan")},
            {"timeout_ms": 0}, {"timeout_ms": 60001},
        ]
        for settings in cases:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                generate_workload(**settings)

    def test_cli_saves_reproducible_json(self):
        root = Path(__file__).resolve().parents[2]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "workload.json"
            command = [
                sys.executable, "-m", "bench.synthetic.workload",
                "--output", str(output), "--count", "12", "--seed", "7",
            ]
            subprocess.run(command, cwd=root, check=True, capture_output=True, timeout=5)
            first = output.read_bytes()
            subprocess.run(command, cwd=root, check=True, capture_output=True, timeout=5)
            self.assertEqual(output.read_bytes(), first)
            self.assertEqual(json.loads(first), generate_workload(count=12, seed=7))


if __name__ == "__main__":
    unittest.main()
