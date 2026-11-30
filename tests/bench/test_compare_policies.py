import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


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

        self.assertEqual([row["policy"] for row in rows], ["fifo", "work-cap", "deadline"])
        self.assertEqual(len({row["workload_sha256"] for row in rows}), 1)
        self.assertEqual({row["request_count"] for row in rows}, {"10"})
        self.assertEqual({(row["transport_error"], row["timeout"]) for row in rows}, {("0", "0")})
        self.assertEqual(workload_files, ["comparison-rate50-seed3.json"])


if __name__ == "__main__":
    unittest.main()
