"""Set the client's TTFT and TPOT against the engine's own histograms for one run.

Usage: client_vs_engine.py <requests.csv> <engine-before.prom> <engine-after.prom>

vLLM's histogram buckets are coarse, so percentiles read from them are only
interpolated. This compares exact quantities instead: at each finite bucket
bound, the share of requests at or below it, once for the client's
per-request values and once from the engine's buckets. Both sides count only
requests that got a first token (TTFT) or finished (TPOT); the client counts
successes, and the engine counts what it observed, so the counts are printed
too.
"""

import csv
import sys

sys.path.insert(0, "/root/inference-worker")
from bench.engine_metrics import run_buckets  # noqa: E402

PAIRS = [
    ("ttft_ns", "vllm:time_to_first_token_seconds"),
    ("tpot_ns", "vllm:request_time_per_output_token_seconds"),
]


def main():
    requests_path, before_path, after_path = sys.argv[1:4]
    rows = [row for row in csv.DictReader(open(requests_path)) if row["status"] == "success"]
    before, after = open(before_path).read(), open(after_path).read()
    for column, metric in PAIRS:
        values = [float(row[column]) / 1e9 for row in rows if row[column] not in ("", "None")]
        cumulative = run_buckets(before, after, metric)
        engine_total = cumulative[-1][1] if cumulative else 0
        print(f"{metric}: client n={len(values)}, engine n={engine_total:.0f}")
        print("  bound_s  client_share  engine_share  difference")
        for bound, count in cumulative:
            if bound == float("inf") or engine_total == 0 or not values:
                continue
            client_share = sum(value <= bound for value in values) / len(values)
            engine_share = count / engine_total
            if 0 < engine_share < 1 or 0 < client_share < 1:
                print(f"  {bound:7.3f}  {client_share:12.3f}  {engine_share:12.3f}"
                      f"  {client_share - engine_share:+10.3f}")


if __name__ == "__main__":
    main()
