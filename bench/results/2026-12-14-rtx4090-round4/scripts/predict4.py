"""Write the round 4 predictions: simulate the 30 validation runs before they are measured.

Usage: predict4.py <engine_cost.json> <step_model.json> <B> <output dir>

Run from the repository root with PYTHONPATH=.:<this directory>. Simulates
seeds 21, 24 and 52 at 1.2C and 1.5C under a0, g-B-half, g-B, g-B-double and
j, with the engine cost fitted from bench/step_cost.py, and writes
predictions.csv with, per run, the SLO goodput, the SLO share, the share of
successes over the TPOT SLO, and the p50 and p99 TPOT, plus the full
simulated rows (simulated_runs.csv) and request timings (requests/).
"""

import csv
import json
from pathlib import Path
import sys

from bench.sim.engine_cost import EngineCost
from bench.sim.replay import run_row
from bench.synthetic.compare_policies import write_csv, write_request_timings
from bench.trace.burstgpt import read_trace
from common4 import configuration, rate_for, tpot_over_share, workload
from src.worker.step_model import StepModel

CAPACITIES = {21: 15, 24: 12, 52: 26}
MULTIPLIERS = (1.2, 1.5)
CONFIGS = ("a0", "g-B-half", "g-B", "g-B-double", "j")
PREDICTION_FIELDS = [
    "config", "seed", "multiplier", "rate_per_second", "workload_sha256",
    "slo_goodput_per_second", "slo_met_share", "over_tpot_share", "p50_tpot_ms", "p99_tpot_ms",
]


def main():
    cost_path, step_model_path, budget, output = sys.argv[1:5]
    cost = EngineCost.load(Path(cost_path))
    step_model = StepModel.load(Path(step_model_path))
    budget = int(budget)
    output = Path(output)
    (output / "requests").mkdir(parents=True, exist_ok=True)
    trace = read_trace(Path("data/BurstGPT_1.csv"))
    rows, predictions = [], []
    for seed, capacity in CAPACITIES.items():
        for multiplier in MULTIPLIERS:
            rate = rate_for(capacity, multiplier)
            built, sha = workload(trace, seed, rate)
            for name in CONFIGS:
                engine, worker = configuration(name, budget, step_model)
                row, results = run_row(built, sha, seed, name, "simulated", cost, engine, worker)
                rows.append(row)
                write_request_timings(
                    output / "requests" / f"{name}-seed{seed}-rate{rate:g}.csv", results,
                )
                predictions.append({
                    "config": name, "seed": seed, "multiplier": multiplier,
                    "rate_per_second": rate, "workload_sha256": sha,
                    "slo_goodput_per_second": row["slo_goodput_per_second"],
                    "slo_met_share": row["slo_met_share"],
                    "over_tpot_share": tpot_over_share(results, built["tpot_slo_ns"]),
                    "p50_tpot_ms": row["p50_tpot_ms"], "p99_tpot_ms": row["p99_tpot_ms"],
                })
                print(f"{name} seed={seed} x{multiplier}: {row['slo_goodput_per_second']:.2f}/s",
                      flush=True)
    write_csv(output / "simulated_runs.csv", rows, "llm-v1")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(predictions)
    (output / "inputs.json").write_text(json.dumps({
        "engine_cost": cost_path, "step_model": step_model_path, "budget": budget,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
