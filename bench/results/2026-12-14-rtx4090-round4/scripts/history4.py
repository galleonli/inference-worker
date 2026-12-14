"""Simulate rounds 2 and 3 with each round's own linear step model, without corrections.

Usage: history4.py <output dir>

Run from the repository root with PYTHONPATH=.:<this directory>. For every
main run in a round's analysis/all_runs.csv, rebuilds its workload (the
SHA256 must match), simulates it with an EngineCost made from that round's
step_model.json (base, per decoding sequence, per prefill token; no squared or
context term), and compares SLO goodput, the share of successes over the
TPOT SLO, and p99 TPOT with what was measured. Writes history.csv, one row
per run, and history_by_config.csv, the errors per round and configuration.
No pass criteria; this records the linear model's limits.
"""

import csv
from pathlib import Path
import statistics
import sys

from bench.sim.engine_cost import EngineCost
from bench.sim.replay import run_row
from bench.trace.burstgpt import read_trace
from common4 import configuration, tpot_over_share, workload
from src.worker.step_model import StepModel

ROUNDS = {
    "round2": ("bench/results/2026-12-01-rtx4090-round2", 307),
    "round3": ("bench/results/2026-12-01-rtx4090-round3", 327),
}


def number(value):
    return None if value in ("", None) else float(value)


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    trace = read_trace(Path("data/BurstGPT_1.csv"))
    rows = []
    for label, (directory, budget) in ROUNDS.items():
        step_model = StepModel.load(Path(directory) / "step-model" / "step_model.json")
        cost = EngineCost(step_model.step_base_ns, step_model.ns_per_decoding_sequence, 0,
                          step_model.ns_per_prefill_token, 0)
        measured_runs = [r for r in csv.DictReader(open(Path(directory) / "analysis" / "all_runs.csv"))
                         if r["tag"] == "main"]
        for measured in measured_runs:
            seed, rate = int(measured["seed"]), float(measured["rate"] if "rate" in measured
                                                      else measured["rate_per_second"])
            built, sha = workload(trace, seed, rate)
            if sha != measured["workload_sha256"]:
                raise SystemExit(f"{label} {measured['name']} seed {seed} rate {rate}: workload differs")
            engine, worker = configuration(measured["name"], budget, step_model)
            row, results = run_row(built, sha, seed, measured["name"], "simulated",
                                   cost, engine, worker)
            simulated_over = tpot_over_share(results, built["tpot_slo_ns"])
            measured_goodput = float(measured["slo_goodput_per_second"])
            rows.append({
                "round": label, "config": measured["name"], "seed": seed, "rate_per_second": rate,
                "measured_goodput": measured_goodput,
                "simulated_goodput": row["slo_goodput_per_second"],
                "goodput_error": (row["slo_goodput_per_second"] - measured_goodput) / measured_goodput,
                "measured_over_tpot_share": number(measured["over_tpot_share"]),
                "simulated_over_tpot_share": simulated_over,
                "measured_p99_tpot_ms": number(measured["p99_tpot_ms"]),
                "simulated_p99_tpot_ms": row["p99_tpot_ms"],
            })
            print(f"{label} {measured['name']} seed={seed} rate={rate:g}: "
                  f"measured {measured_goodput:.2f}, simulated {row['slo_goodput_per_second']:.2f}",
                  flush=True)
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for label in ROUNDS:
        for name in sorted({r["config"] for r in rows if r["round"] == label}):
            group = [r for r in rows if r["round"] == label and r["config"] == name]
            p99 = [abs(r["simulated_p99_tpot_ms"] - r["measured_p99_tpot_ms"]) / r["measured_p99_tpot_ms"]
                   for r in group if r["measured_p99_tpot_ms"] and r["simulated_p99_tpot_ms"]]
            summary.append({
                "round": label, "config": name, "runs": len(group),
                "mean_abs_goodput_error": statistics.fmean(abs(r["goodput_error"]) for r in group),
                "max_abs_goodput_error": max(abs(r["goodput_error"]) for r in group),
                "mean_signed_goodput_error": statistics.fmean(r["goodput_error"] for r in group),
                "mean_abs_p99_tpot_error": statistics.fmean(p99) if p99 else None,
            })
    with (output / "history_by_config.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
