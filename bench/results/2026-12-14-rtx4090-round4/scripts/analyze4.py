"""Round 4 analysis: predictions against the validation runs, S1 to S4.

Usage: analyze4.py <runs dir> <predictions.csv> <engine_cost.json> <output dir>

Judging rules, fixed with the predictions and before any validation run:
- S1: mean of |residual| over the measured grid points <= 8%, and no point's
  |residual| over 20%, residual = (fitted - measured) / measured.
- S2: per run, error = (predicted - measured) / measured SLO goodput; the mean
  of |error| over the 30 runs <= 5%, and no run over 15%.
- S3: per run, |predicted - measured| share of successes over the TPOT SLO
  <= 15 percentage points.
- S4: runs grouped by token budget (a0: 2048; g-B-half: B/2; g-B and j: B;
  g-B-double: 2B); per group, the mean over its runs of
  |predicted - measured| / measured p99 TPOT <= 15%.
The measured over-TPOT share counts, among successes with a TPOT, those over
the TPOT SLO, from the per-request timings, as the prediction does.
"""

import csv
import json
from pathlib import Path
import statistics
import sys

TPOT_SLO_NS = 50_000_000
BUDGET_GROUP = {"a0": "2048 (a0)", "g-B-half": "B/2", "g-B": "B", "j": "B", "g-B-double": "2B"}


def measured_runs(runs: Path) -> dict:
    measured = {}
    for path in sorted(runs.glob("main-*-seed*.csv")):
        if ".partial" in path.name:
            continue
        name = path.name[len("main-"):].rsplit("-seed", 1)[0]
        for row in csv.DictReader(path.open()):
            rate = float(row["rate_per_second"])
            seed = int(row["seed"])
            timings = runs / f"main-{name}-seed{seed}.partial-rate{rate:g}-seed{seed}-{row['config']}-requests.csv"
            tpots = [float(t["tpot_ns"]) for t in csv.DictReader(timings.open())
                     if t["status"] == "success" and t["tpot_ns"]]
            row["over_tpot_share"] = sum(t > TPOT_SLO_NS for t in tpots) / len(tpots) if tpots else None
            measured[(name, seed, rate)] = row
    return measured


def main():
    runs, predictions_path, cost_path, output = (Path(a) for a in sys.argv[1:5])
    output.mkdir(parents=True, exist_ok=True)
    measured = measured_runs(runs)
    cost = json.loads(cost_path.read_text())
    comparison = []
    for prediction in csv.DictReader(predictions_path.open()):
        key = (prediction["config"], int(prediction["seed"]), float(prediction["rate_per_second"]))
        run = measured[key]
        if run["workload_sha256"] != prediction["workload_sha256"]:
            raise SystemExit(f"{key}: the measured run used another workload")
        predicted_over = float(prediction["over_tpot_share"]) if prediction["over_tpot_share"] else None
        comparison.append({
            "config": key[0], "seed": key[1], "multiplier": prediction["multiplier"],
            "rate_per_second": key[2], "budget_group": BUDGET_GROUP[key[0]],
            "predicted_goodput": float(prediction["slo_goodput_per_second"]),
            "measured_goodput": float(run["slo_goodput_per_second"]),
            "predicted_slo_share": float(prediction["slo_met_share"]),
            "measured_slo_share": float(run["slo_met_share"]),
            "predicted_over_tpot_share": predicted_over,
            "measured_over_tpot_share": run["over_tpot_share"],
            "predicted_p50_tpot_ms": float(prediction["p50_tpot_ms"]),
            "measured_p50_tpot_ms": float(run["p50_tpot_ms"]),
            "predicted_p99_tpot_ms": float(prediction["p99_tpot_ms"]),
            "measured_p99_tpot_ms": float(run["p99_tpot_ms"]),
            "measured_engine_503": run["engine_admission_rejections"],
            "measured_execution_failed": run["execution_failed"],
            "measured_rejected": run["rejected"],
        })
    for row in comparison:
        row["goodput_error"] = (row["predicted_goodput"] - row["measured_goodput"]) / row["measured_goodput"]
        row["over_tpot_difference_points"] = 100 * (
            (row["predicted_over_tpot_share"] or 0) - (row["measured_over_tpot_share"] or 0))
        row["p99_tpot_error"] = (
            (row["predicted_p99_tpot_ms"] - row["measured_p99_tpot_ms"]) / row["measured_p99_tpot_ms"])
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)

    residuals = [abs(p["residual"]) for p in cost["points"]]
    s1 = statistics.fmean(residuals) <= 0.08 and max(residuals) <= 0.20
    errors = [abs(r["goodput_error"]) for r in comparison]
    s2 = statistics.fmean(errors) <= 0.05 and max(errors) <= 0.15
    s3 = all(abs(r["over_tpot_difference_points"]) <= 15 for r in comparison)
    groups = {}
    for row in comparison:
        groups.setdefault(row["budget_group"], []).append(abs(row["p99_tpot_error"]))
    s4 = all(statistics.fmean(values) <= 0.15 for values in groups.values())
    lines = [
        "# Round 4: predictions against measurements", "",
        f"S1: mean |residual| {100 * statistics.fmean(residuals):.1f}%, largest "
        f"{100 * max(residuals):.1f}% over {len(residuals)} points: {'pass' if s1 else 'fail'}",
        f"S2: mean |goodput error| {100 * statistics.fmean(errors):.1f}%, largest "
        f"{100 * max(errors):.1f}%: {'pass' if s2 else 'fail'}",
        f"S3: largest |over-TPOT difference| "
        f"{max(abs(r['over_tpot_difference_points']) for r in comparison):.1f} points: "
        f"{'pass' if s3 else 'fail'}",
        "S4: mean |p99 TPOT error| per budget group: " + ", ".join(
            f"{group} {100 * statistics.fmean(values):.1f}%" for group, values in groups.items())
        + f": {'pass' if s4 else 'fail'}",
        "",
        "| config | seed | x C | goodput pred / meas | error | SLO share pred / meas | "
        "over-TPOT pred / meas | p50 TPOT pred / meas | p99 TPOT pred / meas | p99 error |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in comparison:
        def share(value):
            return "" if value is None else f"{100 * value:.1f}%"
        lines.append(
            f"| {r['config']} | {r['seed']} | {r['multiplier']} | "
            f"{r['predicted_goodput']:.2f} / {r['measured_goodput']:.2f} | "
            f"{100 * r['goodput_error']:+.1f}% | "
            f"{share(r['predicted_slo_share'])} / {share(r['measured_slo_share'])} | "
            f"{share(r['predicted_over_tpot_share'])} / {share(r['measured_over_tpot_share'])} | "
            f"{r['predicted_p50_tpot_ms']:.1f} / {r['measured_p50_tpot_ms']:.1f} | "
            f"{r['predicted_p99_tpot_ms']:.1f} / {r['measured_p99_tpot_ms']:.1f} | "
            f"{100 * r['p99_tpot_error']:+.1f}% |")
    (output / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[2:6]))


if __name__ == "__main__":
    main()
