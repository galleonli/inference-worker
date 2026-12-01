"""Round 3 analysis: per-run table, capacities, K1-K4, and prediction-log statistics.

Usage: analyze3.py <runs dir> <capacities.json> <output dir> [<workloads dir>]

Reads every <tag>-<name>-seed<seed>.csv that round3.py wrote, the per-request
timings next to it, and, for i and j, the prediction logs. Writes
all_runs.csv, predictions.csv (one row per i or j run) and tables.md.

Definitions, fixed before the runs:
- goodput: requests that met both SLOs per second of the window; token
  goodput: their prompt and output tokens per second; SLO share: their share
  of all requests.
- capacity at a threshold: going up the rates a configuration ran, the
  highest rate up to which every rate has an SLO share of at least the
  threshold; "<x" when the lowest rate x already falls short.
- aborted late: failed executions minus the engine's own 503 rejections,
  that is requests stopped at their first-token deadline.
- accepted late (K4): rows of a prediction log with no first output, or one
  after the budget.
- the repeated point (seed 21 at 1.5C) is judged on the mean of its three
  runs; each run is listed as well.
- ratio statistics cover the accepted records that got a first output;
  qualifying records are those whose predicted wait is at least half their
  budget, the ones calibration learns from.

With a workloads directory, the correction over time is read against each
request's arrival; without one, against the order in which records ended.
"""

import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

TPOT_SLO_NS = 50_000_000
RUN_FILE = re.compile(r"^(main|rep2|rep3)-(.+)-seed(\d+)\.csv$")
CONFIG_ORDER = ["a0", "g-B", "h-t4000", "h-t12000", "i", "j"]
STATUS_COLUMNS = ["success", "rejected", "execution_failed", "timeout", "expired_before_send"]


def number(value):
    return None if value in ("", None) else float(value)


def nearest_rank(values, fraction):
    ranked = sorted(values)
    return ranked[math.ceil(fraction * len(ranked)) - 1] if ranked else None


def run_stem(tag, name, seed, rate, config):
    return f"{tag}-{name}-seed{seed}.partial-rate{rate:g}-seed{seed}-{config}"


def load_runs(runs, capacities):
    rows = []
    for path in sorted(runs.glob("*.csv")):
        match = RUN_FILE.match(path.name)
        if match is None:
            continue
        tag, name, seed = match.group(1), match.group(2), match.group(3)
        for row in csv.DictReader(path.open()):
            rate = float(row["rate_per_second"])
            row.update(tag=tag, name=name, seed=seed, rate=rate,
                       multiplier=round(rate / capacities[seed], 1))
            stem = run_stem(tag, name, seed, rate, row["config"])
            timings = list(csv.DictReader((runs / f"{stem}-requests.csv").open()))
            successes = [t for t in timings if t["status"] == "success" and t["tpot_ns"]]
            row["over_tpot"] = sum(float(t["tpot_ns"]) > TPOT_SLO_NS for t in successes)
            row["over_tpot_share"] = row["over_tpot"] / len(successes) if successes else None
            row["engine_503"] = number(row["engine_admission_rejections"]) or 0
            row["aborted_late"] = number(row["execution_failed"]) - row["engine_503"]
            row["predictions_path"] = runs / f"{stem}-predictions.csv"
            row["timings"] = timings
            rows.append(row)
    return rows


def arrivals(workloads, row):
    """Return {attempt_id: arrival_ns} for a run, or None without workloads."""
    if workloads is None:
        return None
    stem = f"{row['tag']}-{row['name']}-seed{row['seed']}.partial-rate{row['rate']:g}-seed{row['seed']}"
    workload = json.loads((workloads / f"{stem}.json").read_text())
    by_request = {r["request_id"]: r["arrival_ns"] for r in workload["requests"]}
    return {t["attempt_id"]: by_request[t["request_id"]] for t in row["timings"]}


def prediction_summary(row, workloads):
    logged = list(csv.DictReader(row["predictions_path"].open()))
    late = [r for r in logged if r["actual_wait_ns"] == ""
            or int(r["actual_wait_ns"]) > int(r["budget_ns"])]
    with_output = [r for r in logged if r["actual_wait_ns"] != ""]
    ratios = [int(r["actual_wait_ns"]) / int(r["predicted_wait_ns"]) for r in with_output]
    qualifying = [int(r["actual_wait_ns"]) / int(r["predicted_wait_ns"]) for r in with_output
                  if int(r["predicted_wait_ns"]) >= 0.5 * int(r["budget_ns"])]
    order = arrivals(workloads, row)
    if order is not None:
        logged.sort(key=lambda r: order[r["attempt_id"]])
    corrections = [float(r["correction"]) for r in logged]
    first_raised = next((index for index, c in enumerate(corrections) if c > 1), None)
    return {
        "accepted": len(logged),
        "accepted_late": len(late),
        "accepted_late_share": len(late) / len(logged) if logged else None,
        "ratio_p50": nearest_rank(ratios, 0.5),
        "ratio_p90": nearest_rank(ratios, 0.9),
        "qualifying": len(qualifying),
        "qualifying_ratio_p50": nearest_rank(qualifying, 0.5),
        "qualifying_ratio_p90": nearest_rank(qualifying, 0.9),
        "correction_min": min(corrections, default=None),
        "correction_max": max(corrections, default=None),
        "correction_last": corrections[-1] if corrections else None,
        # Share of the accepted records, in arrival order, admitted before
        # the correction first rose above 1.
        "correction_first_raised_at": None if first_raised is None else first_raised / len(logged),
        "correction_order": "arrival" if order is not None else "end",
    }


def capacity(points, threshold):
    """points: [(multiplier, slo share)] of one configuration on one window."""
    reached = None
    for multiplier, share in sorted(points):
        if share < threshold:
            break
        reached = multiplier
    if reached is None:
        return f"<{min(points)[0]:.1f}C"
    return f"{reached:.1f}C"


def fmt(value, digits=2):
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer() and digits == 0:
        return f"{value:.0f}"
    return f"{value:.{digits}f}"


def main():
    runs, capacities_path, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    workloads = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    capacities = json.loads(capacities_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    rows = load_runs(runs, capacities)
    for row in rows:
        if row["name"] in ("i", "j"):
            row.update(prediction_summary(row, workloads))

    columns = [
        "tag", "name", "seed", "multiplier", "rate", "slo_goodput_per_second",
        "slo_token_goodput_per_second", "slo_met_share", "slo_met_count", "request_count",
        *STATUS_COLUMNS, "engine_503", "aborted_late", "p50_ttft_ms", "p99_ttft_ms",
        "p50_tpot_ms", "p99_tpot_ms", "over_tpot", "over_tpot_share", "engine_max_waiting",
        "engine_preemptions", "output_token_mismatch_count", "accepted", "accepted_late",
        "accepted_late_share", "workload_sha256",
    ]
    with (output / "all_runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (int(r["seed"]), CONFIG_ORDER.index(r["name"]),
                                                     r["rate"], r["tag"])))
    prediction_columns = [
        "tag", "name", "seed", "multiplier", "accepted", "accepted_late", "accepted_late_share",
        "ratio_p50", "ratio_p90", "qualifying", "qualifying_ratio_p50", "qualifying_ratio_p90",
        "correction_min", "correction_max", "correction_last", "correction_first_raised_at",
        "correction_order",
    ]
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=prediction_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted((r for r in rows if r["name"] in ("i", "j")),
                                key=lambda r: (int(r["seed"]), r["name"], r["multiplier"], r["tag"])))

    # Mean over the runs of each point; the repeated point has three.
    by_point = defaultdict(list)
    for row in rows:
        by_point[(row["seed"], row["name"], row["multiplier"])].append(row)

    def mean(seed, name, multiplier, field):
        point = by_point.get((seed, name, multiplier))
        if not point:
            return None
        return statistics.fmean(float(r[field]) for r in point)

    lines = ["# Round 3 tables", ""]
    seeds = sorted({r["seed"] for r in rows}, key=int)

    lines += ["## Capacity", "",
              "Highest rate, as a multiple of C, up to which every rate meets the SLO share.", "",
              "| window | config | 99% | 90% | rates run |", "|---|---|---|---|---|"]
    for seed in seeds:
        for name in CONFIG_ORDER:
            points = [(r["multiplier"], float(r["slo_met_share"]))
                      for r in rows if r["seed"] == seed and r["name"] == name and r["tag"] == "main"]
            if points:
                lines.append(
                    f"| {seed} | {name} | {capacity(points, 0.99)} | {capacity(points, 0.90)} | "
                    f"{min(points)[0]:.1f}-{max(points)[0]:.1f}C |")
    lines.append("")

    for seed in seeds:
        lines += [f"## Window seed {seed} (C = {capacities[seed]} req/s)", "",
                  "| x C | config | goodput | token goodput | SLO share | success | rejected | "
                  "engine 503 | aborted late | expired | TTFT p50/p99 ms | TPOT p50/p99 ms | "
                  "TPOT over | engine max waiting |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in sorted((r for r in rows if r["seed"] == seed and r["tag"] == "main"),
                          key=lambda r: (r["multiplier"], CONFIG_ORDER.index(r["name"]))):
            share = row["over_tpot_share"]
            lines.append(
                f"| {row['multiplier']:.1f} | {row['name']} | "
                f"{float(row['slo_goodput_per_second']):.2f} | "
                f"{float(row['slo_token_goodput_per_second']):.0f} | "
                f"{100 * float(row['slo_met_share']):.1f}% | {row['success']} | {row['rejected']} | "
                f"{row['engine_503']:.0f} | {row['aborted_late']:.0f} | "
                f"{float(row['timeout']) + float(row['expired_before_send']):.0f} | "
                f"{fmt(number(row['p50_ttft_ms']), 0)}/{fmt(number(row['p99_ttft_ms']), 0)} | "
                f"{fmt(number(row['p50_tpot_ms']), 1)}/{fmt(number(row['p99_tpot_ms']), 1)} | "
                f"{row['over_tpot']} ({'' if share is None else f'{100 * share:.1f}%'}) | "
                f"{fmt(number(row['engine_max_waiting']), 0)} |")
        lines.append("")

    repeats = [r for r in rows if r["tag"] != "main" or (r["seed"] == "21" and r["multiplier"] == 1.5
                                                         and r["name"] in ("h-t4000", "h-t12000", "i", "j"))]
    lines += ["## Repeated point: seed 21 at 1.5C", "",
              "| config | run | goodput | token goodput | SLO share | rejected | engine 503 | aborted late |",
              "|---|---|---|---|---|---|---|---|"]
    for row in sorted(repeats, key=lambda r: (CONFIG_ORDER.index(r["name"]), r["tag"])):
        lines.append(
            f"| {row['name']} | {row['tag']} | {float(row['slo_goodput_per_second']):.2f} | "
            f"{float(row['slo_token_goodput_per_second']):.0f} | "
            f"{100 * float(row['slo_met_share']):.1f}% | {row['rejected']} | "
            f"{row['engine_503']:.0f} | {row['aborted_late']:.0f} |")
    lines.append("")

    # K1: j against h-t12000 everywhere and h-t4000 on seed 21, by requests and by tokens.
    lines += ["## K1", "",
              "j / h at each point (mean of runs at the repeated point). Pass needs >= 0.97.", "",
              "| window | x C | by | j | h-t12000 | j / h-t12000 | h-t4000 | j / h-t4000 |",
              "|---|---|---|---|---|---|---|---|"]
    k1 = True
    for seed in seeds:
        for multiplier in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
            for label, field in (("requests", "slo_goodput_per_second"),
                                 ("tokens", "slo_token_goodput_per_second")):
                j = mean(seed, "j", multiplier, field)
                h12 = mean(seed, "h-t12000", multiplier, field)
                h4 = mean(seed, "h-t4000", multiplier, field)
                if j is None or h12 is None:
                    continue
                ratios = [j / h12] + ([j / h4] if h4 is not None else [])
                k1 &= all(ratio >= 0.97 for ratio in ratios)
                lines.append(
                    f"| {seed} | {multiplier:.1f} | {label} | {j:.2f} | {h12:.2f} | {j / h12:.3f} | "
                    f"{fmt(h4)} | {'' if h4 is None else f'{j / h4:.3f}'} |")
    lines += ["", f"K1: {'pass' if k1 else 'fail'}", ""]

    lines += ["## K2", "", "| window | x C | j | i | j / i |", "|---|---|---|---|---|"]
    k2 = True
    for seed in ("24", "52"):
        for multiplier in (1.2, 1.5):
            j = mean(seed, "j", multiplier, "slo_goodput_per_second")
            i = mean(seed, "i", multiplier, "slo_goodput_per_second")
            if j is None or i is None:
                continue
            k2 &= j >= 0.98 * i
            lines.append(f"| {seed} | {multiplier:.1f} | {j:.2f} | {i:.2f} | {j / i:.3f} |")
    lines += ["", f"K2 (>= 0.98): {'pass' if k2 else 'fail'}", ""]

    j = mean("21", "j", 1.5, "slo_goodput_per_second")
    i = mean("21", "i", 1.5, "slo_goodput_per_second")
    if j is not None and i is not None:
        lines += ["## K3", "",
                  f"seed 21 at 1.5C, mean of runs: j {j:.2f}, i {i:.2f}, j / i {j / i:.3f}. "
                  f"Pass needs >= 1.05: {'pass' if j >= 1.05 * i else 'fail'}. "
                  f"Predicted j 18.5-19.5: {'inside' if 18.5 <= j <= 19.5 else 'outside'}.", ""]

    lines += ["## K4 and prediction logs", "",
              "accepted late: accepted records with no first output by their deadline. "
              "Ratios: actual / uncorrected predicted wait, over records with a first output; "
              "q: the qualifying ones. Correction over the run, in "
              "arrival order when workloads are given.", "",
              "| window | x C | config | run | accepted | accepted late | share | ratio p50/p90 | "
              "q count | q ratio p50/p90 | correction min-max | last | first above 1 at |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    k4 = True
    for row in sorted((r for r in rows if r["name"] in ("i", "j")),
                      key=lambda r: (int(r["seed"]), r["multiplier"], r["name"], r["tag"])):
        if row["name"] == "j":
            k4 &= row["accepted_late_share"] <= 0.10
        raised = row["correction_first_raised_at"]
        lines.append(
            f"| {row['seed']} | {row['multiplier']:.1f} | {row['name']} | {row['tag']} | "
            f"{row['accepted']} | {row['accepted_late']} | {100 * row['accepted_late_share']:.1f}% | "
            f"{fmt(row['ratio_p50'])}/{fmt(row['ratio_p90'])} | {row['qualifying']} | "
            f"{fmt(row['qualifying_ratio_p50'])}/{fmt(row['qualifying_ratio_p90'])} | "
            f"{fmt(row['correction_min'])}-{fmt(row['correction_max'])} | "
            f"{fmt(row['correction_last'])} | {'' if raised is None else f'{100 * raised:.0f}%'} |")
    lines += ["", f"K4 (every j run <= 10%): {'pass' if k4 else 'fail'}", ""]

    # Fixed queued-token limit against the best limit at each point (seed 21 has two).
    lines += ["## j against h: best limit per point and one fixed limit", "",
              "| window | x C | j | best h (limit) | j / best h | h-t12000 fixed | j / fixed |",
              "|---|---|---|---|---|---|---|"]
    for seed in seeds:
        for multiplier in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
            j = mean(seed, "j", multiplier, "slo_goodput_per_second")
            hs = {name: mean(seed, name, multiplier, "slo_goodput_per_second")
                  for name in ("h-t4000", "h-t12000")}
            hs = {name: value for name, value in hs.items() if value is not None}
            if j is None or not hs:
                continue
            best = max(hs, key=hs.get)
            lines.append(
                f"| {seed} | {multiplier:.1f} | {j:.2f} | {hs[best]:.2f} ({best}) | "
                f"{j / hs[best]:.3f} | {hs['h-t12000']:.2f} | {j / hs['h-t12000']:.3f} |")
    lines.append("")
    (output / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(line for line in lines if line.startswith("K")))


if __name__ == "__main__":
    main()
