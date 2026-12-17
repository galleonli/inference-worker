"""Round 6 analysis: measured runs against predictions, and criteria Q1 to Q5.

Fixed before the runs. Goodput is SLO goodput: requests per second of the
window that succeeded with TTFT at most 2 s and TPOT at most 50 ms. An SLO
rate is the share of a group of requests that did so; a rejected request
did not. "Bypassed" are the requests sent straight to replica 0, "routed"
the rest. Every point has one run. least_pending at 50 ms is least_pending
with seq accounting and 50 ms polls.

- Q1: without bypass, in every window, (max - min) / min of the four
  strategies' goodput is at most 3%.
- Q2: with 20% bypass, least_pending at 50 ms has a bypassed SLO rate at
  least 10 percentage points above round_robin's in at least two windows.
- Q3: with 20% bypass, least_pending at 50 ms has goodput at least
  round_robin's in all three windows.
- Q4: with 20% bypass, least_pending at 50 ms has a bypassed SLO rate at
  least 5 percentage points above local_count's in at least two windows.
- Q5: per run, error = (predicted - measured) / measured goodput; the mean
  of |error| over all 30 runs is at most 5% and no |error| exceeds 10%.

Q1 to Q4 are also judged on the predictions alone. Runs whose p50 or p99
send lateness is over 5 ms are listed apart. Writes runs.csv (one row per
run), verdicts.md and tables.md.

Usage, from the repository root:
    PYTHONPATH=.:<this directory> python <this directory>/analyze6.py \\
        --runs <round>/runs --predictions <round>/predictions/predictions.csv \\
        --output-dir <round>/analysis
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from common6 import BYPASS, RATES, STRATEGIES, Run, runs, strategy_run

LATENESS_LIMIT_MS = 5


def measured_row(run: Run, summary: dict, predicted: dict) -> dict:
    counts = summary["status_counts"]
    goodput = summary["slo_goodput_per_second"]
    predicted_goodput = float(predicted["slo_goodput_per_second"])
    return {
        "name": run.name, "seed": run.seed, "strategy": run.strategy,
        "accounting": run.accounting, "poll_interval_ms": run.poll_interval_ms,
        "bypass": run.bypass,
        "goodput": goodput, "predicted_goodput": predicted_goodput,
        "goodput_error": (predicted_goodput - goodput) / goodput,
        "routed_slo_rate": summary["routed_slo_rate"],
        "predicted_routed_slo_rate": float(predicted["routed_slo_rate"]),
        "bypassed_slo_rate": summary["bypassed_slo_rate"],
        "predicted_bypassed_slo_rate": _optional(predicted["bypassed_slo_rate"]),
        "bypassed_request_count": summary["bypassed_request_count"],
        **{status: counts.get(status, 0)
           for status in ("success", "rejected", "timeout", "execution_failed")},
        "replica_request_counts": " ".join(map(str, summary["replica_request_counts"])),
        "replica_rejected_counts": " ".join(map(str, summary["replica_rejected_counts"])),
        "predicted_replica_request_counts": predicted["replica_request_counts"],
        "predicted_replica_rejected_counts": predicted["replica_rejected_counts"],
        "get_worker_state_calls": summary["get_worker_state_calls"],
        "get_worker_state_per_second": summary["get_worker_state_per_second"],
        "p50_get_worker_state_ms": summary["p50_get_worker_state_ms"],
        "p99_get_worker_state_ms": summary["p99_get_worker_state_ms"],
        "replica_poll_timeouts": " ".join(map(str, summary["replica_poll_timeouts"])),
        "p50_send_lateness_ms": summary["p50_send_lateness_ms"],
        "p99_send_lateness_ms": summary["p99_send_lateness_ms"],
    }


def _optional(text: str) -> float | None:
    return None if text == "" else float(text)


def verdicts(goodput: dict[str, float], bypassed_rate: dict[str, float | None]) -> list[tuple]:
    """Judge Q1 to Q4 from per-run goodput and bypassed SLO rate, keyed by run name.

    Returns (criterion, passed, what was found) for each.
    """
    windows = list(RATES)

    def name(seed, strategy, bypass):
        return strategy_run(seed, strategy, bypass).name

    spreads = {}
    for seed in windows:
        values = [goodput[name(seed, strategy, 0.0)] for strategy in STRATEGIES]
        spreads[seed] = (max(values) - min(values)) / min(values)
    q1 = all(spread <= 0.03 for spread in spreads.values())

    least = {seed: name(seed, "least_pending", BYPASS) for seed in windows}
    over_round_robin = {
        seed: bypassed_rate[least[seed]] - bypassed_rate[name(seed, "round_robin", BYPASS)]
        for seed in windows
    }
    q2 = sum(gap >= 0.10 for gap in over_round_robin.values()) >= 2
    goodput_gap = {
        seed: goodput[least[seed]] - goodput[name(seed, "round_robin", BYPASS)] for seed in windows
    }
    q3 = all(gap >= 0 for gap in goodput_gap.values())
    over_local_count = {
        seed: bypassed_rate[least[seed]] - bypassed_rate[name(seed, "local_count", BYPASS)]
        for seed in windows
    }
    q4 = sum(gap >= 0.05 for gap in over_local_count.values()) >= 2

    def per_window(values, form):
        return ", ".join(f"seed {seed} {form(value)}" for seed, value in values.items())

    return [
        ("Q1", q1, "(max - min) / min of the four strategies without bypass: "
         + per_window(spreads, lambda value: f"{value:.1%}")),
        ("Q2", q2, "bypassed SLO rate, least_pending at 50 ms minus round_robin: "
         + per_window(over_round_robin, lambda value: f"{value * 100:+.1f} pp")),
        ("Q3", q3, "goodput, least_pending at 50 ms minus round_robin: "
         + per_window(goodput_gap, lambda value: f"{value:+.2f} req/s")),
        ("Q4", q4, "bypassed SLO rate, least_pending at 50 ms minus local_count: "
         + per_window(over_local_count, lambda value: f"{value * 100:+.1f} pp")),
    ]


def q5(rows) -> tuple:
    errors = [row["goodput_error"] for row in rows]
    largest = max(rows, key=lambda row: abs(row["goodput_error"]))
    mean_error = mean(abs(error) for error in errors)
    passed = mean_error <= 0.05 and abs(largest["goodput_error"]) <= 0.10
    return ("Q5", passed, f"mean |goodput error| {mean_error:.1%} over {len(rows)} runs "
            f"(limit 5%); largest {largest['goodput_error']:+.1%} ({largest['name']}), limit 10%")


def _verdict_table(judged) -> list[str]:
    lines = ["| criterion | result | found |", "|---|---|---|"]
    for criterion, passed, found in judged:
        lines.append(f"| {criterion} | **{'pass' if passed else 'fail'}** | {found} |")
    return lines


def _rate(value) -> str:
    return "" if value is None else f"{value:.1%}"


def tables(rows) -> list[str]:
    lines = [
        "| run | goodput (predicted) | routed SLO rate (predicted) | bypassed SLO rate (predicted) "
        "| requests per replica | rejected per replica | GetWorkerState calls, per s, p50 / p99 ms "
        "| send lateness p50 / p99 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        polls = "none" if row["get_worker_state_calls"] == 0 else (
            f"{row['get_worker_state_calls']}, {row['get_worker_state_per_second']:.1f}/s, "
            f"{row['p50_get_worker_state_ms']:.2f} / {row['p99_get_worker_state_ms']:.2f}"
        )
        bypassed = "" if row["bypassed_slo_rate"] is None else (
            f"{_rate(row['bypassed_slo_rate'])} ({_rate(row['predicted_bypassed_slo_rate'])})"
        )
        lines.append(
            f"| {row['name']} | {row['goodput']:.2f} ({row['predicted_goodput']:.2f}) "
            f"| {_rate(row['routed_slo_rate'])} ({_rate(row['predicted_routed_slo_rate'])}) "
            f"| {bypassed} | {row['replica_request_counts']} | {row['replica_rejected_counts']} "
            f"| {polls} | {row['p50_send_lateness_ms']:.2f} / {row['p99_send_lateness_ms']:.2f} |"
        )
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.predictions.open(newline="") as file:
        predicted = {row["name"]: row for row in csv.DictReader(file)}
    rows = []
    for run in runs():
        report = json.loads((args.runs / f"{run.name}.json").read_text())
        if report["workload_sha256"] != predicted[run.name]["workload_sha256"]:
            raise SystemExit(f"{run.name}: workload differs from the predicted one")
        rows.append(measured_row(run, report["summary"], predicted[run.name]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    measured = verdicts(
        {row["name"]: row["goodput"] for row in rows},
        {row["name"]: row["bypassed_slo_rate"] for row in rows},
    ) + [q5(rows)]
    from_predictions = verdicts(
        {row["name"]: row["predicted_goodput"] for row in rows},
        {row["name"]: row["predicted_bypassed_slo_rate"] for row in rows},
    )
    late = [
        row for row in rows
        if max(row["p50_send_lateness_ms"], row["p99_send_lateness_ms"]) > LATENESS_LIMIT_MS
    ]
    lines = ["# Verdicts", "", "Measured:", "", *_verdict_table(measured), "",
             "Judged on the predictions alone:", "", *_verdict_table(from_predictions), "",
             f"Runs with p50 or p99 send lateness over {LATENESS_LIMIT_MS} ms:", ""]
    lines += [
        f"- {row['name']}: p50 {row['p50_send_lateness_ms']:.2f} ms, "
        f"p99 {row['p99_send_lateness_ms']:.2f} ms" for row in late
    ] or ["- none"]
    (args.output_dir / "verdicts.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "tables.md").write_text("\n".join(tables(rows)) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
