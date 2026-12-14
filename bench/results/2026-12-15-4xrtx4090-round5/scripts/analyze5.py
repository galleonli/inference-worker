"""Round 5 analysis: measured runs against predictions, and criteria R1 to R5.

Fixed before the runs. Goodput is SLO goodput (requests per second that met
both the 2 s TTFT and the 50 ms TPOT SLO). A point's goodput is the mean over
its runs: three runs for round_robin and predicted_wait at 1.5x (the first
run and two repeats), one run elsewhere. The baseline is predicted_wait with
seq accounting and 50 ms polls, at the same window and load.

- R1: at each (window, load), with seq and 50 ms polls, (max - min) / min of
  the four strategies' goodput is at most 3%.
- R2: with none at 1.2x, drop = (baseline - goodput) / baseline. 1 s polls:
  drop over 8% on at least two windows; 5 s polls: over 20% on at least two.
- R3: with seq at 1.2x, |goodput - baseline| / baseline is at most 3% for
  1 s and 5 s polls on every window.
- R4: at 1.2x with 1 s and 5 s polls, |time - seq| / min(time, seq) is at
  most 2% on every window.
- R5: per run, error = (predicted - measured) / measured goodput; the mean
  of |error| over all runs is at most 5% and no |error| exceeds 10%.

Runs whose p99 send lateness is over 5 ms are listed apart.
Writes runs.csv (one row per run) and verdicts.md.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from common5 import RATES, STRATEGIES, runs

LATENESS_LIMIT_MS = 5


def measured_row(run, summary, predicted) -> dict:
    counts = summary["status_counts"]
    goodput = summary["slo_goodput_per_second"]
    predicted_goodput = float(predicted["slo_goodput_per_second"])
    return {
        "name": run.name, "seed": run.seed, "load": run.load, "strategy": run.strategy,
        "accounting": run.accounting, "poll_interval_ms": run.poll_interval_ms,
        "repeat": run.repeat,
        "goodput": goodput, "predicted_goodput": predicted_goodput,
        "goodput_error": (predicted_goodput - goodput) / goodput,
        "slo_met_share": summary["slo_met_share"],
        "predicted_slo_met_share": float(predicted["slo_met_share"]),
        **{status: counts.get(status, 0)
           for status in ("success", "rejected", "timeout", "execution_failed")},
        "predicted_rejected": int(predicted["rejected"]),
        "imbalance": summary["prompt_token_imbalance"],
        "predicted_imbalance": float(predicted["prompt_token_imbalance"]),
        "replica_request_counts": " ".join(map(str, summary["replica_request_counts"])),
        "p50_decision_us": summary["p50_decision_us"],
        "p99_decision_us": summary["p99_decision_us"],
        "p50_send_lateness_ms": summary["p50_send_lateness_ms"],
        "p99_send_lateness_ms": summary["p99_send_lateness_ms"],
    }


def point(rows, seed, load, strategy, accounting, poll_interval_ms) -> float:
    """The mean goodput over a point's runs."""
    goodputs = [
        row["goodput"] for row in rows
        if (row["seed"], row["load"], row["strategy"], row["accounting"],
            row["poll_interval_ms"]) == (seed, load, strategy, accounting, poll_interval_ms)
    ]
    return mean(goodputs)


def verdicts(rows) -> list[str]:
    lines = ["| criterion | result | measured |", "|---|---|---|"]
    windows = list(RATES)

    spreads = []
    for seed in windows:
        for load in ("1.2", "1.5"):
            goodputs = [point(rows, seed, load, s, "seq", 50) for s in STRATEGIES]
            spreads.append((seed, load, (max(goodputs) - min(goodputs)) / min(goodputs)))
    lines.append(
        f"| R1 | {_verdict(all(spread <= 0.03 for *_, spread in spreads))} | "
        + ", ".join(f"seed {s} {l}x {spread:.1%}" for s, l, spread in spreads) + " |"
    )

    baseline = {seed: point(rows, seed, "1.2", "predicted_wait", "seq", 50) for seed in windows}
    drops = {
        poll: {seed: (baseline[seed] - point(rows, seed, "1.2", "predicted_wait", "none", poll))
               / baseline[seed] for seed in windows}
        for poll in (1_000, 5_000)
    }
    r2 = (sum(drop > 0.08 for drop in drops[1_000].values()) >= 2
          and sum(drop > 0.20 for drop in drops[5_000].values()) >= 2)
    lines.append(
        f"| R2 | {_verdict(r2)} | drop with none: "
        + "; ".join(f"{poll // 1000} s: " + ", ".join(
            f"seed {seed} {drop:.1%}" for seed, drop in drops[poll].items())
            for poll in drops) + " |"
    )

    offsets = [
        (poll, seed,
         abs(point(rows, seed, "1.2", "predicted_wait", "seq", poll) - baseline[seed])
         / baseline[seed])
        for poll in (1_000, 5_000) for seed in windows
    ]
    lines.append(
        f"| R3 | {_verdict(all(offset <= 0.03 for *_, offset in offsets))} | "
        + ", ".join(f"{p // 1000} s seed {s} {offset:.1%}" for p, s, offset in offsets) + " |"
    )

    gaps = []
    for poll in (1_000, 5_000):
        for seed in windows:
            time_goodput = point(rows, seed, "1.2", "predicted_wait", "time", poll)
            seq_goodput = point(rows, seed, "1.2", "predicted_wait", "seq", poll)
            gaps.append((poll, seed, abs(time_goodput - seq_goodput)
                         / min(time_goodput, seq_goodput)))
    lines.append(
        f"| R4 | {_verdict(all(gap <= 0.02 for *_, gap in gaps))} | "
        + ", ".join(f"{p // 1000} s seed {s} {gap:.1%}" for p, s, gap in gaps) + " |"
    )

    errors = [abs(row["goodput_error"]) for row in rows]
    worst = max(rows, key=lambda row: abs(row["goodput_error"]))
    lines.append(
        f"| R5 | {_verdict(mean(errors) <= 0.05 and max(errors) <= 0.10)} | "
        f"mean \\|error\\| {mean(errors):.1%} over {len(rows)} runs, largest "
        f"{worst['goodput_error']:+.1%} ({worst['name']}) |"
    )
    return lines


def _verdict(passed: bool) -> str:
    return "**pass**" if passed else "**fail**"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.predictions.open(newline="") as file:
        predicted = {row["name"]: row for row in csv.DictReader(file)}
    rows = []
    for run in runs():
        report = json.loads((args.runs_dir / f"{run.name}.json").read_text())
        if report["workload_sha256"] != predicted[run.name]["workload_sha256"]:
            raise ValueError(f"{run.name} ran a different workload than was predicted")
        rows.append(measured_row(run, report["summary"], predicted[run.name]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    late = [row for row in rows if row["p99_send_lateness_ms"] > LATENESS_LIMIT_MS]
    lines = ["# Verdicts", "", *verdicts(rows), "",
             f"Runs with p99 send lateness over {LATENESS_LIMIT_MS} ms: "
             + (", ".join(f"{row['name']} ({row['p99_send_lateness_ms']:.1f} ms)" for row in late)
                or "none") + "."]
    (args.output_dir / "verdicts.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
