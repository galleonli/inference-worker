"""Write analysis/tables.md from analysis/runs.csv: the tables in the round 5 README.

Goodput is SLO goodput in req/s; a point with repeats shows the mean, then
each run. SLO share and imbalance are means over a point's runs. Send
lateness p99 over 5 ms is in bold.
"""

import csv
from pathlib import Path
from statistics import mean

from common5 import RATES, STRATEGIES

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"


def matching(rows, seed, load, strategy, accounting, poll_interval_ms):
    key = (str(seed), load, strategy, accounting, str(poll_interval_ms))
    return [r for r in rows if (r["seed"], r["load"], r["strategy"], r["accounting"],
                                r["poll_interval_ms"]) == key]


def strategy_table(rows):
    lines = ["| window | load | " + " | ".join(STRATEGIES) + " | spread |",
             "|---|---|---|---|---|---|---|"]
    for seed in RATES:
        for load in ("1.2", "1.5"):
            cells, goodputs = [], []
            for strategy in STRATEGIES:
                runs = matching(rows, seed, load, strategy, "seq", 50)
                goodput = mean(float(r["goodput"]) for r in runs)
                goodputs.append(goodput)
                cell = f"{goodput:.2f}"
                if len(runs) > 1:
                    cell += " (" + ", ".join(f"{float(r['goodput']):.2f}" for r in runs) + ")"
                cell += (f" [{mean(float(r['slo_met_share']) for r in runs):.1%},"
                         f" imb {mean(float(r['imbalance']) for r in runs):.2f}]")
                cells.append(cell)
            spread = (max(goodputs) - min(goodputs)) / min(goodputs)
            lines.append(f"| {seed} | {load}x | " + " | ".join(cells) + f" | {spread:.1%} |")
    return lines


def staleness_table(rows):
    lines = ["| window | baseline (50 ms, seq) | poll | none | time | seq |",
             "|---|---|---|---|---|---|"]
    for seed in RATES:
        baseline = float(matching(rows, seed, "1.2", "predicted_wait", "seq", 50)[0]["goodput"])
        for poll in (1_000, 5_000):
            cells = []
            for accounting in ("none", "time", "seq"):
                run = matching(rows, seed, "1.2", "predicted_wait", accounting, poll)[0]
                goodput = float(run["goodput"])
                cells.append(f"{goodput:.2f} ({(goodput - baseline) / baseline:+.1%};"
                             f" rej {run['rejected']}, imb {float(run['imbalance']):.2f})")
            lines.append(f"| {seed} | {baseline:.2f} | {poll // 1000} s | " + " | ".join(cells) + " |")
    return lines


def run_table(rows):
    lines = ["| run | goodput meas / pred | error | SLO share meas / pred | rejected meas / pred"
             " | timeout | execution_failed | imbalance meas / pred | decision p50 / p99 µs"
             " | send lateness p50 / p99 ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        late = float(r["p99_send_lateness_ms"])
        late_cell = f"**{late:.1f}**" if late > 5 else f"{late:.2f}"
        lines.append(
            f"| {r['name']} | {float(r['goodput']):.2f} / {float(r['predicted_goodput']):.2f}"
            f" | {float(r['goodput_error']):+.1%}"
            f" | {float(r['slo_met_share']):.1%} / {float(r['predicted_slo_met_share']):.1%}"
            f" | {r['rejected']} / {r['predicted_rejected']} | {r['timeout']}"
            f" | {r['execution_failed']}"
            f" | {float(r['imbalance']):.3f} / {float(r['predicted_imbalance']):.3f}"
            f" | {float(r['p50_decision_us']):.1f} / {float(r['p99_decision_us']):.1f}"
            f" | {float(r['p50_send_lateness_ms']):.2f} / {late_cell} |"
        )
    return lines


def main():
    with (ANALYSIS / "runs.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    sections = [
        ("Routing strategies, seq accounting, 50 ms polls", strategy_table(rows)),
        ("Stale views, predicted_wait at 1.2x", staleness_table(rows)),
        ("Every run", run_table(rows)),
    ]
    text = "\n\n".join(f"## {title}\n\n" + "\n".join(lines) for title, lines in sections)
    (ANALYSIS / "tables.md").write_text("# Round 5 tables\n\n" + text + "\n")


if __name__ == "__main__":
    main()
