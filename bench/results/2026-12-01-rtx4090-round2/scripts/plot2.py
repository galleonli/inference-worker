"""Plot SLO goodput against arrival rate for round 2, one panel per window.

Usage: plot2.py <all_runs.csv> <capacities.json> <output.png>

The h family is drawn with its best queued-token limit at each rate; the
tables list every limit. The dotted diagonal is goodput equal to the arrival
rate, which no configuration can exceed.
"""

import csv
import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["a0", "b2-t5000", "g-B-half", "g-B", "g-B-double", "h (best T)", "i"]
# One color per family, so a family looks the same in every panel.
COLORS = dict(zip(ORDER, plt.get_cmap("tab10").colors))


def family(name):
    return "h (best T)" if name.startswith("h-t") else name


def main():
    runs_path, capacities_path, output = sys.argv[1:4]
    capacities = json.load(open(capacities_path))
    rows = [row for row in csv.DictReader(open(runs_path)) if row["tag"] == "main"]
    seeds = sorted({row["seed"] for row in rows}, key=int)
    figure, axes = plt.subplots(1, len(seeds), figsize=(5 * len(seeds), 4), squeeze=False)
    for axis, seed in zip(axes[0], seeds):
        best = defaultdict(dict)
        for row in rows:
            if row["seed"] != seed:
                continue
            rate = float(row["rate_per_second"])
            goodput = float(row["slo_goodput_per_second"])
            name = family(row["name"])
            best[name][rate] = max(goodput, best[name].get(rate, 0))
        for name in ORDER:
            if name in best:
                rates = sorted(best[name])
                axis.plot(rates, [best[name][r] for r in rates], marker="o", label=name,
                          color=COLORS[name])
        all_rates = sorted({float(row["rate_per_second"]) for row in rows if row["seed"] == seed})
        axis.plot(all_rates, all_rates, color="grey", linestyle=":", linewidth=1)
        axis.set_title(f"window seed {seed} (C = {capacities[seed]} req/s)")
        axis.set_xlabel("arrival rate (req/s)")
        axis.set_ylabel("SLO goodput (req/s)")
        axis.grid(alpha=0.3)
    handles = {}
    for axis in axes[0]:
        for line in axis.get_lines():
            if not line.get_label().startswith("_"):
                handles[line.get_label()] = line
    figure.legend([handles[name] for name in ORDER if name in handles],
                  [name for name in ORDER if name in handles],
                  loc="lower center", ncol=len(handles), fontsize=8)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(output, dpi=130)


if __name__ == "__main__":
    main()
