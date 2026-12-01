"""Plot SLO goodput against arrival rate, one panel per window.

Usage: plot.py <all_runs.csv> <capacities.json> <output.png>

Families with several variants (b, b2, c, d) are drawn with their best variant
at each rate; the tables list every variant.
"""

import csv
import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FAMILIES = {"b-r": "b", "b2-t": "b2", "c-q": "c", "d-w": "d"}


def family(name):
    for prefix, short in FAMILIES.items():
        if name.startswith(prefix):
            return short
    return name


def main():
    runs_path, capacities_path, output = sys.argv[1:4]
    capacities = json.load(open(capacities_path))
    rows = [row for row in csv.DictReader(open(runs_path)) if row["tag"].startswith("main")]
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
        for name in ["a0", "a", "b", "b2", "c", "d", "e", "f"]:
            if name in best:
                rates = sorted(best[name])
                axis.plot(rates, [best[name][r] for r in rates], marker="o", label=name)
        capacity = capacities[seed]
        axis.axvline(capacity, color="grey", linestyle=":", linewidth=1)
        axis.set_title(f"window seed {seed} (C = {capacity} req/s)")
        axis.set_xlabel("arrival rate (req/s)")
        axis.set_ylabel("SLO goodput (req/s)")
        axis.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=130)


if __name__ == "__main__":
    main()
