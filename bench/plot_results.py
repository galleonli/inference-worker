"""Draw the README's results figure from two committed result tables.

Left: round 3, one RTX 4090 at 1.5C. SLO goodput on the three trace windows
for the default engine (a0), the engine with its per-step token budget set
to B* (g-B), and that engine behind the calibrated token-budget worker (j).
Seed 21's j point is the mean of its three runs, as in round 3's README.

Right: round 5b, four replicas at 1.2x, router strategy predicted_wait.
SLO goodput with 50 ms polls and seq accounting (the baseline), and with
5 s polls under each accounting mode. Its windows are 2400 s long, taken by
the same three seeds; round 3's were 600 s, so the segments differ between
the panels.

Prints every plotted value and, for the left panel, j over a0 per window.

Usage:
    python bench/plot_results.py [--output docs/figures/results.png]
"""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROUND3 = Path("bench/results/2026-12-01-rtx4090-round3/analysis/all_runs.csv")
ROUND5B = Path("bench/results/2026-12-15-4xrtx4090-round5b/analysis/runs.csv")
SEEDS = ("21", "24", "52")

ROUND3_BARS = (
    ("a0", "Default engine", "#b8c4ce"),
    ("g-B", "Per-step token budget", "#8fb3c9"),
    ("j", "Budget + admission control", "#4f7f9e"),
)
ROUND5B_BARS = (
    ("baseline", "Polled every 50 ms", "#b8c4ce"),
    ("none", "Every 5 s, own sends not counted", "#e3b6a4"),
    ("time", "Every 5 s, own sends counted (by time)", "#9cc2a5"),
    ("seq", "Every 5 s, own sends counted (by sequence)", "#5f9470"),
)


def round3_goodput() -> dict[tuple[str, str], float]:
    """(config, seed) -> SLO goodput at 1.5C, averaged over the point's runs."""
    runs: dict[tuple[str, str], list[float]] = {}
    with ROUND3.open() as f:
        for row in csv.DictReader(f):
            if row["multiplier"] == "1.5" and row["name"] in ("a0", "g-B", "j"):
                key = (row["name"], row["seed"])
                runs.setdefault(key, []).append(float(row["slo_goodput_per_second"]))
    return {key: mean(values) for key, values in runs.items()}


def round5b_goodput() -> dict[tuple[str, str], float]:
    """(bar, seed) -> SLO goodput of predicted_wait at 1.2x."""
    goodput = {}
    with ROUND5B.open() as f:
        for row in csv.DictReader(f):
            if row["strategy"] != "predicted_wait" or row["load"] != "1.2":
                continue
            if row["poll_interval_ms"] == "50" and row["accounting"] == "seq":
                goodput[("baseline", row["seed"])] = float(row["goodput"])
            elif row["poll_interval_ms"] == "5000":
                goodput[(row["accounting"], row["seed"])] = float(row["goodput"])
    return goodput


def draw_bars(axis, goodput, bars, title, segment_minutes) -> None:
    width = 0.8 / len(bars)
    for index, (key, label, color) in enumerate(bars):
        positions = [w + (index - (len(bars) - 1) / 2) * width for w in range(len(SEEDS))]
        values = [goodput[(key, seed)] for seed in SEEDS]
        drawn = axis.bar(positions, values, width * 0.92, label=label, color=color)
        axis.bar_label(drawn, fmt="%.1f", fontsize=7.5, padding=2, color="#444444")
    labels = [f"Trace segment {n}\n({segment_minutes} min)" for n in range(1, len(SEEDS) + 1)]
    axis.set_xticks(range(len(SEEDS)), labels)
    axis.set_ylabel("Requests per second that met both SLOs")
    axis.set_title(title, fontsize=10.5, loc="left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, fontsize=8, loc="upper left")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("docs/figures/results.png"))
    args = parser.parse_args()

    left = round3_goodput()
    right = round5b_goodput()

    print("One RTX 4090 at 1.5C, SLO goodput (req/s):")
    for config, label, _ in ROUND3_BARS:
        print(f"  {label}: " + ", ".join(f"{left[(config, seed)]:.2f}" for seed in SEEDS))
    print("  Budget + admission over default engine: "
          + ", ".join(f"{left[('j', seed)] / left[('a0', seed)]:.2f}x" for seed in SEEDS))
    print("Four replicas at 1.2x, predicted_wait, SLO goodput (req/s):")
    for key, label, _ in ROUND5B_BARS:
        print(f"  {label}: " + ", ".join(f"{right[(key, seed)]:.2f}" for seed in SEEDS))

    figure, (axis_left, axis_right) = plt.subplots(1, 2, figsize=(12, 4.6))
    draw_bars(axis_left, left, ROUND3_BARS,
              "One GPU, arrivals at 1.5x the reference rate", 10)
    draw_bars(axis_right, right, ROUND5B_BARS,
              "Four GPUs behind a router, 1.2x the reference rate", 40)
    axis_left.set_ylim(0, max(left.values()) * 1.3)
    axis_right.set_ylim(0, max(right.values()) * 1.45)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
