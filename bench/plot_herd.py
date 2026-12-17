"""Draw the README's herding figure from two round 5b per-request CSVs.

Both runs are seed 52 at 1.2x with predicted_wait and 5 s polls. Left: the
router decided from the snapshot alone (accounting none). Right: it also
counted its own sends since the snapshot (accounting seq). Each panel has
one row per replica. Requests are taken in arrival order, the CSV's order,
in groups of 40, and each bar shows how many of a group went to that
replica, split into those that met both SLOs and those the worker rejected.
No request in either run had any other outcome. The shaded span is
request-1354 to request-2072, the longest stretch the run without
accounting sent to one replica.

Prints, for that span in each run, the requests per replica and the
rejections. matplotlib is imported only to draw, so the counting can be
tested without it.

Usage:
    python bench/plot_herd.py [--output docs/figures/herd.png]
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

RUNS = Path("bench/results/2026-12-15-4xrtx4090-round5b/runs")
PANELS = (
    ("seed52-x1.2-predicted_wait-none-poll5000", "Snapshots only"),
    ("seed52-x1.2-predicted_wait-seq-poll5000", "Snapshots plus the router's own sends"),
)
REPLICAS = 4
GROUP = 40
# request-1354 to request-2072, as a half-open range of request indices.
HERD = (1354, 2073)
ON_TIME = ("#2f78a8", "Met both SLOs")
REJECTED = ("#c8693a", "Rejected")
SHADE = "#e9ecef"


def read_run(name: str) -> list[tuple[int, str]]:
    """Return (replica, outcome) per request in arrival order: on_time, or else the status."""
    workload = json.loads((RUNS / f"{name}.json").read_text())["workload"]
    rows = []
    with (RUNS / f"{name}-requests.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            on_time = (
                row["status"] == "success"
                and int(row["ttft_ns"]) <= workload["ttft_slo_ns"]
                and (row["tpot_ns"] == "" or float(row["tpot_ns"]) <= workload["tpot_slo_ns"])
            )
            rows.append((int(row["replica"]), "on_time" if on_time else row["status"]))
    return rows


def grouped(rows: list[tuple[int, str]], replica: int, outcome: str) -> list[int]:
    """Count, per group of GROUP requests, those sent to replica with this outcome."""
    counts = [0] * ((len(rows) + GROUP - 1) // GROUP)
    for index, (chosen, result) in enumerate(rows):
        if chosen == replica and result == outcome:
            counts[index // GROUP] += 1
    return counts


def span_counts(rows: list[tuple[int, str]]) -> list[tuple[int, int]]:
    """Return (sent, rejected) per replica over the HERD span."""
    span = Counter(rows[index] for index in range(*HERD))
    return [
        (span[(replica, "on_time")] + span[(replica, "rejected")], span[(replica, "rejected")])
        for replica in range(REPLICAS)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/figures/herd.png"))
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        REPLICAS, 2, figsize=(10, 5.2), sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.18, "wspace": 0.06},
    )
    for column, (name, title) in enumerate(PANELS):
        rows = read_run(name)
        print(f"{name}, requests {HERD[0]} to {HERD[1] - 1}:")
        for replica, (sent, rejected) in enumerate(span_counts(rows)):
            print(f"  replica {replica}: {sent} sent, {rejected} rejected")
        starts = [group * GROUP for group in range((len(rows) + GROUP - 1) // GROUP)]
        for replica in range(REPLICAS):
            axis = axes[replica][column]
            axis.axvspan(HERD[0], HERD[1], color=SHADE, zorder=0, linewidth=0)
            on_time = grouped(rows, replica, "on_time")
            rejected = grouped(rows, replica, "rejected")
            axis.bar(starts, on_time, width=GROUP - 6, align="edge", color=ON_TIME[0], zorder=2)
            axis.bar(starts, rejected, width=GROUP - 6, align="edge", bottom=on_time,
                     color=REJECTED[0], zorder=2)
            axis.set_ylim(0, GROUP)
            axis.set_yticks([0, GROUP])
            axis.set_xlim(0, len(rows))
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
            axis.spines["left"].set_color("#9aa5b1")
            axis.spines["bottom"].set_color("#9aa5b1")
            axis.tick_params(colors="#4a5560", labelsize=8)
            if column == 0:
                axis.set_ylabel(f"replica {replica}", fontsize=9, color="#2b333b")
        axes[0][column].set_title(title, fontsize=10, color="#2b333b", loc="left")
        axes[-1][column].set_xlabel(
            f"request index in arrival order (bars are groups of {GROUP})",
            fontsize=9, color="#2b333b",
        )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color) for color, _ in (ON_TIME, REJECTED)
    ] + [plt.Rectangle((0, 0), 1, 1, color=SHADE)]
    labels = [ON_TIME[1], REJECTED[1], f"request-{HERD[0]} to request-{HERD[1] - 1}"]
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9,
                  bbox_to_anchor=(0.5, -0.02))
    figure.suptitle(
        "Four replicas, predicted_wait with load polled every 5 s (round 5b, seed 52, 1.2x)",
        fontsize=11, color="#2b333b", x=0.125, ha="left",
    )
    figure.subplots_adjust(bottom=0.17)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
