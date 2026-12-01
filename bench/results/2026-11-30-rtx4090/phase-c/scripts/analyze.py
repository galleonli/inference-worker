"""Summarize phase C CSVs into per-window tables (Markdown) and a goodput plot.

Usage: analyze.py <phase-c dir> <capacities.json> <output dir>

Every CSV in the phase-c directory is one configuration and window. Rows are
reported per window, never averaged across windows. Requests that missed their
deadline fall into three groups: rejected at admission (by the worker, or by
the engine with HTTP 503 in passthrough runs with an engine queue limit),
expired while queued in the worker (timeout), and started but aborted for a
late first token (execution_failed, less the engine's 503s, which also reach
the client as failed executions).
"""

import csv
import json
from pathlib import Path
import sys
from collections import defaultdict

FAMILIES = {"b": "b-r", "b2": "b2-t", "c": "c-q", "d": "d-w"}


def load(directory: Path):
    rows = []
    for path in sorted(directory.glob("*.csv")):
        # Partial runs and per-request timing files are not result rows.
        if path.name.endswith((".partial.csv", "-requests.csv")):
            continue
        tag, rest = path.stem.split("-", 1)
        name = rest.rsplit("-seed", 1)[0]
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                row["tag"], row["name"] = tag, name
                rows.append(row)
    return rows


def number(value):
    return float(value) if value not in ("", None) else None


def misses(row):
    engine_rejected = number(row["engine_admission_rejections"]) or 0
    rejected = number(row["rejected"]) + engine_rejected
    timeout = number(row["timeout"]) + number(row["expired_before_send"])
    late = number(row["execution_failed"]) - engine_rejected
    return rejected, timeout, late


def family(name):
    for short, prefix in FAMILIES.items():
        if name.startswith(prefix):
            return short
    return name


def main():
    directory, capacities_path, output_dir = (Path(arg) for arg in sys.argv[1:4])
    capacities = json.loads(capacities_path.read_text())
    rows = load(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    checks = []
    for row in rows:
        statuses = sum(number(row[s]) for s in (
            "success", "rejected", "execution_failed", "timeout", "expired_before_send",
            "transport_error", "invalid_response", "unknown"))
        if statuses != number(row["request_count"]):
            checks.append(f"status counts do not add up: {row['name']} seed {row['seed']}")
        if number(row["transport_error"]) or number(row.get("METADATA_CAPACITY") or 0):
            checks.append(f"transport errors or METADATA_CAPACITY: {row['name']} {row['seed']}")
        if number(row["execution_failed"]) < (number(row["engine_admission_rejections"]) or 0):
            checks.append(f"more engine 503s than failed executions: {row['name']} {row['seed']}")

    main_rows = [row for row in rows if row["tag"].startswith("main")]
    for seed in sorted({row["seed"] for row in main_rows}, key=int):
        capacity = capacities[seed]
        window = [row for row in main_rows if row["seed"] == seed]
        rates = sorted({number(row["rate_per_second"]) for row in window})
        lines.append(f"\n### Window seed {seed} (C = {capacity} req/s, "
                     f"{window[0]['request_count']} requests)\n")
        lines.append("SLO goodput (req/s); columns are arrival rates as multiples of C.\n")
        header = "| config | " + " | ".join(f"{r / capacity:.1f}C ({r:g})" for r in rates) + " |"
        lines += [header, "|---" * (len(rates) + 1) + "|"]
        by_name = defaultdict(dict)
        for row in window:
            by_name[row["name"]][number(row["rate_per_second"])] = row
        order = sorted(by_name, key=lambda n: (
            ["a0", "a", "b", "b2", "c", "d", "e", "f"].index(family(n)), n))
        for name in order:
            cells = []
            for rate in rates:
                row = by_name[name].get(rate)
                cells.append("" if row is None else f"{number(row['slo_goodput_per_second']):.2f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("\nBest variant per family at each rate:\n")
        lines += ["| family | " + " | ".join(f"{r / capacity:.1f}C" for r in rates) + " |",
                  "|---" * (len(rates) + 1) + "|"]
        for short in FAMILIES:
            cells = []
            for rate in rates:
                candidates = [(number(by_name[n][rate]["slo_goodput_per_second"]), n)
                              for n in by_name if family(n) == short and rate in by_name[n]]
                cells.append("" if not candidates else "%.2f (%s)" % max(candidates))
            lines.append(f"| {short} | " + " | ".join(cells) + " |")
        lines.append("\nMissed deadlines: rejected / expired in queue / aborted late = total; "
                     "then successes that missed the TPOT SLO, engine max waiting, engine "
                     "preemptions.\n")
        lines += ["| config | rate | rejected | expired | aborted late | total missed | "
                  "success over TPOT | engine max waiting | engine preemptions |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name in order:
            for rate in rates:
                row = by_name[name].get(rate)
                if row is None:
                    continue
                rejected, timeout, late = misses(row)
                over_tpot = number(row["success"]) - number(row["slo_met_count"])
                waiting = number(row["engine_max_waiting"])
                preemptions = number(row["engine_preemptions"])
                worker_config = not name.startswith(("a", "b"))
                waiting_flag = " **!**" if worker_config and waiting else ""
                preemption_flag = " **!**" if worker_config and preemptions else ""
                lines.append(
                    f"| {name} | {rate / capacity:.1f}C | {rejected:.0f} | {timeout:.0f} | "
                    f"{late:.0f} | {rejected + timeout + late:.0f} | {over_tpot:.0f} | "
                    f"{waiting:.0f}{waiting_flag} | {preemptions:.0f}{preemption_flag} |")

    repeats = defaultdict(list)
    for row in rows:
        key = (row["seed"], number(row["rate_per_second"]), row["name"])
        repeats[key].append(number(row["slo_goodput_per_second"]))
    repeated = {key: values for key, values in repeats.items() if len(values) > 1}
    if repeated:
        lines.append("\n### Repeats\n")
        lines += ["| window | rate | config | runs | goodput min | goodput max | range |",
                  "|---|---|---|---|---|---|---|"]
        for (seed, rate, name), values in sorted(repeated.items()):
            lines.append(f"| {seed} | {rate:g} | {name} | {len(values)} | {min(values):.2f} | "
                         f"{max(values):.2f} | {max(values) - min(values):.2f} |")

    lines.append("\n### Checks\n")
    lines += checks or ["All rows: no transport errors, no METADATA_CAPACITY rejections, "
                        "status counts add up to the request count."]
    (output_dir / "tables.md").write_text("\n".join(lines) + "\n")
    with (output_dir / "all_runs.csv").open("w", newline="") as file:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(file, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
