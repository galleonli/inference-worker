"""Summarize round 2 CSVs into per-window tables and the H1-H4 checks (Markdown).

Usage: analyze2.py <round2 dir> <capacities.json> <step_model.json> <B> <output dir>

Every CSV in the round2 directory is one configuration and window. Rows are
reported per window, never averaged across windows. The share of successes
over the TPOT SLO comes from each run's per-request timings. Rejected counts
the worker's rejections plus the engine's HTTP 503s (admission rejections),
which reach the client as failed executions; "aborted late" is the rest of
the failed executions.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics
import sys

TPOT_SLO_NS = 50_000_000
ORDER = ["a0", "b2-t5000", "g-B-half", "g-B", "g-B-double", "h", "i"]


def number(value):
    return float(value) if value not in ("", None) else None


def family(name):
    return "h" if name.startswith("h-t") else name


def load(directory: Path):
    rows = []
    for path in sorted(directory.glob("*.csv")):
        if path.name.endswith((".partial.csv", "-requests.csv")):
            continue
        tag, rest = path.stem.split("-", 1)
        name = rest.rsplit("-seed", 1)[0]
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                row["tag"], row["name"] = tag, name
                rate = number(row["rate_per_second"])
                timings = list(directory.glob(
                    f"{path.stem}.partial-rate{rate:g}-seed{row['seed']}-*-requests.csv"))
                successes = []
                if len(timings) == 1:
                    with timings[0].open(newline="") as timing_file:
                        successes = [r for r in csv.DictReader(timing_file)
                                     if r["status"] == "success" and r["tpot_ns"] not in ("", "None")]
                row["successes_with_tpot"] = len(successes)
                row["over_tpot"] = sum(float(r["tpot_ns"]) > TPOT_SLO_NS for r in successes)
                row["over_tpot_share"] = (row["over_tpot"] / len(successes)) if successes else None
                rows.append(row)
    return rows


def rejected(row):
    return number(row["rejected"]) + (number(row["engine_admission_rejections"]) or 0)


def aborted_late(row):
    return number(row["execution_failed"]) - (number(row["engine_admission_rejections"]) or 0)


def sort_key(name):
    return ORDER.index(family(name)), name


def main():
    directory, capacities_path, step_model_path, b, output_dir = sys.argv[1:6]
    directory, output_dir = Path(directory), Path(output_dir)
    capacities = json.loads(Path(capacities_path).read_text())
    step = json.loads(Path(step_model_path).read_text())
    b = int(b)
    rows = load(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    lines, checks = [], []
    for row in rows:
        statuses = sum(number(row[s]) for s in (
            "success", "rejected", "execution_failed", "timeout", "expired_before_send",
            "transport_error", "invalid_response", "unknown"))
        if statuses != number(row["request_count"]):
            checks.append(f"status counts do not add up: {row['tag']} {row['name']} {row['seed']}")
        if number(row["transport_error"]):
            checks.append(f"transport errors: {row['tag']} {row['name']} {row['seed']}")
        if row["over_tpot_share"] is None and number(row["success"]):
            checks.append(f"no request timings: {row['tag']} {row['name']} {row['seed']}")

    main_rows = [row for row in rows if row["tag"] == "main"]
    # (seed, rate) -> name -> row
    table = defaultdict(dict)
    for row in main_rows:
        table[(row["seed"], number(row["rate_per_second"]))][row["name"]] = row

    for seed in sorted({row["seed"] for row in main_rows}, key=int):
        capacity = capacities[seed]
        lines.append(f"\n### Window seed {seed} (C = {capacity} req/s, "
                     f"{next(r for r in main_rows if r['seed'] == seed)['request_count']} requests)\n")
        lines += [
            "| rate | config | SLO goodput | success | rejected | expired | aborted late | "
            "TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | over TPOT | engine max waiting | "
            "preemptions |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for rate in sorted(r for s, r in table if s == seed):
            for name in sorted(table[(seed, rate)], key=sort_key):
                row = table[(seed, rate)][name]
                share = row["over_tpot_share"]
                lines.append(
                    f"| {rate / capacity:.1f}C ({rate:g}) | {name} | "
                    f"{number(row['slo_goodput_per_second']):.2f} | {row['success']} | "
                    f"{rejected(row):.0f} | "
                    f"{number(row['timeout']) + number(row['expired_before_send']):.0f} | "
                    f"{aborted_late(row):.0f} | "
                    f"{number(row['p50_ttft_ms']) or 0:.0f} / {number(row['p99_ttft_ms']) or 0:.0f} | "
                    f"{number(row['p50_tpot_ms']) or 0:.1f} / {number(row['p99_tpot_ms']) or 0:.1f} | "
                    f"{row['over_tpot']} ({'' if share is None else f'{100 * share:.1f}%'}) | "
                    f"{number(row['engine_max_waiting']):.0f} | "
                    f"{number(row['engine_preemptions']):.0f} |")

    def goodput(seed, multiplier, name):
        rate = round(capacities[seed] * multiplier, 2)
        row = table.get((seed, rate), {}).get(name)
        return None if row is None else number(row["slo_goodput_per_second"])

    def best(seed, multiplier, names):
        candidates = [(goodput(seed, multiplier, n), n) for n in names
                      if goodput(seed, multiplier, n) is not None]
        return max(candidates) if candidates else (None, None)

    all_names = {row["name"] for row in main_rows}
    h_names = sorted(n for n in all_names if n.startswith("h-t"))
    b_star_names = ["g-B", "i", *h_names]
    lines.append("\n### H1-H4\n")
    for seed in ("24", "52"):
        rate = round(capacities[seed] * 1.2, 2)
        row = table.get((seed, rate), {}).get("g-B")
        if row is not None and row["over_tpot_share"] is not None:
            share = row["over_tpot_share"]
            lines.append(f"- H1 seed {seed} 1.2C: g-B over TPOT {100 * share:.1f}% of "
                         f"{row['successes_with_tpot']} successes -> "
                         f"{'pass' if share < 0.05 else 'fail'}")
    for seed in ("24", "52"):
        for multiplier, factor in ((1.2, 1.3), (1.5, 2.0)):
            base = goodput(seed, multiplier, "a0")
            top, top_name = best(seed, multiplier, b_star_names)
            if base is None or top is None:
                continue
            lines.append(f"- H2 seed {seed} {multiplier}C: best B* {top:.2f} ({top_name}) vs a0 "
                         f"{base:.2f}, ratio {top / base:.2f} (needs {factor}) -> "
                         f"{'pass' if top >= factor * base else 'fail'}")
    for (seed, rate), by_name in sorted(table.items(), key=lambda item: (int(item[0][0]), item[0][1])):
        if "i" not in by_name:
            continue
        top, top_name = best(seed, rate / capacities[seed], h_names)
        if top is None:
            continue
        mine = number(by_name["i"]["slo_goodput_per_second"])
        gap = abs(mine - top) / top
        lines.append(f"- H3 seed {seed} {rate / capacities[seed]:.1f}C: i {mine:.2f} vs best h "
                     f"{top:.2f} ({top_name}), gap {100 * gap:.1f}% -> "
                     f"{'pass' if gap <= 0.03 else 'fail'}")
    for multiplier in (1.0, 1.2):
        base, mine = goodput("21", multiplier, "a0"), goodput("21", multiplier, "g-B")
        if base is not None and mine is not None:
            lines.append(f"- H4 seed 21 {multiplier}C: g-B {mine:.2f} vs a0 {base:.2f}, "
                         f"ratio {mine / base:.3f} (needs >= 0.97) -> "
                         f"{'pass' if mine >= 0.97 * base else 'fail'}")
    mine = goodput("21", 1.5, "g-B")
    top, top_name = best("21", 1.5, b_star_names)
    if mine is not None:
        lines.append(f"- H4 seed 21 1.5C: g-B {mine:.2f}, best B* {top:.2f} ({top_name}); "
                     f"predicted 19-22")

    # The step model's longest step for each budget, against the measured TPOT.
    per_token = max(step["ns_per_decoding_sequence"], step["ns_per_prefill_token"])
    budgets = {"a0": 2048, "g-B-half": b // 2, "g-B": b, "g-B-double": 2 * b}
    lines.append("\n### Step model: longest step vs measured TPOT\n")
    lines.append(f"Longest step = step_base + max(per-token costs) x budget = "
                 f"{step['step_base_ns'] / 1e6:.2f} ms + {per_token / 1e6:.4f} ms x budget.\n")
    lines += ["| window | rate | config | budget | predicted longest step (ms) | "
              "measured TPOT p50 / p99 (ms) |", "|---|---|---|---|---|---|"]
    for (seed, rate), by_name in sorted(table.items(), key=lambda item: (int(item[0][0]), item[0][1])):
        for name, budget in budgets.items():
            row = by_name.get(name)
            if row is None:
                continue
            predicted = (step["step_base_ns"] + per_token * budget) / 1e6
            lines.append(f"| {seed} | {rate / capacities[seed]:.1f}C | {name} | {budget} | "
                         f"{predicted:.1f} | {number(row['p50_tpot_ms']) or 0:.1f} / "
                         f"{number(row['p99_tpot_ms']) or 0:.1f} |")

    repeats = defaultdict(list)
    for row in rows:
        repeats[(row["seed"], number(row["rate_per_second"]), row["name"])].append(
            number(row["slo_goodput_per_second"]))
    repeated = {key: values for key, values in repeats.items() if len(values) > 1}
    if repeated:
        lines.append("\n### Repeats\n")
        lines += ["| window | rate | config | runs | goodput min | goodput max | range |",
                  "|---|---|---|---|---|---|---|"]
        for (seed, rate, name), values in sorted(repeated.items()):
            lines.append(f"| {seed} | {rate:g} | {name} | {len(values)} | {min(values):.2f} | "
                         f"{max(values):.2f} | {max(values) - min(values):.2f} |")

    lines.append("\n### Checks\n")
    lines += checks or ["All rows: no transport errors, status counts add up to the request "
                        "count, every run with successes has request timings."]
    (output_dir / "tables.md").write_text("\n".join(lines) + "\n")
    with (output_dir / "all_runs.csv").open("w", newline="") as file:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(file, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
