"""Calibrate the llm-v1 latency model and the slot count against a running engine.

The calibration requests come from one BurstGPT window: its served requests,
without the failed ones, with token counts clamped as the llm-v1 workload
builder clamps them. One set of about --measured-requests of them, spanning
the window's whole range of prompt and output lengths, is measured at every
concurrency level, so the levels differ only in concurrency. For each level
the script keeps that many requests in flight (a closed loop), straight
through the engine executor, with other window requests as fillers before and
after the measured set, and records each measured request's TTFT from
sending, its TPOT, and its token counts.

slots is the largest level whose p99 TPOT is at most the TPOT SLO. The
latency model is fitted by least squares to the measured requests at that
level: TTFT = a * prompt_tokens + b, and the time from the first to the last
token = c * (output_tokens - 1). The model file also records each level's own
fit, the fit errors, and the median output length of the window's served
requests, which DeadlineAware can use as its assumed output length.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path
import random
import statistics
from threading import Event, Lock, Thread
from time import monotonic_ns
import uuid

from bench.synthetic.compare_policies import pick_start_s
from bench.synthetic.replay import nearest_rank
from bench.trace.burstgpt import (
    engine_token_counts, read_trace, select_window, served_requests,
)
from src.worker.engine import EngineError, VllmExecutor
from src.worker.llm import LlmResult
from src.worker.state import Attempt, ExecutionLimits


def window_token_counts(trace_path: Path, seed: int, duration_s: float, max_model_len: int):
    """Return the token counts of the window's served requests, clamped for the engine."""
    trace = read_trace(trace_path)
    window = select_window(trace, pick_start_s(trace, duration_s, seed), duration_s)
    counts = [engine_token_counts(request, max_model_len) for request in served_requests(window)]
    if not counts:
        raise ValueError("the calibration window has no served requests")
    return counts


def measured_set(counts: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
    """Return about size requests that span the window's prompt and output lengths.

    Half are evenly spaced by rank in prompt length and half by rank in output
    length, each half including both extremes, so the set covers the whole
    range of both. A request picked by both halves appears once. The set is in
    a fixed shuffled order, so long requests do not run back to back.
    """
    half = max(2, size // 2)
    chosen = set()
    for key in (0, 1):
        order = sorted(range(len(counts)), key=lambda index: counts[index][key])
        for step in range(half):
            chosen.add(order[round(step * (len(order) - 1) / (half - 1))])
    pairs = [counts[index] for index in sorted(chosen)]
    random.Random(0).shuffle(pairs)
    return pairs


def run_one(executor: VllmExecutor, prompt_tokens: int, output_tokens: int) -> dict:
    """Send one request straight to the engine and return what was measured."""
    payload = json.dumps({"prompt_tokens": prompt_tokens, "output_tokens": output_tokens})
    attempt = Attempt("calibration", str(uuid.uuid4()), "calibration", "llm-v1",
                      payload.encode(), 0)
    row = {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens}
    try:
        measured = LlmResult.decode(executor(attempt, ExecutionLimits(None, Event())))
    except EngineError as error:
        return {**row, "error": str(error)}
    return {
        **row, "error": "", "ttft_ns": measured.first_token_ns,
        "decode_ns": measured.last_token_ns - measured.first_token_ns,
        "output_tokens_received": measured.output_tokens,
    }


def run_level(executor, measured, fillers, level: int) -> list[dict]:
    """Run the measured requests with level requests in flight and return their rows.

    level filler requests start first, and every thread that finds no
    measured request left runs fillers until the last measured request ends,
    so each measured request runs with the engine at this concurrency from
    start to finish. Fillers are not measured.
    """
    filler_pairs = itertools.cycle(fillers)
    jobs = iter(
        [(False, pair) for pair in itertools.islice(filler_pairs, level)]
        + [(True, pair) for pair in measured]
    )
    lock = Lock()
    rows = []

    def work():
        while True:
            with lock:
                is_measured, pair = next(jobs, (False, None))
                if pair is None:
                    if len(rows) == len(measured):
                        return
                    pair = next(filler_pairs)
            row = run_one(executor, *pair)
            if is_measured:
                with lock:
                    rows.append({**row, "concurrency": level})

    threads = [Thread(target=work, name=f"calibrate-{index}") for index in range(level)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return rows


def fit(rows: list[dict]) -> dict:
    """Fit TTFT = a * prompt + b and decode = c * (output - 1) by least squares.

    Returns the parameters and the mean absolute percentage error of the
    predicted TTFT and of the predicted time to the last token.
    """
    prompts = [row["prompt_tokens"] for row in rows]
    ttfts = [row["ttft_ns"] for row in rows]
    a, b = statistics.linear_regression(prompts, ttfts)
    gaps = [row["output_tokens"] - 1 for row in rows]
    decodes = [row["decode_ns"] for row in rows]
    c = sum(g * d for g, d in zip(gaps, decodes)) / max(1, sum(g * g for g in gaps))
    ttft_errors = [abs(a * p + b - t) / t for p, t in zip(prompts, ttfts)]
    slot_errors = [
        abs(a * p + b + c * g - (t + d)) / (t + d)
        for p, g, t, d in zip(prompts, gaps, ttfts, decodes)
    ]
    return {
        "prefill_ns_per_prompt_token": a, "prefill_base_ns": b, "ns_per_output_token": c,
        "ttft_mape": statistics.fmean(ttft_errors),
        "slot_time_mape": statistics.fmean(slot_errors),
    }


def summarize_level(level: int, rows: list[dict]) -> dict:
    ok = [row for row in rows if not row["error"]]
    ttfts_ms = sorted(row["ttft_ns"] / 1e6 for row in ok)
    tpots_ms = sorted(
        row["decode_ns"] / (row["output_tokens"] - 1) / 1e6 for row in ok
        if row["output_tokens"] > 1
    )
    return {
        "concurrency": level, "measured": len(rows), "errors": len(rows) - len(ok),
        "output_token_mismatches": sum(
            row["output_tokens_received"] != row["output_tokens"] for row in ok
        ),
        "p50_ttft_ms": nearest_rank(ttfts_ms, 0.5), "p99_ttft_ms": nearest_rank(ttfts_ms, 0.99),
        "p50_tpot_ms": nearest_rank(tpots_ms, 0.5), "p99_tpot_ms": nearest_rank(tpots_ms, 0.99),
        "fit": fit(ok),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--engine-url", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 8, 16, 32, 64])
    parser.add_argument("--seed", type=int, default=0, help="picks the calibration window")
    parser.add_argument("--duration-s", type=float, default=600)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--tpot-slo-ms", type=float, default=50)
    parser.add_argument(
        "--measured-requests", type=int, default=100,
        help="about this many requests, measured at every level",
    )
    args = parser.parse_args()
    if min(args.levels) < 1 or args.measured_requests < 4:
        parser.error("levels must be positive and --measured-requests at least 4")

    counts = window_token_counts(args.trace, args.seed, args.duration_s, args.max_model_len)
    measured = measured_set(counts, args.measured_requests)
    fillers = counts[:]
    random.Random(1).shuffle(fillers)
    executor = VllmExecutor(args.engine_url, args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows, levels = [], []
    for level in sorted(args.levels):
        rows = run_level(executor, measured, fillers, level)
        all_rows += rows
        levels.append(summarize_level(level, rows))
        print(json.dumps({key: value for key, value in levels[-1].items() if key != "fit"}))

    within_slo = [s for s in levels if s["p99_tpot_ms"] is not None
                  and s["p99_tpot_ms"] <= args.tpot_slo_ms]
    if not within_slo:
        raise SystemExit("no level kept p99 TPOT within the SLO")
    chosen = within_slo[-1]
    model = {
        **chosen["fit"],
        "slots": chosen["concurrency"],
        "median_output_tokens": statistics.median(output for _, output in counts),
        "calibration": {
            "trace": args.trace.name, "seed": args.seed, "duration_s": args.duration_s,
            "window_requests": len(counts), "measured_requests": len(measured),
            "max_model_len": args.max_model_len,
            "tpot_slo_ms": args.tpot_slo_ms, "levels": levels,
        },
    }
    (args.output_dir / "latency_model.json").write_text(
        json.dumps(model, indent=2) + "\n", encoding="utf-8",
    )
    with (args.output_dir / "calibration_requests.csv").open("w", newline="") as file:
        fields = ["concurrency", "prompt_tokens", "output_tokens", "output_tokens_received",
                  "ttft_ns", "decode_ns", "error"]
        writer = csv.DictWriter(file, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"slots={model['slots']} fit={json.dumps(chosen['fit'])}")


if __name__ == "__main__":
    main()
