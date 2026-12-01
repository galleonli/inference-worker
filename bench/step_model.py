"""Measure the engine step model and the token budget per step on a running engine.

Run it against vllm serve started with its default flags. Two measurements
are taken straight through the engine executor:

- Decode: for each count N in --decode-counts, N requests start together,
  each with --decode-prompt-tokens prompt tokens and --decode-output-tokens
  output tokens. Once their short prompts are prefilled, every step decodes
  one token for each of the N requests, so the gap between two tokens is the
  duration of a step with N decoding sequences. The median TPOT of the N
  requests is fitted by least squares: TPOT = step_base + c * N.
- Prefill: one request at a time, for each prompt length L in
  --prefill-lengths, with 2 output tokens, --prefill-repeats times each. A
  lone request's first token comes from a step that prefills its whole
  prompt, so the slope of the median TTFT, TTFT = d + b * L, is the cost of
  one prompt token. Only b is kept: d also includes the request's way into
  and out of the engine.

The token budget per step is how many tokens, each costing at most
max(b, c), fit in 90% of the TPOT SLO after the step's base time:
tokens_per_step = floor((0.9 * TPOT SLO - step_base) / max(b, c)).
step_model.json holds the three parameters, the budget, and both fits' points
and errors.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics

from bench.calibrate import run_one
from src.worker.engine import VllmExecutor


def run_all(executor: VllmExecutor, requests: list[tuple[int, int]]) -> list[dict]:
    """Send every (prompt_tokens, output_tokens) request at once and return their rows.

    Raises SystemExit if the engine failed any of them, because the medians
    would then come from fewer requests than were meant to share the steps.
    """
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        rows = list(pool.map(lambda pair: run_one(executor, *pair), requests))
    failed = [row["error"] for row in rows if row["error"]]
    if failed:
        raise SystemExit(f"{len(failed)} requests failed, first: {failed[0]}")
    return rows


def median_tpot_ns(
    executor: VllmExecutor, count: int, prompt_tokens: int, output_tokens: int,
) -> float:
    """Return the median TPOT of count requests decoding together."""
    rows = run_all(executor, [(prompt_tokens, output_tokens)] * count)
    return statistics.median(row["decode_ns"] / (output_tokens - 1) for row in rows)


def median_ttft_ns(executor: VllmExecutor, prompt_tokens: int, repeats: int) -> float:
    """Return the median TTFT of repeats lone requests with this many prompt tokens."""
    rows = [run_all(executor, [(prompt_tokens, 2)])[0] for _ in range(repeats)]
    return statistics.median(row["ttft_ns"] for row in rows)


def fit_line(xs: list[int], ys: list[float]) -> dict:
    """Fit y = intercept + slope * x by least squares and return it with each point's error.

    A point's error is (predicted - measured) / measured, so a negative error
    means the line underestimates that point.
    """
    slope, intercept = statistics.linear_regression(xs, ys)
    points = []
    for x, y in zip(xs, ys):
        predicted = intercept + slope * x
        points.append({"x": x, "measured_ns": y, "predicted_ns": predicted,
                       "error": (predicted - y) / y})
    return {
        "slope_ns": slope, "intercept_ns": intercept, "points": points,
        "mape": statistics.fmean(abs(point["error"]) for point in points),
    }


def tokens_per_step(step_base_ns: float, ns_per_token: float, tpot_slo_ms: float) -> int:
    """Return how many tokens at ns_per_token fit in 90% of the TPOT SLO after the base time."""
    return math.floor((0.9 * tpot_slo_ms * 1_000_000 - step_base_ns) / ns_per_token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="step_model.json")
    parser.add_argument("--engine-url", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--decode-counts", nargs="+", type=int,
                        default=[1, 16, 32, 64, 128, 192, 256])
    parser.add_argument("--decode-prompt-tokens", type=int, default=8)
    parser.add_argument("--decode-output-tokens", type=int, default=300)
    parser.add_argument("--prefill-lengths", nargs="+", type=int,
                        default=[128, 256, 512, 1024, 1536, 2000])
    parser.add_argument("--prefill-repeats", type=int, default=5)
    parser.add_argument("--tpot-slo-ms", type=float, default=50)
    args = parser.parse_args()
    if min(args.decode_counts + args.prefill_lengths) < 1 or args.prefill_repeats < 1:
        parser.error("counts, lengths and repeats must be positive")
    if len(set(args.decode_counts)) < 2 or len(set(args.prefill_lengths)) < 2:
        parser.error("each fit needs at least two distinct points")
    if args.decode_prompt_tokens < 1 or args.decode_output_tokens < 2:
        parser.error("decode requests need a prompt and at least two output tokens")

    executor = VllmExecutor(args.engine_url, args.model)
    tpots = []
    for count in args.decode_counts:
        tpots.append(median_tpot_ns(
            executor, count, args.decode_prompt_tokens, args.decode_output_tokens,
        ))
        print(f"decode N={count}: median TPOT {tpots[-1] / 1e6:.2f} ms", flush=True)
    ttfts = []
    for length in args.prefill_lengths:
        ttfts.append(median_ttft_ns(executor, length, args.prefill_repeats))
        print(f"prefill L={length}: median TTFT {ttfts[-1] / 1e6:.2f} ms", flush=True)

    decode = fit_line(args.decode_counts, tpots)
    prefill = fit_line(args.prefill_lengths, ttfts)
    model = {
        "step_base_ns": decode["intercept_ns"],
        "ns_per_decoding_sequence": decode["slope_ns"],
        "ns_per_prefill_token": prefill["slope_ns"],
        "tokens_per_step": tokens_per_step(
            decode["intercept_ns"], max(decode["slope_ns"], prefill["slope_ns"]),
            args.tpot_slo_ms,
        ),
        "tpot_slo_ms": args.tpot_slo_ms,
        "decode_fit": {
            "x_is": "decoding_count", "prompt_tokens": args.decode_prompt_tokens,
            "output_tokens": args.decode_output_tokens, **decode,
        },
        "prefill_fit": {
            "x_is": "prompt_tokens", "output_tokens": 2, "repeats": args.prefill_repeats,
            **prefill,
        },
    }
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in model.items() if not key.endswith("_fit")}))


if __name__ == "__main__":
    main()
