"""Turn one time window of a BurstGPT trace into a workload for the replay client.

BurstGPT (https://github.com/HPMLL/BurstGPT) records LLM requests with their
submission time and token counts, in time order. This keeps the arrival pattern
of one window and rescales it to a target request rate by multiplying every
timestamp by one factor, which is the RPS scaling the BurstGPT paper uses.

For synthetic-v1 the token counts become synthetic work through two per-token
costs, which are placeholders. For llm-v1 they are sent to a real engine,
and each request's deadline is its first-token deadline, arrival plus the TTFT
SLO.
"""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path


# The synthetic executor rejects longer work.
MAX_WORK_NS = 5_000_000_000
# The worker accepts first-token budgets up to this long.
MAX_BUDGET_MS = 60_000


@dataclass(frozen=True)
class TraceRequest:
    """One BurstGPT row: submission time in seconds and token counts."""
    timestamp_s: float
    prompt_tokens: int
    output_tokens: int


def read_trace(path: Path) -> list[TraceRequest]:
    """Read the Timestamp, Request tokens, and Response tokens columns.

    Raises KeyError for a missing column and ValueError for a malformed number.
    """
    with path.open(newline="", encoding="utf-8") as file:
        return [
            TraceRequest(
                float(row["Timestamp"]), int(row["Request tokens"]),
                int(row["Response tokens"]),
            )
            for row in csv.DictReader(file)
        ]


def select_window(
    trace: list[TraceRequest], start_s: float, duration_s: float,
) -> list[TraceRequest]:
    """Return the requests submitted in [start_s, start_s + duration_s)."""
    end_s = start_s + duration_s
    return [request for request in trace if start_s <= request.timestamp_s < end_s]


def estimate_work_ns(
    request: TraceRequest, ns_per_prompt_token: int, ns_per_output_token: int,
) -> int:
    """Convert token counts into synthetic work. The result may exceed MAX_WORK_NS."""
    return (
        request.prompt_tokens * ns_per_prompt_token
        + request.output_tokens * ns_per_output_token
    )


def scale_arrivals(
    window: list[TraceRequest], start_s: float, duration_s: float, rate_per_second: float,
) -> tuple[int, list[int]]:
    """Return window_ns and each request's arrival in [0, window_ns).

    The window [start_s, start_s + duration_s) is mapped linearly onto
    [0, window_ns), with window_ns chosen so the window's requests arrive at
    rate_per_second on average. Raises ValueError for an empty window.
    """
    if not window:
        raise ValueError("the trace has no requests in the selected window")
    window_ns = math.ceil(len(window) / rate_per_second * 1_000_000_000)
    arrivals_ns = [
        int((request.timestamp_s - start_s) / duration_s * window_ns) for request in window
    ]
    return window_ns, arrivals_ns


def build_workload(
    window: list[TraceRequest], *, start_s: float, duration_s: float,
    rate_per_second: float, ns_per_prompt_token: int, ns_per_output_token: int,
    timeout_ms: int,
) -> dict:
    """Return a synthetic-v1 workload with arrivals from the window.

    Arrivals come from scale_arrivals, so the shape of the bursts is kept.
    Work above MAX_WORK_NS is capped and counted in capped_work_count. Raises
    ValueError for an empty window.
    """
    window_ns, arrivals_ns = scale_arrivals(window, start_s, duration_s, rate_per_second)
    timeout_ns = timeout_ms * 1_000_000
    requests = []
    capped_work_count = 0
    for index, (request, arrival_ns) in enumerate(zip(window, arrivals_ns)):
        work_ns = estimate_work_ns(request, ns_per_prompt_token, ns_per_output_token)
        if work_ns > MAX_WORK_NS:
            work_ns = MAX_WORK_NS
            capped_work_count += 1
        requests.append({
            "request_id": f"request-{index}",
            "arrival_ns": arrival_ns,
            "estimated_work_ns": work_ns,
            "deadline_ns": arrival_ns + timeout_ns,
            "prompt_tokens": request.prompt_tokens,
            "output_tokens": request.output_tokens,
        })

    return {
        "artifact_id": "synthetic-v1",
        "source": "BurstGPT",
        "trace_start_s": start_s,
        "trace_duration_s": duration_s,
        "rate_per_second": rate_per_second,
        "count": len(requests),
        "window_ns": window_ns,
        "ns_per_prompt_token": ns_per_prompt_token,
        "ns_per_output_token": ns_per_output_token,
        "capped_work_count": capped_work_count,
        "timeout_ns": timeout_ns,
        "requests": requests,
    }


def served_requests(window: list[TraceRequest]) -> list[TraceRequest]:
    """Return the requests the trace served, leaving out failed ones (no output tokens)."""
    return [request for request in window if request.output_tokens > 0]


def engine_token_counts(request: TraceRequest, max_model_len: int) -> tuple[int, int]:
    """Return (prompt_tokens, output_tokens) clamped to what the engine can serve.

    The engine needs a nonempty prompt and fits at most max_model_len tokens,
    so the output is capped at max_model_len - 1 and the prompt is shortened.
    """
    output_tokens = min(request.output_tokens, max_model_len - 1)
    prompt_tokens = min(max(request.prompt_tokens, 1), max_model_len - output_tokens)
    return prompt_tokens, output_tokens


def build_llm_workload(
    window: list[TraceRequest], *, start_s: float, duration_s: float,
    rate_per_second: float, ttft_slo_ms: int, tpot_slo_ms: int, timeout_ms: int,
    max_model_len: int,
) -> dict:
    """Return an llm-v1 workload with arrivals from the window's served requests.

    Rows with no output tokens are requests that failed in the trace; they
    are left out before arrivals are scaled and counted in
    failed_request_count. Each request's deadline_ns is its first-token
    deadline, arrival plus the TTFT SLO, and finish_deadline_ns bounds the
    whole RPC. Token counts the engine cannot serve are clamped (see
    engine_token_counts) and counted in adjusted_token_count. Raises
    ValueError if the window has no served request.
    """
    served = served_requests(window)
    window_ns, arrivals_ns = scale_arrivals(served, start_s, duration_s, rate_per_second)
    ttft_slo_ns = ttft_slo_ms * 1_000_000
    timeout_ns = timeout_ms * 1_000_000
    requests = []
    adjusted_token_count = 0
    for index, (request, arrival_ns) in enumerate(zip(served, arrivals_ns)):
        prompt_tokens, output_tokens = engine_token_counts(request, max_model_len)
        if (prompt_tokens, output_tokens) != (request.prompt_tokens, request.output_tokens):
            adjusted_token_count += 1
        requests.append({
            "request_id": f"request-{index}",
            "arrival_ns": arrival_ns,
            "deadline_ns": arrival_ns + ttft_slo_ns,
            "finish_deadline_ns": arrival_ns + timeout_ns,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
        })

    return {
        "artifact_id": "llm-v1",
        "source": "BurstGPT",
        "trace_start_s": start_s,
        "trace_duration_s": duration_s,
        "rate_per_second": rate_per_second,
        "count": len(requests),
        "window_ns": window_ns,
        "ttft_slo_ns": ttft_slo_ns,
        "tpot_slo_ns": tpot_slo_ms * 1_000_000,
        "timeout_ns": timeout_ns,
        "max_model_len": max_model_len,
        "failed_request_count": len(window) - len(served),
        "adjusted_token_count": adjusted_token_count,
        "requests": requests,
    }


def add_workload_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that turn trace requests into workload requests."""
    parser.add_argument("--artifact", choices=["synthetic-v1", "llm-v1"], default="synthetic-v1")
    parser.add_argument("--timeout-ms", type=int, help="RPC timeout; default 10000, llm-v1 300000")
    synthetic = parser.add_argument_group("synthetic-v1")
    synthetic.add_argument("--ns-per-prompt-token", type=int, default=100_000)
    synthetic.add_argument("--ns-per-output-token", type=int, default=1_000_000)
    llm = parser.add_argument_group("llm-v1")
    llm.add_argument("--ttft-slo-ms", type=int, default=2_000)
    llm.add_argument("--tpot-slo-ms", type=int, default=50)
    llm.add_argument("--max-model-len", type=int, default=32_768)


def check_workload_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Fill in the artifact's default timeout and report invalid values through parser."""
    if args.timeout_ms is None:
        args.timeout_ms = 300_000 if args.artifact == "llm-v1" else 10_000
    if args.artifact == "synthetic-v1":
        if args.ns_per_prompt_token < 0 or args.ns_per_output_token < 0:
            parser.error("per-token costs must be nonnegative")
        if not 1 <= args.timeout_ms <= MAX_BUDGET_MS:
            parser.error(f"--timeout-ms must be between 1 and {MAX_BUDGET_MS}")
        return
    if not 1 <= args.ttft_slo_ms <= MAX_BUDGET_MS or args.tpot_slo_ms < 1:
        parser.error(f"--ttft-slo-ms must be between 1 and {MAX_BUDGET_MS}; --tpot-slo-ms positive")
    if args.timeout_ms < args.ttft_slo_ms or args.max_model_len < 2:
        parser.error("--timeout-ms must cover --ttft-slo-ms; --max-model-len must be at least 2")


def build_from_arguments(
    window: list[TraceRequest], args: argparse.Namespace, start_s: float, rate_per_second: float,
) -> dict:
    """Build the workload that the checked arguments describe."""
    if args.artifact == "llm-v1":
        return build_llm_workload(
            window, start_s=start_s, duration_s=args.duration_s,
            rate_per_second=rate_per_second, ttft_slo_ms=args.ttft_slo_ms,
            tpot_slo_ms=args.tpot_slo_ms, timeout_ms=args.timeout_ms,
            max_model_len=args.max_model_len,
        )
    return build_workload(
        window, start_s=start_s, duration_s=args.duration_s, rate_per_second=rate_per_second,
        ns_per_prompt_token=args.ns_per_prompt_token,
        ns_per_output_token=args.ns_per_output_token, timeout_ms=args.timeout_ms,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-s", type=float, default=0)
    parser.add_argument("--duration-s", type=float, default=600)
    parser.add_argument("--rate", type=float, default=5, help="requests per second")
    add_workload_arguments(parser)
    args = parser.parse_args()
    if args.start_s < 0 or args.duration_s <= 0 or args.rate <= 0:
        parser.error("--start-s must be nonnegative; --duration-s and --rate must be positive")
    check_workload_arguments(parser, args)
    try:
        window = select_window(read_trace(args.trace), args.start_s, args.duration_s)
        workload = build_from_arguments(window, args, args.start_s, args.rate)
    except (KeyError, ValueError) as error:
        parser.error(f"cannot build workload: {error}")
    args.output.write_text(json.dumps(workload, indent=2) + "\n", encoding="utf-8")
    if args.artifact == "llm-v1":
        adjusted = (
            f"{workload['failed_request_count']} failed requests left out, "
            f"{workload['adjusted_token_count']} with clamped token counts"
        )
    else:
        adjusted = f"{workload['capped_work_count']} capped at {MAX_WORK_NS} ns of work"
    print(f"Wrote {workload['count']} requests to {args.output}; {adjusted}")


if __name__ == "__main__":
    main()
