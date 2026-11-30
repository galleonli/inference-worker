"""Turn one time window of a BurstGPT trace into a workload for the replay client.

BurstGPT (https://github.com/HPMLL/BurstGPT) records LLM requests with their
submission time and token counts, in time order. This keeps the arrival pattern
of one window, rescales it to a target request rate, and converts token counts
into synthetic work with two per-token costs. The default costs are placeholders
until they are measured on a GPU.
"""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path


# The synthetic executor rejects longer work.
MAX_WORK_NS = 5_000_000_000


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


def build_workload(
    window: list[TraceRequest], *, start_s: float, duration_s: float,
    rate_per_second: float, ns_per_prompt_token: int, ns_per_output_token: int,
    timeout_ms: int,
) -> dict:
    """Return a workload in the workload.py format with arrivals from the window.

    The window [start_s, start_s + duration_s) is mapped linearly onto
    [0, window_ns), where window_ns is chosen so that the window's requests
    arrive at rate_per_second on average. Stretching time by one factor keeps
    the shape of the bursts. Work above MAX_WORK_NS is capped and counted in
    capped_work_count. Raises ValueError for an empty window.
    """
    if not window:
        raise ValueError("the trace has no requests in the selected window")
    window_ns = math.ceil(len(window) / rate_per_second * 1_000_000_000)
    timeout_ns = timeout_ms * 1_000_000
    requests = []
    capped_work_count = 0
    for index, request in enumerate(window):
        arrival_ns = int((request.timestamp_s - start_s) / duration_s * window_ns)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-s", type=float, default=0)
    parser.add_argument("--duration-s", type=float, default=600)
    parser.add_argument("--rate", type=float, default=5, help="requests per second")
    parser.add_argument("--ns-per-prompt-token", type=int, default=100_000)
    parser.add_argument("--ns-per-output-token", type=int, default=1_000_000)
    parser.add_argument("--timeout-ms", type=int, default=10_000)
    args = parser.parse_args()
    if args.start_s < 0 or args.duration_s <= 0 or args.rate <= 0:
        parser.error("--start-s must be nonnegative; --duration-s and --rate must be positive")
    if args.ns_per_prompt_token < 0 or args.ns_per_output_token < 0:
        parser.error("per-token costs must be nonnegative")
    if not 1 <= args.timeout_ms <= 60_000:
        parser.error("--timeout-ms must be between 1 and 60000")
    try:
        window = select_window(read_trace(args.trace), args.start_s, args.duration_s)
        workload = build_workload(
            window, start_s=args.start_s, duration_s=args.duration_s,
            rate_per_second=args.rate, ns_per_prompt_token=args.ns_per_prompt_token,
            ns_per_output_token=args.ns_per_output_token, timeout_ms=args.timeout_ms,
        )
    except (KeyError, ValueError) as error:
        parser.error(f"cannot build workload: {error}")
    args.output.write_text(json.dumps(workload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {workload['count']} requests to {args.output}; "
        f"{workload['capped_work_count']} capped at {MAX_WORK_NS} ns of work"
    )


if __name__ == "__main__":
    main()
