"""Generate a repeatable arrival schedule for the synthetic Worker."""

import argparse
import json
from pathlib import Path
import random


def generate_workload(
    *, count: int = 1000, seed: int = 1, interval_ms: int = 10,
    short_ms: int = 10, long_ms: int = 100, long_fraction: float = 0.2,
    timeout_ms: int = 1000,
) -> dict:
    if count < 1 or interval_ms < 1:
        raise ValueError("count and interval_ms must be positive")
    if not 0 <= long_fraction <= 1:
        raise ValueError("long_fraction must be between 0 and 1")
    # Keep generated requests within the synthetic Worker's limits.
    if not 0 <= short_ms <= long_ms <= 5000:
        raise ValueError("work durations must satisfy 0 <= short_ms <= long_ms <= 5000")
    if not 1 <= timeout_ms <= 60000:
        raise ValueError("timeout_ms must be between 1 and 60000")

    rng = random.Random(seed)
    interval_ns = interval_ms * 1_000_000
    short_ns = short_ms * 1_000_000
    long_ns = long_ms * 1_000_000
    timeout_ns = timeout_ms * 1_000_000
    requests = []
    for index in range(count):
        arrival_ns = index * interval_ns
        work_ns = long_ns if rng.random() < long_fraction else short_ns
        requests.append({
            "request_id": f"request-{index}",
            "arrival_ns": arrival_ns,
            "estimated_work_ns": work_ns,
            "deadline_ns": arrival_ns + timeout_ns,
        })

    return {
        "artifact_id": "synthetic-v1",
        "seed": seed,
        "count": count,
        "interval_ns": interval_ns,
        "short_work_ns": short_ns,
        "long_work_ns": long_ns,
        "long_fraction": long_fraction,
        "timeout_ns": timeout_ns,
        "requests": requests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--interval-ms", type=int, default=10)
    parser.add_argument("--short-ms", type=int, default=10)
    parser.add_argument("--long-ms", type=int, default=100)
    parser.add_argument("--long-fraction", type=float, default=0.2)
    parser.add_argument("--timeout-ms", type=int, default=1000)
    args = parser.parse_args()
    try:
        workload = generate_workload(
            count=args.count, seed=args.seed, interval_ms=args.interval_ms,
            short_ms=args.short_ms, long_ms=args.long_ms,
            long_fraction=args.long_fraction, timeout_ms=args.timeout_ms,
        )
    except ValueError as error:
        parser.error(str(error))
    args.output.write_text(json.dumps(workload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.count} requests to {args.output}")


if __name__ == "__main__":
    main()
