"""Shared by the round 6 scripts: workloads, the runs, and how replicas are set up.

Workloads are built exactly as round 5b built its 1.2x workloads: a 2400 s
BurstGPT window picked by the seed and rescaled to the rate, so a simulated
run and a measured run of the same seed see the same file, which their
workload_sha256 confirms. Rates are the four replicas' total.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json

from bench.synthetic.compare_policies import pick_start_s
from bench.trace.burstgpt import build_from_arguments, select_window

REPLICAS = 4
DEFAULT_MAX_NUM_SEQS = 256
QUEUE_CAPACITY = 64
TTFT_SLO_MS = 2_000
TPOT_SLO_MS = 50
WORKLOAD_ARGUMENTS = argparse.Namespace(
    artifact="llm-v1", duration_s=2400.0, ttft_slo_ms=TTFT_SLO_MS, tpot_slo_ms=TPOT_SLO_MS,
    timeout_ms=300_000, max_model_len=32_768,
)
# Requests per second over the four replicas: round 5b's 1.2x rates.
RATES = {21: 114, 24: 62.4, 52: 83.2}
STRATEGIES = ("round_robin", "local_count", "least_pending", "predicted_wait")
BYPASS = 0.2
# The router's seed for tie breaks, the same in every run.
ROUTER_SEED = 0


@dataclass(frozen=True)
class Run:
    """One routed replay. local_count never polls, so its accounting and poll interval are unused."""
    seed: int
    strategy: str
    accounting: str
    poll_interval_ms: int
    bypass: float

    @property
    def rate(self) -> float:
        return RATES[self.seed]

    @property
    def name(self) -> str:
        bypass = f"bypass{round(self.bypass * 100)}"
        if self.strategy == "local_count":
            return f"seed{self.seed}-local_count-{bypass}"
        return (f"seed{self.seed}-{self.strategy}-{self.accounting}"
                f"-poll{self.poll_interval_ms}-{bypass}")


def strategy_run(seed: int, strategy: str, bypass: float) -> Run:
    """A run of one of STRATEGIES with seq accounting and 50 ms polls (unused by local_count)."""
    accounting = "none" if strategy == "local_count" else "seq"
    return Run(seed, strategy, accounting, 50, bypass)


def runs() -> list[Run]:
    """Return every formal run, in the order they are measured: window by window."""
    return [
        run for seed in RATES for run in (
            *(strategy_run(seed, strategy, 0.0) for strategy in STRATEGIES),
            *(strategy_run(seed, strategy, BYPASS) for strategy in STRATEGIES),
            *(Run(seed, "least_pending", "seq", poll, BYPASS) for poll in (1_000, 5_000)),
        )
    ]


def workload(trace, seed: int, rate: float) -> tuple[dict, bytes]:
    """Return the workload for (seed, rate) and the bytes its file holds."""
    start_s = pick_start_s(trace, WORKLOAD_ARGUMENTS.duration_s, seed)
    window = select_window(trace, start_s, WORKLOAD_ARGUMENTS.duration_s)
    built = build_from_arguments(window, WORKLOAD_ARGUMENTS, start_s, rate)
    return built, (json.dumps(built, indent=2) + "\n").encode()


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def slots(budget: int) -> int:
    """The token-budget worker's slots: vLLM runs at most min(budget, 256) sequences."""
    return min(budget, DEFAULT_MAX_NUM_SEQS)
