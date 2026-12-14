"""Shared by the round 5 scripts: workloads, the runs, and how replicas are set up.

Workloads are built as rounds 3 and 4 built them, but from a 2400 s BurstGPT
window (rounds 3 to 5 used 600 s) picked by the seed and rescaled to the
rate, so a simulated run and a measured run of the same (seed, rate) see
the same file, which their workload_sha256 confirms. Rates are the four
replicas' total.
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
# Requests per second over the four replicas, at 1.2 and 1.5 times capacity.
RATES = {21: (114, 144), 24: (62.4, 81.6), 52: (83.2, 104)}
LOADS = ("1.2", "1.5")
STRATEGIES = ("round_robin", "p2c", "least_pending", "predicted_wait")


@dataclass(frozen=True)
class Run:
    """One routed replay. repeat 0 is the first run of a point, 1 and 2 its repeats."""
    seed: int
    load: str
    strategy: str
    accounting: str
    poll_interval_ms: int
    repeat: int = 0

    @property
    def rate(self) -> float:
        return RATES[self.seed][LOADS.index(self.load)]

    @property
    def name(self) -> str:
        name = (f"seed{self.seed}-x{self.load}-{self.strategy}-{self.accounting}"
                f"-poll{self.poll_interval_ms}")
        return name if self.repeat == 0 else f"{name}-r{self.repeat}"


def runs() -> list[Run]:
    """Return every formal run of step 4, in the order they are measured."""
    strategies = [
        Run(seed, load, strategy, "seq", 50)
        for seed in RATES for load in LOADS for strategy in STRATEGIES
    ]
    staleness = [
        Run(seed, "1.2", "predicted_wait", accounting, poll_interval_ms)
        for seed in RATES for poll_interval_ms in (1_000, 5_000)
        for accounting in ("none", "time", "seq")
    ]
    repeats = [
        Run(seed, "1.5", strategy, "seq", 50, repeat)
        for repeat in (1, 2) for seed in RATES for strategy in ("round_robin", "predicted_wait")
    ]
    return strategies + staleness + repeats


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
