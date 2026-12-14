"""Shared by the round 4 scripts: workloads rebuilt byte for byte, and configurations.

Workloads are built exactly as bench/synthetic/compare_policies.py writes
them, so a simulated run and a measured run of the same (seed, rate) see the
same file, which their workload_sha256 confirms.
"""

import argparse
import hashlib
import json

from bench.sim.replay import EngineConfig, TokenBudgetWorker
from bench.synthetic.compare_policies import pick_start_s
from bench.trace.burstgpt import build_from_arguments, select_window

DEFAULT_MAX_NUM_SEQS = 256
WORKLOAD_ARGUMENTS = argparse.Namespace(
    artifact="llm-v1", duration_s=600.0, ttft_slo_ms=2_000, tpot_slo_ms=50,
    timeout_ms=300_000, max_model_len=32_768,
)


def rate_for(capacity: float, multiplier: float) -> float:
    """Return the rate round3.py and round4.py pass for this multiple of C."""
    return float(f"{round(capacity * multiplier, 2):g}")


def workload(trace, seed: int, rate: float) -> tuple[dict, str]:
    """Return the workload compare_policies.py builds for (seed, rate) and its file's SHA256."""
    start_s = pick_start_s(trace, WORKLOAD_ARGUMENTS.duration_s, seed)
    window = select_window(trace, start_s, WORKLOAD_ARGUMENTS.duration_s)
    built = build_from_arguments(window, WORKLOAD_ARGUMENTS, start_s, rate)
    content = (json.dumps(built, indent=2) + "\n").encode()
    return built, hashlib.sha256(content).hexdigest()


def batched(budget: int, max_num_queued_tokens: int | None = None) -> EngineConfig:
    """Return the engine for a token budget; vLLM needs max_num_seqs <= the budget."""
    return EngineConfig(budget, min(budget, DEFAULT_MAX_NUM_SEQS), max_num_queued_tokens)


def token_budget_worker(step_model, budget: int, calibrate: bool) -> TokenBudgetWorker:
    """Return the worker round3.py and round4.py start for i (calibrate False) and j."""
    return TokenBudgetWorker(step_model, budget, calibrate, min(budget, DEFAULT_MAX_NUM_SEQS), 64)


def configuration(name: str, budget: int, step_model):
    """Return (engine, worker) for a configuration name from rounds 2 to 4."""
    if name == "a0":
        return EngineConfig(), None
    if name == "b2-t5000":
        return EngineConfig(2048, 64, 5000), None
    if name == "g-B":
        return batched(budget), None
    if name == "g-B-half":
        return batched(budget // 2), None
    if name == "g-B-double":
        return batched(2 * budget), None
    if name.startswith("h-t"):
        return batched(budget, int(name[len("h-t"):])), None
    if name == "i":
        return batched(budget), token_budget_worker(step_model, budget, calibrate=False)
    if name == "j":
        return batched(budget), token_budget_worker(step_model, budget, calibrate=True)
    raise ValueError(f"unknown configuration {name}")


def tpot_over_share(results: list[dict], tpot_slo_ns: int) -> float | None:
    """Return the share of successes with a TPOT whose TPOT is over the SLO."""
    tpots = [r["tpot_ns"] for r in results if r["status"] == "success" and r["tpot_ns"] is not None]
    if not tpots:
        return None
    return sum(tpot > tpot_slo_ns for tpot in tpots) / len(tpots)
