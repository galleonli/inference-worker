"""Round 4 driver: the 30 validation runs, grouped by vLLM launch flags.

Each engine group restarts vllm serve once (start_engine.sh) and runs its
configurations for seeds 21, 24 and 52 at 1.2C and 1.5C through
compare_policies.py, saving per-request timings. A configuration whose CSV
already exists is skipped, so the driver can be rerun after an interruption.
vLLM requires --max-num-batched-tokens >= --max-num-seqs, so a budget below
256 also sets --max-num-seqs to the budget, and the token-budget worker's
slots follow it.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

DEFAULT_MAX_NUM_SEQS = 256
LATENCY_MODEL = "bench/results/2026-11-30-rtx4090/calibration-seed114/latency_model.json"
CAPACITIES = {21: 15, 24: 12, 52: 26}
MULTIPLIERS = (1.2, 1.5)


def batched(budget: int) -> list[str]:
    flags = ["--max-num-batched-tokens", str(budget)]
    if budget < DEFAULT_MAX_NUM_SEQS:
        flags += ["--max-num-seqs", str(budget)]
    return flags


def groups(b: int, step_model: str):
    """Return (engine label, vllm flags, [(config name, compare config, extra args)])."""
    token_budget = ["--slots", str(min(b, DEFAULT_MAX_NUM_SEQS)), "--queue-capacity", "64",
                    "--step-model", step_model, "--tokens-per-step", str(b)]
    return [
        ("default", [], [("a0", "passthrough", [])]),
        (f"batched{b // 2}", batched(b // 2), [("g-B-half", "passthrough", [])]),
        (f"batched{b}", batched(b), [
            ("g-B", "passthrough", []), ("j", "token-budget-calibrated", token_budget),
        ]),
        (f"batched{2 * b}", batched(2 * b), [("g-B-double", "passthrough", [])]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b", type=int, required=True, help="tokens per step, B*")
    parser.add_argument("--step-model", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/root/results/round4"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for label, flags, configs in groups(args.b, args.step_model):
        pending = [(name, config, extra, seed) for name, config, extra in configs
                   for seed in CAPACITIES
                   if not (args.output_dir / f"main-{name}-seed{seed}.csv").exists()]
        if not pending:
            continue
        subprocess.run(["/root/start_engine.sh", label, *flags], check=True)
        for name, config, extra, seed in pending:
            rates = [f"{round(CAPACITIES[seed] * m, 2):g}" for m in MULTIPLIERS]
            output = args.output_dir / f"main-{name}-seed{seed}.csv"
            partial = output.with_suffix(".partial.csv")
            command = [
                sys.executable, "-m", "bench.synthetic.compare_policies",
                "--trace", "data/BurstGPT_1.csv", "--output", str(partial),
                "--artifact", "llm-v1", "--engine-url", "http://127.0.0.1:8000",
                "--engine-label", label, "--latency-model", LATENCY_MODEL,
                "--configs", config, "--rates", *rates,
                "--seeds", str(seed), "--duration-s", "600",
                "--record-capacity", "16384", "--retention-seconds", "60",
                "--save-request-timings", config, *extra,
            ]
            print(f"== {label} {name} seed={seed} rates={rates}", flush=True)
            subprocess.run(command, check=True, cwd="/root/inference-worker")
            partial.rename(output)


if __name__ == "__main__":
    main()
