"""Round 2 driver: run every configuration, grouped by vLLM launch flags.

Each engine group restarts vllm serve once (start_engine.sh) and then runs
its configurations for every job that names them, through
compare_policies.py. A configuration whose CSV already exists is skipped, so
the driver can be rerun after an interruption. Rates are multiples of each
window's own capacity C, rounded to two decimals so every configuration
builds byte-identical workloads. Every run saves per-request timings.

B is the token budget per step from step_model.json. vLLM requires
--max-num-batched-tokens >= --max-num-seqs, so an engine with a budget below
256 also gets --max-num-seqs equal to the budget, and the token-budget
worker's slots follow the engine's --max-num-seqs.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

DEFAULT_MAX_NUM_SEQS = 256
LATENCY_MODEL = "/root/results/latency_model_round1.json"


def batched(budget: int) -> list[str]:
    """Return the vllm flags for an engine with this token budget per step."""
    flags = ["--max-num-batched-tokens", str(budget)]
    if budget < DEFAULT_MAX_NUM_SEQS:
        flags += ["--max-num-seqs", str(budget)]
    return flags


def groups(b: int, queued_token_limits: list[int], step_model: str):
    """Return (engine label, vllm flags, [(config name, compare config, extra args)])."""
    slots = min(b, DEFAULT_MAX_NUM_SEQS)
    token_budget = ["--slots", str(slots), "--queue-capacity", "64",
                    "--step-model", step_model, "--tokens-per-step", str(b)]
    return [
        ("default", [], [("a0", "passthrough", [])]),
        ("seqs64-queued-tokens5000", ["--max-num-seqs", "64", "--max-num-queued-tokens", "5000"],
         [("b2-t5000", "passthrough", [])]),
        (f"batched{b}", batched(b), [
            ("g-B", "passthrough", []),
            ("i", "token-budget", token_budget),
        ]),
        (f"batched{b // 2}", batched(b // 2), [("g-B-half", "passthrough", [])]),
        (f"batched{2 * b}", batched(2 * b), [("g-B-double", "passthrough", [])]),
        *[(f"batched{b}-queued-tokens{t}", batched(b) + ["--max-num-queued-tokens", str(t)],
           [(f"h-t{t}", "passthrough", [])]) for t in queued_token_limits],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b", type=int, required=True, help="tokens per step, B*")
    parser.add_argument("--step-model", required=True)
    parser.add_argument("--queued-token-limits", nargs="+", type=int,
                        default=[4000, 8000, 12000, 16000])
    parser.add_argument("--capacities", type=Path, required=True,
                        help='JSON {"<seed>": C requests per second}')
    parser.add_argument("--jobs", type=Path, required=True,
                        help='JSON [{"tag": "main", "seed": 21, "multipliers": [1.0], '
                             '"configs": ["a0", ...]}]')
    parser.add_argument("--groups", nargs="*", help="engine labels to run; default all")
    parser.add_argument("--output-dir", type=Path, default=Path("/root/results/round2"))
    args = parser.parse_args()
    capacities = json.loads(args.capacities.read_text())
    jobs = json.loads(args.jobs.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for label, flags, configs in groups(args.b, args.queued_token_limits, args.step_model):
        if args.groups and label not in args.groups:
            continue
        pending = [
            (job, name, config, extra) for job in jobs for name, config, extra in configs
            if name in job["configs"]
            and not (args.output_dir / f"{job['tag']}-{name}-seed{job['seed']}.csv").exists()
        ]
        if not pending:
            continue
        subprocess.run(["/root/start_engine.sh", label, *flags], check=True)
        for job, name, config, extra in pending:
            seed = job["seed"]
            rates = [f"{round(capacities[str(seed)] * m, 2):g}" for m in job["multipliers"]]
            output = args.output_dir / f"{job['tag']}-{name}-seed{seed}.csv"
            # A partial CSV would be skipped on rerun, so write it only on success.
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
            print(f"== {label} {job['tag']} {name} seed={seed} rates={rates}", flush=True)
            subprocess.run(command, check=True, cwd="/root/inference-worker")
            partial.rename(output)


if __name__ == "__main__":
    main()
