"""Phase C driver: run every configuration, grouped by vLLM launch flags.

Each engine group restarts vllm serve once (start_engine.sh) and then runs
its configurations for every requested window and rate through
compare_policies.py. A configuration whose CSV already exists is skipped, so
the driver can be rerun after an interruption. Rates are multiples of each
window's own capacity C, rounded to two decimals so every configuration
builds byte-identical workloads.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

SLOTS = 64
QUEUE_CAPACITIES = [16, 64, 256]
WORK_CAPS_MS = [32_000, 128_000, 512_000]
QUEUED_TOKEN_LIMITS = [5_000, 20_000, 80_000]
LARGE_QUEUE = QUEUE_CAPACITIES[-1]
ASSUMED_OUTPUT_TOKENS = 121
SEQS = ["--max-num-seqs", str(SLOTS)]
TIMINGS = ["--save-request-timings", "passthrough"]

# (engine label, vllm flags, [(config name, compare_policies config, extra args)])
GROUPS = [
    ("default", [], [("a0", "passthrough", TIMINGS)]),
    ("seqs64", SEQS, [
        ("a", "passthrough", TIMINGS),
        *[(f"c-q{q}", "fifo", ["--queue-capacity", str(q)]) for q in QUEUE_CAPACITIES],
        *[(f"d-w{w}", "work-cap", ["--queue-capacity", str(LARGE_QUEUE),
                                   "--max-queued-work-ms", str(w)]) for w in WORK_CAPS_MS],
        ("e", "deadline", ["--queue-capacity", str(LARGE_QUEUE)]),
        ("f", "deadline-assumed", ["--queue-capacity", str(LARGE_QUEUE),
                                   "--assumed-output-tokens", str(ASSUMED_OUTPUT_TOKENS)]),
    ]),
    *[(f"seqs64-queued-reqs{SLOTS + q}", SEQS + ["--max-num-queued-reqs", str(SLOTS + q)],
       [(f"b-r{SLOTS + q}", "passthrough", [])]) for q in QUEUE_CAPACITIES],
    *[(f"seqs64-queued-tokens{t}", SEQS + ["--max-num-queued-tokens", str(t)],
       [(f"b2-t{t}", "passthrough", [])]) for t in QUEUED_TOKEN_LIMITS],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacities", type=Path, required=True,
                        help='JSON {"<seed>": C requests per second}')
    parser.add_argument("--jobs", type=Path, required=True,
                        help='JSON [{"tag": "main", "seed": 21, "multipliers": [0.6, ...]}]')
    parser.add_argument("--groups", nargs="*", help="engine labels to run; default all")
    parser.add_argument("--configs", nargs="*", help="config names to run; default all")
    parser.add_argument("--output-dir", type=Path, default=Path("/root/results/phase-c"))
    args = parser.parse_args()
    capacities = json.loads(args.capacities.read_text())
    jobs = json.loads(args.jobs.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for label, flags, configs in GROUPS:
        if args.groups and label not in args.groups:
            continue
        pending = [
            (job, name, config, extra) for job in jobs for name, config, extra in configs
            if (not args.configs or name in args.configs)
            and not (args.output_dir / f"{job['tag']}-{name}-seed{job['seed']}.csv").exists()
        ]
        if not pending:
            continue
        subprocess.run(["/root/start_engine.sh", label, *flags], check=True)
        for job, name, config, extra in pending:
            seed = job["seed"]
            rates = [f"{round(capacities[str(seed)] * m, 2):g}" for m in job["multipliers"]]
            output = args.output_dir / f"{job['tag']}-{name}-seed{seed}.csv"
            command = [
                sys.executable, "-m", "bench.synthetic.compare_policies",
                "--trace", "data/BurstGPT_1.csv", "--output", str(output),
                "--artifact", "llm-v1", "--engine-url", "http://127.0.0.1:8000",
                "--engine-label", label,
                "--latency-model", "/root/results/calibration-seed114/latency_model.json",
                "--configs", config, "--slots", str(SLOTS), "--rates", *rates,
                "--seeds", str(seed), "--duration-s", "600",
                "--record-capacity", "16384", "--retention-seconds", "60", *extra,
            ]
            print(f"== {label} {job['tag']} {name} seed={seed} rates={rates}", flush=True)
            # A partial CSV would be skipped on rerun, so write it only on success.
            partial = output.with_suffix(".partial.csv")
            command[command.index(str(output))] = str(partial)
            subprocess.run(command, check=True, cwd="/root/inference-worker")
            partial.rename(output)


if __name__ == "__main__":
    main()
