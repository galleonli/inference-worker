"""Round 6 predictions: every formal run simulated with bench/sim/routed.py.

Each run is simulated with four replicas, each an engine on round 4's
engine_cost.json with --max-num-batched-tokens B* (and --max-num-seqs
min(B*, 256)) behind a calibrating token-budget worker on this round's
step_model.json, exactly as round6.py starts them, with the same router seed
and bypass. Writes predictions.csv, one row per run, and the simulated
summaries.
"""

import argparse
import csv
import json
from pathlib import Path

from bench.sim.engine_cost import EngineCost
from bench.sim.replay import EngineConfig, TokenBudgetWorker
from bench.sim.routed import report
from bench.trace.burstgpt import read_trace
from common6 import QUEUE_CAPACITY, REPLICAS, ROUTER_SEED, runs, sha256, slots, workload
from src.worker.step_model import StepModel

FIELDS = (
    "name", "seed", "rate_per_second", "strategy", "accounting", "poll_interval_ms", "bypass",
    "workload_sha256", "slo_goodput_per_second", "slo_met_share", "routed_slo_rate",
    "bypassed_slo_rate", "bypassed_request_count", "success", "rejected", "timeout",
    "execution_failed", "replica_request_counts", "replica_rejected_counts",
)


def row(run, summary, workload_sha256) -> dict:
    counts = summary["status_counts"]
    return {
        "name": run.name, "seed": run.seed, "rate_per_second": run.rate,
        "strategy": run.strategy, "accounting": run.accounting,
        "poll_interval_ms": run.poll_interval_ms, "bypass": run.bypass,
        "workload_sha256": workload_sha256,
        "slo_goodput_per_second": summary["slo_goodput_per_second"],
        "slo_met_share": summary["slo_met_share"],
        "routed_slo_rate": summary["routed_slo_rate"],
        "bypassed_slo_rate": summary["bypassed_slo_rate"],
        "bypassed_request_count": summary["bypassed_request_count"],
        **{status: counts.get(status, 0)
           for status in ("success", "rejected", "timeout", "execution_failed")},
        "replica_request_counts": " ".join(map(str, summary["replica_request_counts"])),
        "replica_rejected_counts": " ".join(map(str, summary["replica_rejected_counts"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-cost", type=Path, required=True)
    parser.add_argument("--step-model", type=Path, required=True)
    parser.add_argument("--b", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    cost = EngineCost.load(args.engine_cost)
    step_model = StepModel.load(args.step_model)
    engine = EngineConfig(args.b, slots(args.b))
    worker = TokenBudgetWorker(step_model, args.b, True, slots(args.b), QUEUE_CAPACITY)
    trace = read_trace(Path("data/BurstGPT_1.csv"))
    (args.output_dir / "simulated").mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs():
        built, content = workload(trace, run.seed, run.rate)
        simulated = report(
            built, cost, engine, worker, REPLICAS, run.strategy, run.accounting,
            run.poll_interval_ms, ROUTER_SEED, run.bypass,
        )
        del simulated["results"]
        simulated["workload_sha256"] = sha256(content)
        (args.output_dir / "simulated" / f"{run.name}.json").write_text(
            json.dumps(simulated, indent=2) + "\n",
        )
        rows.append(row(run, simulated["summary"], sha256(content)))
        print(f"{run.name}: {simulated['summary']['slo_goodput_per_second']:.2f}/s", flush=True)
    with (args.output_dir / "predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
