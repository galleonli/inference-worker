#!/bin/sh
# Phase 1, on GPU 0 only: the step model with default engine flags, B* from
# it, and B*'s validation on seed 114 (p99 TPOT at 128 concurrent requests
# within 50 ms; otherwise B* = floor(B* * 45 / p99) and one more validation).
set -eu
cd /root/inference-worker
S=bench/results/2026-12-15-4xrtx4090-round5b/scripts
mkdir -p /root/results/step-model
$S/start_engines.sh default 1
.venv/bin/python -m bench.step_model --output /root/results/step-model/step_model.json \
  --engine-url http://127.0.0.1:8000 > /root/results/step-model/step_model.log 2>&1
b=$(.venv/bin/python -c "import json; print(json.load(open('/root/results/step-model/step_model.json'))['tokens_per_step'])")
echo "B* = $b"
validate() {
  flags="--max-num-batched-tokens $1"
  if [ "$1" -lt 256 ]; then flags="$flags --max-num-seqs $1"; fi
  $S/start_engines.sh batched$1 1 $flags
  .venv/bin/python -m bench.calibrate --trace data/BurstGPT_1.csv \
    --output-dir /root/results/validate-b$1 --engine-url http://127.0.0.1:8000 \
    --seed 114 --levels 64 128 > /root/results/validate-b$1/validate.log 2>&1 || true
}
mkdir -p /root/results/validate-b$b
validate $b
p99=$(.venv/bin/python -c "
import json
levels = [json.loads(line) for line in open('/root/results/validate-b$b/validate.log') if line.startswith('{')]
print([l for l in levels if l['concurrency'] == 128][0]['p99_tpot_ms'])")
echo "validation B*=$b: p99 TPOT at 128 = $p99 ms"
echo "PHASE1 DONE"
