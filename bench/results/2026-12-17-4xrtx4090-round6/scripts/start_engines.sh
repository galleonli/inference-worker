#!/bin/sh
# Usage: start_engines.sh <label> <count> [extra vllm serve flags...]
# Stops every running engine, then starts <count> vllm serve processes as
# detached processes: engine i sees only GPU i (CUDA_VISIBLE_DEVICES) and
# serves port 8000 + i. Returns once every engine answers /v1/models.
set -eu
label=$1; count=$2; shift 2
# Match only the engines' own processes: the API server runs under python,
# and the engine core is a separate process that can outlive it.
pkill -f "^[^ ]*python[^ ]* [^ ]*vllm serve" 2>/dev/null || true
pkill -f "EngineCore" 2>/dev/null || true
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 1000 ]; do
  sleep 1
done
mkdir -p /root/results/engine-logs
pids=""
i=0
while [ $i -lt "$count" ]; do
  CUDA_VISIBLE_DEVICES=$i setsid nohup vllm serve Qwen/Qwen2.5-7B-Instruct \
    --host 127.0.0.1 --port $((8000 + i)) "$@" \
    > /root/results/engine-logs/$label-gpu$i.log 2>&1 < /dev/null &
  pids="$pids $!"
  i=$((i + 1))
done
i=0
for pid in $pids; do
  until curl -sf -m 2 127.0.0.1:$((8000 + i))/v1/models >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null; then echo "engine $label gpu$i exited"; exit 1; fi
    sleep 3
  done
  i=$((i + 1))
done
echo "engines $label ready on $count GPUs: $*"
