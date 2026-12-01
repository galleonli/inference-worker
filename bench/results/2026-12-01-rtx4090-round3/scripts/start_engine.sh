#!/bin/sh
# Usage: start_engine.sh <label> [extra vllm serve flags...]
# Stops any running engine, starts vllm serve with the given flags as a
# detached process, and returns once /v1/models answers.
set -eu
label=$1; shift
# Match only the engine's own processes: the API server runs under python,
# and the engine core is a separate process that can outlive it.
pkill -f "^[^ ]*python[^ ]* [^ ]*vllm serve" 2>/dev/null || true
pkill -f "EngineCore" 2>/dev/null || true
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ]; do
  sleep 1
done
mkdir -p /root/results/engine-logs
setsid nohup vllm serve Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1 --port 8000 "$@" \
  > /root/results/engine-logs/$label.log 2>&1 < /dev/null &
engine_pid=$!
until curl -sf -m 2 127.0.0.1:8000/v1/models >/dev/null 2>&1; do
  if ! kill -0 $engine_pid 2>/dev/null; then echo "engine $label exited"; exit 1; fi
  sleep 3
done
echo "engine $label ready: $*"
