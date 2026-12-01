set -e
/root/start_engine.sh batched327 --max-num-batched-tokens 327
cd /root/inference-worker
.venv/bin/python -m bench.calibrate --trace data/BurstGPT_1.csv --output-dir /root/results/validate-b327 --engine-url http://127.0.0.1:8000 --seed 114 --levels 64 128
echo STEP2 DONE
