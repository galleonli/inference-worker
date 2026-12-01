set -e
/root/start_engine.sh default
cd /root/inference-worker
.venv/bin/python -m bench.step_model --output /root/results/step-model/step_model.json --engine-url http://127.0.0.1:8000
echo STEP1 DONE
