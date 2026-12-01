set -e
cd /root/inference-worker
.venv/bin/python /root/round3.py --b 327 --step-model /root/results/step-model/step_model.json --capacities /root/capacities.json --jobs /root/jobs_main.json
echo MAIN DONE $(date -u +%T)
.venv/bin/python /root/round3.py --b 327 --step-model /root/results/step-model/step_model.json --capacities /root/capacities.json --jobs /root/jobs_repeats.json
echo REPEATS DONE $(date -u +%T)
