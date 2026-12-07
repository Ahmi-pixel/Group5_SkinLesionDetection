#!/usr/bin/env bash
# run_all.sh - runs the whole pipeline end to end:
#   classical baselines -> CNN training (ablation + 3 seeds) -> test evaluation + figures
# Usage:  ./run_all.sh        (from the project folder, after setting up venv/)
set -euo pipefail                         # stop at the first error

cd "$(dirname "$0")"                      # always run from the project folder
if [ -d venv ]; then source venv/bin/activate; fi   # use the project's virtual environment
export PYTHONUNBUFFERED=1                 # print progress immediately

start=$(date +%s)
echo "== 1/3 Classical baselines =="  && python -m src.baseline
echo "== 2/3 CNN training ==" && python -m src.train
echo "== 3/3 Final test evaluation ==" && python -m src.evaluate
echo "Done in $(( ($(date +%s) - start) / 60 )) min. Results: outputs/metrics/results_table.csv"
