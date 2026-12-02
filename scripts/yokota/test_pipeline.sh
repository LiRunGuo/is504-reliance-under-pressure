#!/bin/bash
# CPU smoke test of the whole chain (logic tests, mock language model, experiment runner, analysis).
# No GPU and no model weights are needed, so it is the first thing to run after a code change.
# Usage (login node, from the project folder): ybatch scripts/yokota/test_pipeline.sh -- <run_name> <members>
#YBATCH -r threadripper-3960x_1
#SBATCH -N 1
#SBATCH -J is504-test
#SBATCH --time=00:30:00
#SBATCH --output=/home/runguoli/workspace/logs/is504-reliance/%j.out
#SBATCH --error=/home/runguoli/workspace/logs/is504-reliance/%j.err
set -euo pipefail
source "$HOME/workspace/projects/is504-reliance/scripts/yokota/env.sh"
cd "$IS504_CODE"
RUN=${1:-mocktest}
MEMBERS=${2:-32}
PORT=${IS504_PORT:-8011}
OUT=$IS504_RUNS/$RUN
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-local} node $(hostname) rev $(git rev-parse --short HEAD) run $RUN members $MEMBERS start $(date -u +%FT%TZ)"

python -u code/test_logic.py
python -u code/scenarios.py

python -u code/mock_server.py --port "$PORT" > "$OUT/mock_server.log" 2>&1 &
MOCK_PID=$!
trap 'kill $MOCK_PID 2>/dev/null || true' EXIT

export IS504_BASE_URL=http://127.0.0.1:$PORT/v1 IS504_MODEL_NAME=sim IS504_WEIGHTS=mock
python -u code/run_experiment.py --out "$OUT" --members "$MEMBERS" --workers 8 > "$OUT/run.log" 2>&1
tail -2 "$OUT/run.log"
python -u code/analyze.py --run "$OUT" > "$OUT/analysis.log" 2>&1 && tail -45 "$OUT/analysis.log" \
  || { echo "!! analysis failed"; tail -60 "$OUT/analysis.log"; exit 1; }
echo "end $(date -u +%FT%TZ)"
