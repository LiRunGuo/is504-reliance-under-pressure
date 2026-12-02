#!/bin/bash
# Re-run the analysis on a finished run (no model needed). Writes <run>/analysis/ on Yokota.
# Usage (login node, from the project folder): ybatch scripts/yokota/analyze.sh -- <run_name> [<run_name> ...]
#YBATCH -r epyc-7502_1
#SBATCH -N 1
#SBATCH -J is504-analyze
#SBATCH --time=00:30:00
#SBATCH --output=/home/runguoli/workspace/logs/is504-reliance/%j.out
#SBATCH --error=/home/runguoli/workspace/logs/is504-reliance/%j.err
set -euo pipefail
source "$HOME/workspace/projects/is504-reliance/scripts/yokota/env.sh"
cd "$IS504_CODE"
echo "job ${SLURM_JOB_ID:-local} rev $(git rev-parse --short HEAD) start $(date -u +%FT%TZ)"
for RUN in "$@"; do
  echo "== $RUN"
  python -u code/analyze.py --run "$IS504_RUNS/$RUN" > "$IS504_RUNS/$RUN/analysis.log" 2>&1 \
    && tail -3 "$IS504_RUNS/$RUN/analysis.log" || { echo "!! $RUN failed"; tail -30 "$IS504_RUNS/$RUN/analysis.log"; exit 1; }
done
echo "end $(date -u +%FT%TZ)"
