#!/bin/bash
# Serve the language model that plays the simulated team members (vLLM, one GPU), run the study, then analyse it.
# Outputs go to $IS504_RUNS/<run_name>; the job log goes to $IS504_LOGS.
# Usage (login node, from the project folder):
#   ybatch scripts/yokota/run_study.sh -- <run_name> <members> <model_dir_name>
#   ybatch scripts/yokota/run_study.sh -- pilot 4                          # one member per role, smoke test
#   ybatch scripts/yokota/run_study.sh -- main 32                          # the full study (default model)
#   ybatch scripts/yokota/run_study.sh -- robust_qwen7b 32 Qwen2.5-7B-Instruct   # sensitivity: second model
#YBATCH -r a100_1
#SBATCH -N 1
#SBATCH -J is504-sim
#SBATCH --time=03:00:00
#SBATCH --output=/home/runguoli/workspace/logs/is504-reliance/%j.out
#SBATCH --error=/home/runguoli/workspace/logs/is504-reliance/%j.err
set -euo pipefail
source "$HOME/workspace/projects/is504-reliance/scripts/yokota/env.sh"
cd "$IS504_CODE"

RUN=${1:-pilot}
MEMBERS=${2:-32}
MODEL=${3:-Mistral-Small-3.2-24B-Instruct-2506}
PORT=${IS504_PORT:-8000}
OUT=$IS504_RUNS/$RUN
MODEL_DIR=$IS504_MODELS/$MODEL
mkdir -p "$OUT"

# Mistral-format checkpoints (params.json + consolidated weights) need vLLM's mistral loaders; text-only use
FORMAT_ARGS=()
if [ -f "$MODEL_DIR/params.json" ]; then
  FORMAT_ARGS=(--tokenizer-mode mistral --config-format mistral --load-format mistral --limit-mm-per-prompt '{"image":0}')
fi

echo "job ${SLURM_JOB_ID:-local} node $(hostname) rev $(git rev-parse --short HEAD) run $RUN members $MEMBERS weights $MODEL start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
{
  echo "vllm $("$IS504_VLLM_ENV/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
  echo "torch $("$IS504_VLLM_ENV/bin/python" -c 'import torch; print(torch.__version__)' 2>/dev/null)"
  echo "analysis python $(python --version 2>&1)"
  python -c "import numpy, pandas, scipy, statsmodels, matplotlib as m; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'scipy', scipy.__version__, 'statsmodels', statsmodels.__version__, 'matplotlib', m.__version__)"
} > "$OUT/versions.txt" 2>&1
cat "$OUT/versions.txt"

# vLLM server (OpenAI-compatible) in the background; the client waits until /v1/models answers
"$IS504_VLLM_ENV/bin/vllm" serve "$MODEL_DIR" --served-model-name sim --port "$PORT" \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 504 "${FORMAT_ARGS[@]}" > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

export IS504_BASE_URL=http://127.0.0.1:$PORT/v1
export IS504_MODEL_NAME=sim
export IS504_WEIGHTS=$MODEL
python -u code/run_experiment.py --out "$OUT" --members "$MEMBERS" --workers 16 > "$OUT/run.log" 2>&1
tail -3 "$OUT/run.log"

python -u code/analyze.py --run "$OUT" > "$OUT/analysis.log" 2>&1 && tail -40 "$OUT/analysis.log" \
  || { echo "!! analysis failed"; tail -40 "$OUT/analysis.log"; exit 1; }
echo "end $(date -u +%FT%TZ)"
