#!/bin/bash
# Follow-up runs after the main study, on one model server (vLLM, one GPU):
#   mistral : 96-member design (main setting), neutral-persona ablation, clock-free budget ablation,
#             and three extra seeds at 32 members (sampling variability).
#   llama   : Llama-3.1-8B-Instruct, 96-member design (third model family).
#   qwen    : Qwen2.5-7B-Instruct, 96-member design (same size as the Mistral runs).
#   smoke   : 4 members, neutral and budget settings, to check the code before the long runs.
# Each run writes to $IS504_RUNS/<name> and is analysed with code/analyze.py.
# Usage (login node, project folder):
#   ybatch scripts/yokota/run_suite.sh -- smoke
#   ybatch scripts/yokota/run_suite.sh -- mistral
#YBATCH -r a100_1
#SBATCH -N 1
#SBATCH -J is504-suite
#SBATCH --time=03:00:00
#SBATCH --output=/home/runguoli/workspace/logs/is504-reliance/%j.out
#SBATCH --error=/home/runguoli/workspace/logs/is504-reliance/%j.err
set -euo pipefail
source "$HOME/workspace/projects/is504-reliance/scripts/yokota/env.sh"
cd "$IS504_CODE"

SUITE=${1:-smoke}
# Each job takes a free port. Jobs that share a node must not both use 8000: one job's clients would then reach
# another job's server and the results would silently come from the wrong model (see docs/PROTOCOL.md).
PORT=${IS504_PORT:-$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')}
# Each entry: name members seed persona high_mode
case "$SUITE" in
  smoke)   MODEL=Mistral-Small-3.2-24B-Instruct-2506
           RUNS=("smoke_neutral 4 504 neutral clock" "smoke_budget 4 504 role budget") ;;
  mistral) MODEL=Mistral-Small-3.2-24B-Instruct-2506
           RUNS=("mistral96 96 504 role clock" "mistral96_neutral 96 504 neutral clock"
                 "mistral96_budget 96 504 role budget" "mistral32_seed505 32 505 role clock"
                 "mistral32_seed506 32 506 role clock" "mistral32_seed507 32 507 role clock") ;;
  llama)   MODEL=Llama-3.1-8B-Instruct
           RUNS=("llama96 96 504 role clock") ;;
  qwen)    MODEL=Qwen2.5-7B-Instruct
           RUNS=("qwen96 96 504 role clock") ;;
  *) echo "unknown suite: $SUITE"; exit 1 ;;
esac
MODEL_DIR=$IS504_MODELS/$MODEL
LOGDIR=$IS504_RUNS/_suite_$SUITE
mkdir -p "$LOGDIR"

FORMAT_ARGS=()
if [ -f "$MODEL_DIR/params.json" ]; then
  FORMAT_ARGS=(--tokenizer-mode mistral --config-format mistral --load-format mistral --limit-mm-per-prompt '{"image":0}')
fi

echo "job ${SLURM_JOB_ID:-local} node $(hostname) rev $(git rev-parse --short HEAD) suite $SUITE model $MODEL start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
{
  echo "vllm $("$IS504_VLLM_ENV/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
  echo "torch $("$IS504_VLLM_ENV/bin/python" -c 'import torch; print(torch.__version__)' 2>/dev/null)"
  echo "analysis python $(python --version 2>&1)"
  python -c "import numpy, pandas, scipy, statsmodels, matplotlib as m; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'scipy', scipy.__version__, 'statsmodels', statsmodels.__version__, 'matplotlib', m.__version__)"
} > "$LOGDIR/versions.txt" 2>&1

# Same serving setup as the main study (A100, default attention backend).
"$IS504_VLLM_ENV/bin/vllm" serve "$MODEL_DIR" --served-model-name sim --port "$PORT" \
  --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 504 \
  "${FORMAT_ARGS[@]}" > "$LOGDIR/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

# Wait until this job's own server answers with the expected model. Stop if the server exits, or if the port
# answers with a different model (that would mean another job's server is being used).
python - "$PORT" "$MODEL" "$VLLM_PID" <<'PY'
import os, sys, time, urllib.request
port, model, pid = sys.argv[1], sys.argv[2], int(sys.argv[3])
for _ in range(180):
    try:
        os.kill(pid, 0)  # raises if our server process has exited
    except OSError:
        sys.exit("vLLM exited before it was ready; see vllm.log")
    try:
        body = urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read().decode()
        if model in body:
            print(f"server ready on port {port}, serving {model}")
            sys.exit(0)
        sys.exit(f"port {port} answers with a different model: {body[:200]}")
    except OSError:
        time.sleep(5)  # not listening yet
sys.exit(f"server on port {port} did not come up within 15 minutes")
PY

export IS504_BASE_URL=http://127.0.0.1:$PORT/v1
export IS504_MODEL_NAME=sim
export IS504_WEIGHTS=$MODEL

for spec in "${RUNS[@]}"; do
  read -r NAME MEMBERS SEED PERSONA HIGHMODE <<< "$spec"
  OUT=$IS504_RUNS/$NAME
  mkdir -p "$OUT"
  cp "$LOGDIR/versions.txt" "$OUT/versions.txt"
  echo "[$(date -u +%T)] run $NAME: members $MEMBERS seed $SEED persona $PERSONA high_mode $HIGHMODE"
  before=$(grep -c 'HTTP/1.1" 200' "$LOGDIR/vllm.log" || true)
  IS504_SEED=$SEED IS504_PERSONA=$PERSONA IS504_HIGH_MODE=$HIGHMODE \
    python -u code/run_experiment.py --out "$OUT" --members "$MEMBERS" --workers 16 > "$OUT/run.log" 2>&1
  tail -1 "$OUT/run.log"
  # Record how many requests this job's server answered for this run; zero means the run did not use it.
  after=$(grep -c 'HTTP/1.1" 200' "$LOGDIR/vllm.log" || true)
  echo "port $PORT model $MODEL requests served for $NAME: $((after - before))" | tee "$OUT/served.txt"
  [ $((after - before)) -gt 0 ] || { echo "!! no requests reached this job's server for $NAME"; exit 1; }
  python -u code/analyze.py --run "$OUT" > "$OUT/analysis.log" 2>&1 \
    || { echo "!! analysis failed for $NAME"; tail -20 "$OUT/analysis.log"; }
done
echo "end $(date -u +%FT%TZ)"
