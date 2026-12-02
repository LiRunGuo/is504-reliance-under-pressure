#!/bin/bash
# One-time setup on the Yokota login node: the analysis environment and the folders for runs and logs.
# The login node only installs here; the experiment and the analysis run as ybatch jobs (run_study.sh).
# Usage (login node): bash scripts/yokota/setup.sh
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
mkdir -p "$IS504_RUNS" "$IS504_LOGS" "$UV_CACHE_DIR" "$MPLCONFIGDIR"
if [ ! -x "$IS504_ENV/bin/python" ]; then
  echo ">> create venv $IS504_ENV"
  uv venv -q -p 3.12 "$IS504_ENV"
fi
echo ">> install requirements"
uv pip install -q -p "$IS504_ENV/bin/python" -r "$IS504_CODE/requirements.txt"
"$IS504_ENV/bin/python" -c "import numpy, pandas, scipy, statsmodels, matplotlib as m; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__, '| statsmodels', statsmodels.__version__, '| matplotlib', m.__version__)"
echo ">> vLLM server environment: $IS504_VLLM_ENV"
"$IS504_VLLM_ENV/bin/python" -c "import vllm; print('vllm', vllm.__version__)" 2>/dev/null || echo "!! vLLM not importable from $IS504_VLLM_ENV"
echo ">> model weights: $(ls -d "$IS504_MODELS"/Qwen2.5-7B-Instruct 2>/dev/null || echo MISSING)"
