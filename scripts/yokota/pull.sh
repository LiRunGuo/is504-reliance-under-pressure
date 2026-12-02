#!/bin/bash
# Local: copy a finished run (logs, decision records, transcripts, tables, figures) from Yokota into output/.
# Weights, the Python environments and the vLLM server stay on the cluster.
# Usage (local, from the project folder): scripts/yokota/pull.sh [run_name]   (default: main)
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=${1:-main}
SRC=yokota_runguoli:workspace/runs/is504-reliance/$RUN
DST=output/$RUN
mkdir -p "$DST"
rsync -av --exclude='vllm.log' "$SRC/" "$DST/"
echo "pulled $RUN -> $DST"
