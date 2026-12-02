# Paths for the IS 504 reliance study on Yokota. Source it from anywhere; it does not change the working directory.
# Code is a git checkout in $IS504_CODE; the Python environment, the model weights, the run outputs and the job
# logs live in the shared workspace folders, never in git.
export ROOT=$HOME/workspace
export PROJ=is504-reliance
export PATH=$HOME/.local/bin:$PATH
export IS504_CODE=$ROOT/projects/$PROJ
export IS504_ENV=$ROOT/envs/$PROJ                       # analysis and orchestration (numpy, pandas, statsmodels)
export IS504_VLLM_ENV=${IS504_VLLM_ENV:-$ROOT/envs/vllm58013}   # vLLM server (existing shared env on this login node)
export IS504_MODELS=$ROOT/models
export IS504_RUNS=$ROOT/runs/$PROJ
export IS504_LOGS=$ROOT/logs/$PROJ
export UV_CACHE_DIR=$ROOT/cache/uv
export MPLCONFIGDIR=$ROOT/cache/matplotlib MPLBACKEND=Agg
if [ -f "$IS504_ENV/bin/activate" ]; then source "$IS504_ENV/bin/activate"; fi
