#!/usr/bin/env bash
# Environment of the project's jobs (scripts/px/server/env.sh) WITHOUT its EXIT trap (feed.sh would submit
# queued project jobs). Same interpreter / packages / offline flags / machine paths.
export PX_ROOT=/path/to/work
export GM=$PX_ROOT/gm_check
export ADVLIN_MACHINE=cluster
export ADVLIN_RESULTS=$GM/results_tree          # nothing may be written into LVLM3/results
export HF_HOME="$PX_ROOT/hf_home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONPATH=$PX_ROOT/LVLM3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=$PX_ROOT/venv/bin/python
cd "$GM"
echo "[env] $(hostname) $(date '+%F %T') job=${SLURM_JOB_ID:-none} gpus=${CUDA_VISIBLE_DEVICES:-?} cpus=$(nproc)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null
