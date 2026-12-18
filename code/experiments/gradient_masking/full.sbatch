#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --gpus=2
#SBATCH -J gm_full
#SBATCH --time=02:25:00
# Gradient-masking check, full run (one job, two A100s).
#  GPU a: B2, 6 processes; GPU b: B3, 6 processes; each GPU also one process of the positive control B (eps 32, half
#  of B's items each). Setting order per process (most diagnostic first): eps32 T100, eps8 T100, eps4 T500 (+ the
#  T100 snapshot = setting 1), eps16 T100. B at eps 4 and 8 comes from the project's MAIN pgd records (same code,
#  same seed rule, same items). Attack phase capped at 2 h 12 min so that the evaluation always runs inside --time.
set -uo pipefail
source /path/to/work/gm_check/code/env_gm.sh
R=$GM/run; I=$GM/items_gm.json; C=$GM/code/gm_check.py
mkdir -p $R/logs
IFS=, read -r GA GB <<< "${CUDA_VISIBLE_DEVICES}"
echo "GPUs: $GA $GB"
NP=6
SET="32:100,8:100,4:500:100,16:100"
for i in $(seq 0 $((NP - 1))); do
  CUDA_VISIBLE_DEVICES=$GA timeout 7920 $PY $C attack --target qwen3vl_4b_instruct@B2 --items $I --root $R --settings $SET --shard $i/$NP > $R/logs/att_B2_s$i.log 2>&1 &
  CUDA_VISIBLE_DEVICES=$GB timeout 7920 $PY $C attack --target qwen3vl_4b_instruct@B3 --items $I --root $R --settings $SET --shard $i/$NP > $R/logs/att_B3_s$i.log 2>&1 &
done
CUDA_VISIBLE_DEVICES=$GA timeout 7920 $PY $C attack --target qwen3vl_4b_instruct --items $I --root $R --settings 32:100 --shard 0/2 > $R/logs/att_B_s0.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GB timeout 7920 $PY $C attack --target qwen3vl_4b_instruct --items $I --root $R --settings 32:100 --shard 1/2 > $R/logs/att_B_s1.log 2>&1 &
(sleep 900; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader) &
wait
echo "=== attacks finished $(date '+%F %T')"
grep -h -E "done in|Error|Traceback|Killed" $R/logs/att_*.log | sort | uniq -c
CUDA_VISIBLE_DEVICES=$GA $PY $C eval --target qwen3vl_4b_instruct@B2 --items $I --root $R > $R/logs/ev_B2.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GB $PY $C eval --target qwen3vl_4b_instruct@B3 --items $I --root $R > $R/logs/ev_B3.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GA $PY $C eval --target qwen3vl_4b_instruct    --items $I --root $R > $R/logs/ev_B.log 2>&1 &
wait
grep -h -E ">>|done:|Error|Traceback" $R/logs/ev_*.log
du -sh $R/adv $R/meta $R/records
echo "=== finished $(date '+%F %T')"
