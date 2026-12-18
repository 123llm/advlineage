#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --nodes=1
#SBATCH --gpus=3
#SBATCH -J rev4_j1
#SBATCH --time=06:30:00
# Fourth round, job 1 of 3 (replaces full.sbatch, whose B4 phases could not fit after a 3.8 h FARE run).
#  GPU b: decoding control for every reasoning-style target except GLM-4.1V-Thinking (smokes 338776/338817:
#         it keeps reasoning after a closed think block, 6/8 items hit the 64-token cap)
#  GPU c: white-box APGD on B2 (6 processes) + APGD positive control on B;  GPU d: white-box APGD on B3 (6 processes)
set -uo pipefail
source /path/to/work/rev4/code/env_rev4.sh
R=$R4/run; I=$R4/items_gm.json
mkdir -p $R/logs
IFS=, read -r GB GC GD <<< "${CUDA_VISIBLE_DEVICES}"
echo "GPUs: $GB $GC $GD"
SET="4:100,8:100,32:100,4:500"
NP=6
(
  run_nt() { CUDA_VISIBLE_DEVICES=$GB $PY $C nothink --target $1 --source $2 --eps $3 --root $R > $R/logs/nothink_${1}__${2}.log 2>&1; }
  ( run_nt qwen3vl_4b_thinking qwen3vl_4b_instruct 4,2,8; run_nt octomed_4b qwen3vl_4b_instruct 4; run_nt spatial_ssrl_4b qwen3vl_4b_instruct 4 ) &
  ( run_nt vlaa_thinker_7b qwen25vl_7b 4; run_nt minio3_7b qwen25vl_7b 4; run_nt visionr1_7b qwen25vl_7b 4 ) &
  ( run_nt xreasoner_7b qwen25vl_7b 4; run_nt cosmos_reason1_7b qwen25vl_7b 4; run_nt qwen3vl_8b_thinking qwen25vl_7b 4; run_nt qwen3vl_8b_thinking qwen3vl_4b_instruct 4 ) &
  wait
) &
for pair in "B2:$GC" "B3:$GD"; do
  t=${pair%%:*}; g=${pair##*:}
  for i in $(seq 0 $((NP - 1))); do
    CUDA_VISIBLE_DEVICES=$g timeout 16000 $PY $C attack --target qwen3vl_4b_instruct@$t --tag $t --method apgd --items $I --settings $SET --shard $i/$NP --root $R > $R/logs/att_apgd_${t}_s$i.log 2>&1 &
  done
done
CUDA_VISIBLE_DEVICES=$GC timeout 16000 $PY $C attack --target qwen3vl_4b_instruct --tag B --method apgd --items $I --settings 4:100 --root $R > $R/logs/att_apgd_B.log 2>&1 &
(sleep 1200; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader) &
wait
echo "=== generation finished $(date '+%F %T')"
CUDA_VISIBLE_DEVICES=$GB $PY $C eval --target qwen3vl_4b_instruct@B2 --tag B2 --items $I --root $R > $R/logs/ev_B2.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GD $PY $C eval --target qwen3vl_4b_instruct@B3 --tag B3 --items $I --root $R > $R/logs/ev_B3.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GC $PY $C eval --target qwen3vl_4b_instruct --tag B --items $I --root $R > $R/logs/ev_B.log 2>&1 &
wait
grep -h -E ">>|done:|Error|Traceback" $R/logs/ev_B.log $R/logs/ev_B2.log $R/logs/ev_B3.log $R/logs/nothink_*.log | grep -v "^done: 0 evaluated, 0 files" | tail -60
echo "=== finished $(date '+%F %T')"
