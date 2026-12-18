#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --gpus=4
#SBATCH -J rev4_full
#SBATCH --time=06:30:00
# Fourth-round experiments on four A100s (one job, account <account>).
#  GPU a: FARE fine-tune B4 -> clean answers of B4 on reference B's test items -> B4 read on the MAIN pgd files of B
#         (e2/e4/e8) -> white-box PGD on B4 (6 processes)
#  GPU b: decoding control for every reasoning-style target (3 processes) -> white-box APGD on B4 once FARE is saved
#  GPU c: white-box APGD on B2 (6 processes) + APGD positive control on B;  GPU d: white-box APGD on B3 (6 processes)
#  then every attack output is evaluated. Attack phases are capped so that the evaluations fit inside --time.
set -uo pipefail
source /path/to/work/rev4/code/env_rev4.sh
R=$R4/run; I=$R4/items_gm.json
mkdir -p $R/logs $R/ckpt
IFS=, read -r GA GB GC GD <<< "${CUDA_VISIBLE_DEVICES}"
echo "GPUs: $GA $GB $GC $GD"
B4=$R/ckpt/B4_fare.safetensors
B4T="qwen3vl_4b_instruct@file:$B4"
SET="4:100,8:100,32:100,4:500"
NP=6

# ---------------- GPU a
(
  [ -f $B4 ] || CUDA_VISIBLE_DEVICES=$GA $PY $C fare --out $B4 --steps 2000 --batch 8 --root $R > $R/logs/fare.log 2>&1
  CUDA_VISIBLE_DEVICES=$GA $PY $C clean --target "$B4T" --tag B4 --root $R > $R/logs/clean_B4.log 2>&1
  CUDA_VISIBLE_DEVICES=$GA $PY $C blind --target "$B4T" --tag B4 --eps 4,2,8 --root $R > $R/logs/blind_B4.log 2>&1 &
  for i in $(seq 0 $((NP - 1))); do
    CUDA_VISIBLE_DEVICES=$GA timeout 12600 $PY $C attack --target "$B4T" --tag B4 --method pgd --items $I --settings $SET --shard $i/$NP --root $R > $R/logs/att_pgd_B4_s$i.log 2>&1 &
  done
  wait
) &
PA=$!

# ---------------- GPU b
(
  run_nt() { CUDA_VISIBLE_DEVICES=$GB $PY $C nothink --target $1 --source $2 --eps $3 --root $R > $R/logs/nothink_${1}__${2}.log 2>&1; }
  ( run_nt qwen3vl_4b_thinking qwen3vl_4b_instruct 4,2,8; run_nt octomed_4b qwen3vl_4b_instruct 4; run_nt spatial_ssrl_4b qwen3vl_4b_instruct 4; run_nt qwen3vl_8b_thinking qwen3vl_4b_instruct 4 ) &
  ( run_nt vlaa_thinker_7b qwen25vl_7b 4; run_nt minio3_7b qwen25vl_7b 4; run_nt visionr1_7b qwen25vl_7b 4; run_nt qwen3vl_8b_thinking qwen25vl_7b 4 ) &
  ( run_nt xreasoner_7b qwen25vl_7b 4; run_nt cosmos_reason1_7b qwen25vl_7b 4; run_nt glm41v_9b_thinking qwen25vl_7b 4; run_nt glm41v_9b_thinking qwen3vl_4b_instruct 4 ) &
  wait
  while [ ! -f $B4 ] || [ ! -s $R/records/clean__B4.jsonl ]; do sleep 60; done
  for i in $(seq 0 $((NP - 1))); do
    CUDA_VISIBLE_DEVICES=$GB timeout 12600 $PY $C attack --target "$B4T" --tag B4 --method apgd --items $I --settings $SET --shard $i/$NP --root $R > $R/logs/att_apgd_B4_s$i.log 2>&1 &
  done
  wait
) &
PB=$!

# ---------------- GPU c / d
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
grep -h -E "saved|done:|Error|Traceback|Killed" $R/logs/*.log | sort | uniq -c | head -40
CUDA_VISIBLE_DEVICES=$GA $PY $C eval --target "$B4T" --tag B4 --items $I --root $R > $R/logs/ev_B4.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GB $PY $C eval --target qwen3vl_4b_instruct@B2 --tag B2 --items $I --root $R > $R/logs/ev_B2.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GD $PY $C eval --target qwen3vl_4b_instruct@B3 --tag B3 --items $I --root $R > $R/logs/ev_B3.log 2>&1 &
CUDA_VISIBLE_DEVICES=$GC $PY $C eval --target qwen3vl_4b_instruct --tag B --items $I --root $R > $R/logs/ev_B.log 2>&1 &
wait
grep -h -E ">>|done:|Error|Traceback" $R/logs/ev_*.log
du -sh $R/adv $R/records 2>/dev/null
echo "=== finished $(date '+%F %T')"
