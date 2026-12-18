#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH -J rev4_j3
#SBATCH --time=06:00:00
# Fourth round, job 3 of 3 (submitted with --dependency=afterok:<job 2>): white-box PGD (GPU a) and APGD (GPU b)
# on the FARE checkpoint B4, 6 processes each, then every B4 attack output is read back on B4.
set -uo pipefail
source /path/to/work/rev4/code/env_rev4.sh
R=$R4/run; I=$R4/items_gm.json
IFS=, read -r GA GB <<< "${CUDA_VISIBLE_DEVICES}"
B4=$R/ckpt/B4_fare.safetensors
B4T="qwen3vl_4b_instruct@file:$B4"
[ -f $B4 ] && [ -s $R/records/clean__B4.jsonl ] || { echo "B4 or its clean records missing"; exit 1; }
SET="4:100,8:100,32:100,4:500"
NP=6
for pair in "pgd:$GA" "apgd:$GB"; do
  m=${pair%%:*}; g=${pair##*:}
  for i in $(seq 0 $((NP - 1))); do
    CUDA_VISIBLE_DEVICES=$g timeout 16000 $PY $C attack --target "$B4T" --tag B4 --method $m --items $I --settings $SET --shard $i/$NP --root $R > $R/logs/att_${m}_B4_s$i.log 2>&1 &
  done
done
wait
echo "=== generation finished $(date '+%F %T')"
CUDA_VISIBLE_DEVICES=$GA $PY $C eval --target "$B4T" --tag B4 --items $I --root $R > $R/logs/ev_B4.log 2>&1
grep -h -E ">>|done:|Error|Traceback" $R/logs/ev_B4.log | tail -30
du -sh $R/adv $R/records 2>/dev/null
echo "=== finished $(date '+%F %T')"
