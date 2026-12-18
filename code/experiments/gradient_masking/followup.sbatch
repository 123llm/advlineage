#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --gpus=1
#SBATCH -J gm_follow
#SBATCH --time=00:30:00
# Follow-up of gm_full (332897), one A100: gm_full finished eps4 T500 (+T100 snapshot) on all items and left
# eps16 T100 at 68/100 (B2) and 72/100 (B3). B2 4 processes + B3 3 processes share the card (~74 GB).
# Follow-up of gm_full (332897): same code, items, seed rule and root dir. Resumable driver: every item whose
# final PNG already exists is skipped, so nothing finished in gm_full is rerun. Completes eps4 T500 (+ its T100
# snapshot) and eps16 T100 for B2 and B3; then evaluates; evaluate_items skips items already in
# a record file, so only the new files are judged.
set -uo pipefail
source /path/to/work/gm_check/code/env_gm.sh
R=$GM/run; I=$GM/items_gm.json; C=$GM/code/gm_check.py
mkdir -p $R/logs
SET="4:500:100,16:100"
for i in 0 1 2 3; do
  timeout 1260 $PY $C attack --target qwen3vl_4b_instruct@B2 --items $I --root $R --settings $SET --shard $i/4 > $R/logs/fu_att_B2_s$i.log 2>&1 &
done
for i in 0 1 2; do
  timeout 1260 $PY $C attack --target qwen3vl_4b_instruct@B3 --items $I --root $R --settings $SET --shard $i/3 > $R/logs/fu_att_B3_s$i.log 2>&1 &
done
wait
echo "=== attacks finished $(date '+%F %T')"
grep -h -E "items$|done in|Error|Traceback|Killed" $R/logs/fu_att_*.log | sort | uniq -c
$PY $C eval --target qwen3vl_4b_instruct@B2 --items $I --root $R > $R/logs/fu_ev_B2.log 2>&1 &
$PY $C eval --target qwen3vl_4b_instruct@B3 --items $I --root $R > $R/logs/fu_ev_B3.log 2>&1 &
wait
grep -h -E ">>|done:|Error|Traceback" $R/logs/fu_ev_*.log
for d in $R/adv/*/*; do echo "$d $(ls $d | wc -l)"; done
wc -l $R/records/*.jsonl
echo "=== finished $(date '+%F %T')"
