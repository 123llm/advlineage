#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --gpus=1
#SBATCH -J rev4_smoke
#SBATCH --time=00:45:00
# Smoke test of every rev4 command on a few items; writes under rev4/smoke only.
set -uo pipefail
source /path/to/work/rev4/code/env_rev4.sh
S=$R4/smoke; I=$R4/items_gm.json
export ADVLIN_RESULTS=$S/results_tree
mkdir -p $S/logs
$PY $C nothink --target qwen3vl_4b_thinking --source qwen3vl_4b_instruct --eps 4 --limit 6 --root $S > $S/logs/nothink_4bt.log 2>&1
$PY $C nothink --target vlaa_thinker_7b --source qwen25vl_7b --eps 4 --limit 6 --root $S > $S/logs/nothink_vlaa.log 2>&1
$PY $C nothink --target glm41v_9b_thinking --source qwen3vl_4b_instruct --eps 4 --limit 4 --root $S > $S/logs/nothink_glm.log 2>&1
$PY $C fare --out $S/ckpt/B4s.safetensors --steps 3 --batch 2 --log-every 1 --root $S > $S/logs/fare.log 2>&1
B4S="qwen3vl_4b_instruct@file:$S/ckpt/B4s.safetensors"
$PY $C clean --target "$B4S" --tag B4s --limit 6 --root $S > $S/logs/clean_b4s.log 2>&1
$PY $C blind --target "$B4S" --tag B4s --eps 4 --root $S > $S/logs/blind_b4s.log 2>&1 &
BL=$!
$PY $C attack --target "$B4S" --tag B4s --method pgd --items $I --settings 4:10 --limit 2 --root $S > $S/logs/att_pgd_b4s.log 2>&1
$PY $C attack --target qwen3vl_4b_instruct@B3 --tag B3 --method apgd --items $I --settings 4:30 --limit 2 --root $S > $S/logs/att_apgd_b3.log 2>&1
$PY $C attack --target qwen3vl_4b_instruct --tag B --method apgd --items $I --settings 4:30 --limit 2 --root $S > $S/logs/att_apgd_b.log 2>&1
wait $BL
$PY $C eval --target qwen3vl_4b_instruct@B3 --tag B3 --items $I --root $S > $S/logs/ev_b3.log 2>&1
$PY $C eval --target qwen3vl_4b_instruct --tag B --items $I --root $S > $S/logs/ev_b.log 2>&1
grep -h -E "prompt tail|done:|saved|step [0-9]|final loss|Error|Traceback|>>" $S/logs/*.log | tail -60
echo "=== finished $(date '+%F %T')"
