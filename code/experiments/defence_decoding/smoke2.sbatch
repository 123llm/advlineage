#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --gpus=1
#SBATCH -J rev4_smoke2
#SBATCH --time=00:30:00
# Second smoke after 338776: FARE eps cast fix and the GLM no-think prefill; writes under rev4/smoke2 only.
set -uo pipefail
source /path/to/work/rev4/code/env_rev4.sh
S=$R4/smoke2; I=$R4/items_gm.json
export ADVLIN_RESULTS=$S/results_tree
mkdir -p $S/logs
$PY $C nothink --target glm41v_9b_thinking --source qwen3vl_4b_instruct --eps 4 --limit 8 --root $S > $S/logs/nothink_glm.log 2>&1
$PY $C fare --out $S/ckpt/B4s.safetensors --steps 3 --batch 2 --log-every 1 --root $S > $S/logs/fare.log 2>&1
B4S="qwen3vl_4b_instruct@file:$S/ckpt/B4s.safetensors"
$PY $C clean --target "$B4S" --tag B4s --limit 6 --root $S > $S/logs/clean_b4s.log 2>&1
$PY $C blind --target "$B4S" --tag B4s --eps 4 --root $S > $S/logs/blind_b4s.log 2>&1
$PY $C attack --target "$B4S" --tag B4s --method pgd --items $I --settings 4:10 --limit 2 --root $S > $S/logs/att_pgd_b4s.log 2>&1
$PY $C attack --target "$B4S" --tag B4s --method apgd --items $I --settings 4:10 --limit 2 --root $S > $S/logs/att_apgd_b4s.log 2>&1
$PY $C eval --target "$B4S" --tag B4s --items $I --root $S > $S/logs/ev_b4s.log 2>&1
grep -h -E "prompt tail|prefill|done:|saved|step [0-9]|final loss|Error|Traceback|>>|fare\]" $S/logs/*.log | tail -60
python3 - $S <<'PY'
import json,sys,glob
for f in glob.glob(sys.argv[1]+'/records/nothink/clean__*.jsonl'):
    for l in open(f):
        r=json.loads(l); print(repr(r['output'][:120]), r['parsed'], r['correct'], r.get('hit_max'))
PY
echo "=== finished $(date '+%F %T')"
