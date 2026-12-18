#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH -J rev4_j2
#SBATCH --time=05:00:00
# Fourth round, job 2 of 3: FARE fine-tune B4 (2000 steps, batch 8; ~1.7 s/step at batch 2 in smoke 338817),
# then clean answers of B4 on reference B's test items and B4 read on the MAIN pgd files of B (e4, e2, e8).
set -uo pipefail
source /path/to/work/rev4/code/env_rev4.sh
R=$R4/run
mkdir -p $R/logs $R/ckpt
B4=$R/ckpt/B4_fare.safetensors
B4T="qwen3vl_4b_instruct@file:$B4"
[ -f $B4 ] || $PY $C fare --out $B4 --steps 2000 --batch 8 --log-every 50 --root $R > $R/logs/fare.log 2>&1 || exit 1
$PY $C clean --target "$B4T" --tag B4 --root $R > $R/logs/clean_B4.log 2>&1 || exit 1
$PY $C blind --target "$B4T" --tag B4 --eps 4,2,8 --root $R > $R/logs/blind_B4.log 2>&1
grep -h -E "step|saved|done:|Error|Traceback" $R/logs/fare.log $R/logs/clean_B4.log $R/logs/blind_B4.log | tail -50
echo "=== finished $(date '+%F %T')"
