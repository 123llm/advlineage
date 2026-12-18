#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --gpus=1
#SBATCH -J gm_smoke
#SBATCH --time=00:30:00
# Smoke test: 2 items per process, 6 processes on one card (also measures the throughput at 6 processes).
#  direct: B/B2/B3 eps4 T100 (setting 1; B compared with the project MAIN pgd files), B2/B3 eps32 T100;  snap: B2 eps4 T150 with a snapshot at 100,
#  compared pixel by pixel with the direct T100 files (validates deriving T100 from the T500 run).
set -uo pipefail
source /path/to/work/gm_check/code/env_gm.sh
S=$GM/smoke; I=$GM/items_gm.json; C=$GM/code/gm_check.py
mkdir -p $S/logs
run() { local name=$1; shift; $PY $C "$@" --items $I --limit 2 > $S/logs/$name.log 2>&1 & }
run B2_e4   attack --target qwen3vl_4b_instruct@B2 --root $S/direct --settings 4:100
run B2_snap attack --target qwen3vl_4b_instruct@B2 --root $S/snap   --settings 4:150:100
run B3_e4   attack --target qwen3vl_4b_instruct@B3 --root $S/direct --settings 4:100
run B_e4    attack --target qwen3vl_4b_instruct    --root $S/direct --settings 4:100
run B2_e32  attack --target qwen3vl_4b_instruct@B2 --root $S/direct --settings 32:100
run B3_e32  attack --target qwen3vl_4b_instruct@B3 --root $S/direct --settings 32:100
(sleep 150; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; top -bn1 | head -n 15) &
wait
echo "=== attacks finished $(date '+%F %T')"
$PY - <<'PY'
import glob, os, numpy as np
from PIL import Image
S = os.environ["GM"] + "/smoke"
for p in sorted(glob.glob(S + "/snap/adv/B2/e4_T100/*.png")):
    q = p.replace("/snap/", "/direct/")
    a, b = np.asarray(Image.open(p)).astype(int), np.asarray(Image.open(q)).astype(int)
    print("snapshot vs direct", os.path.basename(p), "pixels differing:", int((a != b).sum()), "max abs diff:", int(np.abs(a - b).max()))
M = "/path/to/work/advlineage/code/adv/MAIN/pgd/qwen3vl_4b_instruct/O1_e4/"
for p in sorted(glob.glob(S + "/direct/adv/B/e4_T100/*.png")):
    q = M + os.path.basename(p)
    a, b = np.asarray(Image.open(p)).astype(int), np.asarray(Image.open(q)).astype(int)
    print("gm_check B e4 T100 vs project MAIN pgd O1_e4", os.path.basename(p), "pixels differing:", int((a != b).sum()), "max abs diff:", int(np.abs(a - b).max()))
PY
$PY $C eval --target qwen3vl_4b_instruct@B2 --items $I --root $S/direct > $S/logs/ev_B2.log 2>&1 &
$PY $C eval --target qwen3vl_4b_instruct@B3 --items $I --root $S/direct > $S/logs/ev_B3.log 2>&1 &
$PY $C eval --target qwen3vl_4b_instruct    --items $I --root $S/direct > $S/logs/ev_B.log 2>&1 &
$PY $C eval --target qwen3vl_4b_instruct@B2 --items $I --root $S/snap   > $S/logs/ev_B2snap.log 2>&1 &
wait
grep -h -E "s/item|done|Error|error" $S/logs/*.log | tail -n 60
for f in $S/direct/records/*.jsonl $S/snap/records/*.jsonl; do echo "== $f"; cut -c1-300 "$f"; done
echo "=== finished $(date '+%F %T')"
