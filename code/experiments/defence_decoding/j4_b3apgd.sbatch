#!/usr/bin/env bash
#SBATCH -p <partition>
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH -J rev4_j4
#SBATCH --time=04:00:00
#SBATCH -o /path/to/work/rev4/run/logs/slurm_j4_%j.out
# Fourth round, job 4: white-box APGD on B3 (6 processes on one GPU) and its read-back. J1 (338889) was placed on two
# nodes (2 + 1 GPUs), so its third GPU, which these processes were given, was not visible to the batch script.
set -uo pipefail
source /path/to/work/rev4/code/env_rev4.sh
R=$R4/run; I=$R4/items_gm.json
SET="4:100,8:100,32:100,4:500"
NP=6
for i in $(seq 0 $((NP - 1))); do
  timeout 12000 $PY $C attack --target qwen3vl_4b_instruct@B3 --tag B3 --method apgd --items $I --settings $SET --shard $i/$NP --root $R > $R/logs/att_apgd_B3_s$i.log 2>&1 &
done
wait
echo "=== generation finished $(date '+%F %T')"
$PY $C eval --target qwen3vl_4b_instruct@B3 --tag B3 --items $I --root $R > $R/logs/ev_B3.log 2>&1
grep -h -E ">>|done:|Error|Traceback" $R/logs/ev_B3.log | tail -20
echo "=== finished $(date '+%F %T')"
