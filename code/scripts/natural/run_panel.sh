#!/usr/bin/env bash
# Clean responses on the frozen natural-error panel, one target after another, on this machine's GPU.
#
#   bash scripts/natural/run_panel.sh scripts/natural/targets_4080.txt
#
# Records go to $ADVLIN_RESULTS (results_natural by default), never into the main results tree: the unit is
# self-contained, so that its records are all produced on one kind of GPU (master prompt, compute rule 1).
# Each target is resumable - evaluate.py skips items already in its file - so the script can be re-run.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

LIST="${1:-scripts/natural/targets_4080.txt}"
export ADVLIN_RESULTS="${ADVLIN_RESULTS:-$ROOT/results_natural}"
PANEL="$ROOT/configs/natural_panel.json"
QA=mme_realworld_lite,vstar,hr_bench,mathvista,vrsbench,rsvqa_lr,earthvqa
LOGS="$ADVLIN_RESULTS/logs"
mkdir -p "$LOGS"
STATUS="$ADVLIN_RESULTS/status.tsv"

echo "panel $PANEL -> $ADVLIN_RESULTS   $(date -Is)" | tee -a "$STATUS"
while read -r T; do
  [ -z "$T" ] && continue
  case "$T" in \#*) continue ;; esac
  echo "=== $T   $(date -Is)"
  start=$(date +%s)
  bash scripts/py.sh -m advlineage.run.evaluate \
      --target "$T" --clean --split test --datasets "$QA" --items-file "$PANEL" \
      > "$LOGS/$T.log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - start ))
  n=$(wc -l < "$ADVLIN_RESULTS/items/clean__${T//:/+}.jsonl" 2>/dev/null || echo 0)
  printf '%s\t%s\trc=%d\t%ds\t%s items\n' "$(date -Is)" "$T" "$rc" "$secs" "$n" | tee -a "$STATUS"
  if [ $rc -ne 0 ]; then echo "    failed, see $LOGS/$T.log (continuing with the next target)"; fi
done < "$LIST"
echo "all targets done   $(date -Is)" | tee -a "$STATUS"
