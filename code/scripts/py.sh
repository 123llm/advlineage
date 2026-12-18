#!/usr/bin/env bash
# Run python with the project on PYTHONPATH:  bash scripts/py.sh -m advlineage.data.index stats
# The interpreter comes from configs/remote.yaml-independent defaults: $ADVLIN_PY, else the project venv, else LVLM2's venv.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [ -n "${ADVLIN_PY:-}" ]; then PY="$ADVLIN_PY"
elif [ -x "$ROOT/venv/bin/python" ]; then PY="$ROOT/venv/bin/python"
else PY="python3"; fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" TOKENIZERS_PARALLELISM=false
exec "$PY" "$@"
