#!/usr/bin/env bash
# CPU unit tests (no GPU, no model weights):  bash scripts/run_tests.sh [pytest args]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=""
if bash "$ROOT/scripts/py.sh" -c "import pytest" 2>/dev/null; then
  exec bash "$ROOT/scripts/py.sh" -m pytest -q -p no:cacheprovider "$ROOT/tests" "$@"
else
  exec bash "$ROOT/scripts/py.sh" "$ROOT/tests/_run_plain.py"
fi
