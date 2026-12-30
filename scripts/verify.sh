#!/usr/bin/env bash
# Dataset-free quick verification. Usage: bash scripts/verify.sh [--log-dir DIR]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3}"
if ! "$PY" -c 'import numpy' >/dev/null 2>&1; then
  echo "NOT RUN: interpreter '$PY' has no numpy. Install the package requirements first (see README.md)." >&2
  exit 2
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec "$PY" -m cooldown_semantics.verify "$@"
