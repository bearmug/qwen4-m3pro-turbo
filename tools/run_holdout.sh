#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="/opt/homebrew/Cellar/omlx/0.8.6rc1/libexec/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi
exec "$PY" "$SCRIPT_DIR/run_holdout.py" "$@"
