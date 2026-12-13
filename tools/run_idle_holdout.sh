#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

OUT="${1:-results/turbo_v1_idle_holdout.jsonl}"
DELAY="${DELAY:-15}"

echo "[idle-holdout] Output: $OUT"
echo "[idle-holdout] Waiting ${DELAY}s — minimize/hide Antigravity (Cmd+H) or lock screen (Cmd+Ctrl+Q) now..."
sleep "$DELAY"

echo "[idle-holdout] Pre-run GPU utilization:"
ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -oE '"Device Utilization %":[0-9]+' | head -n 4 || true

caffeinate -i ./tools/run_holdout.sh --out "$OUT"

echo "[idle-holdout] Post-run GPU utilization:"
ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -oE '"Device Utilization %":[0-9]+' | head -n 4 || true
afplay /System/Library/Sounds/Glass.aiff 2>/dev/null || true
