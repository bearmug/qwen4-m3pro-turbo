#!/usr/bin/env bash
# Turnkey 1-command Apple M3 Pro (36 GiB) Campaign #5C + local validation runner.
# Usage:
#   ./tools/run_m3pro_c5.sh [--url http://127.0.0.1:8000] [--model-id qwen4-35b-a3b-turbo] [--out results/m3pro_c5]
set -euo pipefail

URL="http://127.0.0.1:8000"
MODEL_ID="qwen4-35b-a3b-turbo"
OUT_DIR="results/m3pro_c5_$(date +%Y%m%d_%H%M%S)"
WIDTHS="1,2,4,8"
MAX_TOKS="512"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --batch-widths) WIDTHS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p "$OUT_DIR"

echo "=== [1/4] Verifying local unit tests & 24-task Overfit Grill oracles ==="
python3 -m unittest discover -s tools/exec_certified -p 'test_*.py' -v
python3 -m unittest tools/rsi_structural_dsl/test_c5_campaign.py -v
python3 tools/rsi_structural_dsl/run_c4_overfit_grill.py --self-test
python3 tools/rsi_structural_dsl/run_c5_campaign.py --self-test

echo "=== [2/4] Checking local server health at $URL ==="
if ! curl -sf "${URL%/}/v1/models" >/dev/null 2>&1 && ! curl -sf "${URL%/}/health" >/dev/null 2>&1; then
  echo "ERROR: No local OpenAI-compatible server responding at $URL." >&2
  echo "Start Stock (operational default) or Swift (matched A/B candidate):" >&2
  echo "  ./build/qwen4_engine --model ./Qwen4-35B-A3B-oQ3e-mtp --model-id $MODEL_ID --serve --host 127.0.0.1 --port 8000" >&2
  echo "or for concurrent B=8 sibling batching:" >&2
  echo "  llama-server -m ./Qwen4-35B-A3B-Q4_K_M.gguf --host 127.0.0.1 --port 8000 -np 8 -c 32768 --alias $MODEL_ID" >&2
  exit 1
fi

echo "=== [3/4] Running Campaign #5C Concurrent Sibling Batching (B=$WIDTHS, 0 MiB swap gate) ==="
python3 tools/rsi_structural_dsl/run_c5_campaign.py \
  --mode 5c \
  --url "$URL" \
  --model-id "$MODEL_ID" \
  --batch-widths "$WIDTHS" \
  --c5c-max-tokens "$MAX_TOKS" \
  --out-dir "$OUT_DIR"

echo "=== [4/4] Campaign #5C complete -> $OUT_DIR/c5c_batching_summary.json ==="
if command -v tg-notify >/dev/null 2>&1; then
  SUMMARY="$(python3 -c "import json; d=json.load(open('$OUT_DIR/c5c_batching_summary.json')); print(' | '.join(f'B={r[\"B\"]}:{r[\"aggregate_tok_per_s\"]}t/s({r[\"speedup_vs_b1\"]}x,swap={r[\"swap_after_mib\"]}M)' for r in d['results']))")"
  tg-notify "M3 Pro Campaign #5C ($MODEL_ID) done: $SUMMARY" || true
fi
