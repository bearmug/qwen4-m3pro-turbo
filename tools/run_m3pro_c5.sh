#!/usr/bin/env bash
# Turnkey 1-command Apple M3 Pro (36 GiB) Campaign #5 continuation runner.
# Runs local unit tests, 5C sibling batching (B=1,2,4,8), 5D 24-task ISO+OOD Grill parity,
# 5A gated 2K->4K->8K Medium+Hard ladder (unified Astra+Grok protocol), and 5B schema-constrained
# boundary differential fuzzing — with 0 MiB macOS swap abort guard and tg-notify progress pings.
#
# Usage:
#   ./tools/run_m3pro_c5.sh [--url http://127.0.0.1:8000] [--model-id qwen4-stock] \
#                           [--suite all|5c|grill|ladder|5b] [--k-ladder 1] [--out results/m3pro_c5]
set -euo pipefail

URL="http://127.0.0.1:8000"
MODEL_ID="qwen4-stock"
SUITE="all"
OUT_DIR="results/m3pro_c5_$(date +%Y%m%d_%H%M%S)"
WIDTHS="1,2,4,8"
MAX_TOKS="512"
K_LADDER="1"
N_PER_STRATUM="8"
STRATA="medium,hard"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --batch-widths) WIDTHS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKS="$2"; shift 2 ;;
    --k-ladder) K_LADDER="$2"; shift 2 ;;
    --n-per-stratum) N_PER_STRATUM="$2"; shift 2 ;;
    --strata) STRATA="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p "$OUT_DIR"

notify() {
  if command -v tg-notify >/dev/null 2>&1; then
    tg-notify "$1" || true
  fi
}

echo "=== [1/5] Verifying local unit tests, 3705 fuzzer regression & 24-task Grill oracles ==="
python3 -m unittest discover -s tools/exec_certified -p 'test_*.py' -v
python3 -m unittest tools/rsi_structural_dsl/test_c5_campaign.py -v
python3 tools/rsi_structural_dsl/run_c4_overfit_grill.py --self-test
python3 tools/rsi_structural_dsl/run_c5_campaign.py --self-test

echo "=== [2/5] Checking local server health at $URL ==="
if ! curl -sf "${URL%/}/v1/models" >/dev/null 2>&1 && ! curl -sf "${URL%/}/health" >/dev/null 2>&1; then
  echo "ERROR: No local OpenAI-compatible server responding at $URL." >&2
  echo "Start Stock (operational default) or Swift (matched A/B candidate):" >&2
  echo "  ./build/qwen4_engine --model ./Qwen4-35B-A3B-oQ3e-mtp --model-id $MODEL_ID --serve --host 127.0.0.1 --port 8000" >&2
  echo "or for concurrent B=8 sibling batching:" >&2
  echo "  llama-server -m ./Qwen4-35B-A3B-Q4_K_M.gguf --host 127.0.0.1 --port 8000 -np 8 -c 32768 --alias $MODEL_ID" >&2
  exit 1
fi

if [[ "$SUITE" == "all" || "$SUITE" == "5c" ]]; then
  echo "=== [3/5] Running Campaign #5C Concurrent Sibling Batching (B=$WIDTHS, 0 MiB swap gate) ==="
  python3 tools/rsi_structural_dsl/run_c5_campaign.py \
    --mode 5c \
    --url "$URL" \
    --model-id "$MODEL_ID" \
    --batch-widths "$WIDTHS" \
    --c5c-max-tokens "$MAX_TOKS" \
    --out-dir "$OUT_DIR"
  SUMMARY_5C="$(python3 -c "import json; d=json.load(open('$OUT_DIR/c5c_batching_summary.json')); print(f'[{d.get(\"batch_api\",\"auto\")}] ' + ' | '.join(f'B={r[\"B\"]}:{r[\"aggregate_tok_per_s\"]}t/s({r[\"speedup_vs_b1\"]}x,dSwap=+{r.get(\"swap_delta_mib\",0)}M)' for r in d['results']))")"
  notify "M3 Pro 5C ($MODEL_ID) done: $SUMMARY_5C"
fi

if [[ "$SUITE" == "all" || "$SUITE" == "grill" ]]; then
  echo "=== [4/5] Running Native Apple9 24-Task ISO+OOD Grill Parity (paired greedy, max_new=4096) ==="
  python3 tools/rsi_structural_dsl/run_c5_campaign.py \
    --mode m3pro-grill \
    --url "$URL" \
    --model-id "$MODEL_ID" \
    --think-cap 2048 \
    --max-new 4096 \
    --out-dir "$OUT_DIR"
  SAFE_ID="${MODEL_ID//\//_}"
  SUMMARY_GRILL="$(python3 -c "import json; d=json.load(open('$OUT_DIR/m3pro_grill_${SAFE_ID}.json')); print(f'{d[\"total_pass\"]}/{d[\"n_total\"]} (iso={d[\"iso_pass\"]}/{d[\"iso_n\"]},ood={d[\"ood_pass\"]}/{d[\"ood_n\"]}), think_med={d[\"median_think_tokens\"]}, {d[\"tok_per_s\"]}t/s, {d[\"verif_solves_per_hr\"]}/hr, dSwap=+{d.get(\"swap_delta_peak_mib\",0)}M')")"
  notify "M3 Pro Grill ($MODEL_ID) done: $SUMMARY_GRILL"
fi

if [[ "$SUITE" == "all" || "$SUITE" == "ladder" ]]; then
  echo "=== [5/5] Running Native M3 Pro Gated 2K->4K->8K Ladder (strata=$STRATA, N=$N_PER_STRATUM, K=$K_LADDER) ==="
  python3 tools/rsi_structural_dsl/run_c5_campaign.py \
    --mode m3pro-ladder \
    --url "$URL" \
    --model-id "$MODEL_ID" \
    --strata "$STRATA" \
    --n-per-stratum "$N_PER_STRATUM" \
    --k-ladder "$K_LADDER" \
    --out-dir "$OUT_DIR"
  SAFE_ID="${MODEL_ID//\//_}"
  SUMMARY_LADDER="$(python3 -c "import json; d=json.load(open('$OUT_DIR/m3pro_ladder_${SAFE_ID}.json')); parts=[]; [parts.append(f'{st}:' + ','.join(f'{k}={v[\"S_first_pub_passK\"]}/{v[\"n_tasks\"]}(cap={int(v[\"hit_cap_rate\"]*100)}%,exec={int(v[\"exec_complete_rate\"]*100)}%)' for k,v in sd[\"stages\"].items())) for st,sd in d['strata'].items()]; print(' | '.join(parts))")"
  notify "M3 Pro Ladder ($MODEL_ID) done: $SUMMARY_LADDER"
fi

if [[ "$SUITE" == "all" || "$SUITE" == "5b" ]]; then
  POOLS="$(find "$OUT_DIR" -maxdepth 1 -name 'm3pro_pool_*.json' | sort | paste -sd, -)"
  if [[ -n "$POOLS" ]]; then
    echo "=== [5B] Running Schema-Constrained Boundary Differential Fuzzer Audit over harvested pools ==="
    python3 tools/rsi_structural_dsl/run_c5_campaign.py \
      --mode m3pro-5b \
      --url "$URL" \
      --model-id "$MODEL_ID" \
      --pool-files "$POOLS" \
      --out-dir "$OUT_DIR"
    notify "M3 Pro 5B boundary fuzzer ($MODEL_ID) complete -> $OUT_DIR"
  fi
fi

echo "=== Campaign #5 M3 Pro suite ($SUITE) complete -> $OUT_DIR ==="
