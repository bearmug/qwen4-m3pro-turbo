#!/usr/bin/env bash
# A/B (baseline = legacy kernels vs new = sparse GQA-8 prefill + MTP cache-only catch-up) on an IDLE GPU.
# Usage: DELAY=30 ./tools/run_ab_idle.sh   then hide Antigravity (Cmd+H) / lock screen (Cmd+Ctrl+Q) and wait.
# Strictly serial; aborts a step's timing validity note if GPU utilization is > MAXUTIL before it starts.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"
export QWEN4_MODEL_DIR="${QWEN4_MODEL_DIR:-$REPO_DIR/models/qwen4-oq3e-text-mtp}"
export QWEN4_GOLDEN_DIR="${QWEN4_GOLDEN_DIR:-$REPO_DIR/golden_ref}"
export QWEN4_GOLDEN_FP32_DIR="${QWEN4_GOLDEN_FP32_DIR:-$REPO_DIR/golden_ref_fp32}"
R3="${R3:-$REPO_DIR/artifacts/distill_r3/mtp_override.safetensors}"
DELAY="${DELAY:-30}"
MAXUTIL="${MAXUTIL:-12}"
OUT="results/ab_idle_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"

echo "[ab] waiting ${DELAY}s: hide Antigravity (Cmd+H) or lock the screen (Cmd+Ctrl+Q) now..."
sleep "$DELAY"
util() { ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -oE '"Device Utilization %"=[0-9]+' | head -n1 | grep -oE '[0-9]+$' || echo 99; }

BASE_ENV=(QWEN4_NO_SPARSE_GQA8=1 QWEN4_NO_MTP_CACHE_ONLY=1)
run() { # name, env..., -- cmd...
  local name="$1"; shift
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local u; u=$(util)
  echo "[ab] $name  (pre GPU util ${u}%)"
  echo "pre_gpu_util=${u}" > "$OUT/$name.log"
  env "${envs[@]}" caffeinate -i "$@" >> "$OUT/$name.log" 2>&1
  echo "rc=$?" >> "$OUT/$name.log"
  echo "post_gpu_util=$(util)" >> "$OUT/$name.log"
}

run "b4_prof_base" "${BASE_ENV[@]}" QWEN4_MTP_OVERRIDE="$R3" -- ./build/bench_b4_profile
run "b4_prof_new"  QWEN4_MTP_OVERRIDE="$R3" -- ./build/bench_b4_profile
for round in 1 2; do
  run "mtp_accept_base_r$round" "${BASE_ENV[@]}" QWEN4_MTP_OVERRIDE="$R3" -- ./build/test_mtp_accept
  run "mtp_accept_new_r$round"  QWEN4_MTP_OVERRIDE="$R3" -- ./build/test_mtp_accept
done
run "prefill_base" "${BASE_ENV[@]}" QWEN4_MTP_OVERRIDE="$R3" -- ./build/bench_prefill
run "prefill_new"  QWEN4_MTP_OVERRIDE="$R3" -- ./build/bench_prefill
for L in 4096 8192 32768; do
  CTX=$((L + 4096))
  run "longctx_${L}_base" "${BASE_ENV[@]}" -- ./build/bench_longctx --ctx "$CTX" --synthetic "$L" --decode 64 --mtp-override "$R3"
  run "longctx_${L}_new"  -- ./build/bench_longctx --ctx "$CTX" --synthetic "$L" --decode 64 --mtp-override "$R3"
done
echo "[ab] done -> $OUT"
afplay /System/Library/Sounds/Glass.aiff 2>/dev/null || true
