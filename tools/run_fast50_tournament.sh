#!/usr/bin/env bash
# Sealed fast_50 tournament on the NEW binary, idle GPU, strictly serial (runner spawns/stops its own server).
set -uo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"
PY="${PY:-python3}"
R3="${R3:-$REPO_DIR/artifacts/distill_r3/mtp_override.safetensors}"
ST="${ST:-$REPO_DIR/artifacts/shorter_think_lora/lora_r16.safetensors}"
SW="${SW:-$REPO_DIR/artifacts/swift_delta/swift_attn_q8_g64_override.safetensors}"
AC="${AC:-$REPO_DIR/artifacts/atomicchat_pi_lora/lora_r8.safetensors}"
OUT=results/fast50_tournament; mkdir -p $OUT
run() { # name, env...
  local name=$1; shift
  echo "[tourney] $name  gpu=$(ioreg -r -d 1 -w 0 -c IOAccelerator | grep -oE '"Device Utilization %"=[0-9]+' | head -1)"
  env "$@" $PY evals/run_phase2_eval.py --suite fast --backend turbo --mtp-override "$R3" --out $OUT/$name.jsonl > $OUT/$name.log 2>&1
  tail -8 $OUT/$name.log
}
run base_nolora       X=1
run shorter_think_s2  QWEN4_LORA_PATH=$ST QWEN4_LORA_SCALE=2.0
run swift_q8g64       QWEN4_ATTN_OVERRIDE=$SW
run atomicchat_pi     QWEN4_LORA_PATH=$AC
echo "[tourney] done"
