#!/usr/bin/env python3
"""Chained Colab GPU runner for Meta-10x Experiment 1 (GDN Replay) + Experiment 2 (Batch MoE Sharing).

Waits cleanly for `ab-overnight` to complete and stop its Colab session, then:
1. Allocates a fresh Colab L4 or A100 (retrying every 10 min if needed, up to 10h).
2. Uploads the minimal repo files and runs:
   - Experiment 1 (`tools/gdn_replay/colab_replay_screen.py`, stock oQ3e, 24 prompts + 8 edit-leak pairs)
   - Experiment 2 (`tools/batch_expert_share/colab_batch_share_screen.py`, stock oQ3e, B=2,4,8 x 128 steps)
3. Downloads both raw JSON reports into `qwen4-m3pro-turbo/results/`.
4. ALWAYS calls `colab stop --all` in `finally:` (hard 2.0h active GPU cap <= 12 CU).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/home/antigravity/qwen4-m3pro-turbo")
AB_DONE = Path("/home/antigravity/local-frontier-lab/runs/FINAL_SUMMARY.json")
OUT_LOCAL = REPO / "results"
STATUS_FILE = OUT_LOCAL / "meta10x_chain_status.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{now_iso()}] [meta10x] {msg}", flush=True)


def save_status(**kw) -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    d = json.loads(STATUS_FILE.read_text()) if STATUS_FILE.exists() else {}
    d.update(kw)
    d["updated_at"] = now_iso()
    STATUS_FILE.write_text(json.dumps(d, indent=2), encoding="utf-8")


def ab_tmux_alive() -> bool:
    p = subprocess.run(["tmux", "has-session", "-t", "ab-overnight"], capture_output=True)
    return p.returncode == 0


def wait_for_ab_overnight() -> None:
    save_status(state="waiting_for_ab_overnight")
    while ab_tmux_alive() and not AB_DONE.exists():
        log("Waiting for tmux `ab-overnight` to finish Track A + B and release Colab L4...")
        time.sleep(60)
    time.sleep(15)
    log("`ab-overnight` finished! Proceeding to Meta-10x Exp 1 + Exp 2.")


def allocate_gpu(session: str, gpus=("A100", "L4"), max_wait_h: float = 10.0) -> str | None:
    deadline = time.monotonic() + max_wait_h * 3600.0
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        save_status(state="probing_gpu", attempt=attempt)
        for gpu in gpus:
            log(f"Attempt {attempt}: probing Colab {gpu}...")
            try:
                p = subprocess.run(["colab", "new", "-s", session, "--gpu", gpu], capture_output=True, text=True, timeout=55)
                if p.returncode == 0:
                    log(f"ALLOCATED Colab {gpu} session '{session}'!")
                    return gpu
            except subprocess.TimeoutExpired:
                s = subprocess.run(["colab", "sessions"], capture_output=True, text=True)
                if session in s.stdout:
                    log(f"Session '{session}' active after timeout!")
                    return gpu
        log("No A100/L4 available; sleeping 600s before retry...")
        time.sleep(600)
    return None


def make_bundle(tar_path: Path) -> None:
    rels = [
        "tools/qwen4_chat_helper.py",
        "tools/counterfactual_lora/qwen4_cuda_trunk.py",
        "tools/pareto_2bit_mech/cached_decoder.py",
        "tools/pareto_2bit_mech/triton_moe.py",
        "tools/gdn_replay/gdn_replay_core.py",
        "tools/gdn_replay/colab_replay_screen.py",
        "tools/batch_expert_share/expert_share_core.py",
        "tools/batch_expert_share/colab_batch_share_screen.py",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for r in rels:
            tf.add(REPO / r, arcname=r)


def main() -> int:
    wait_for_ab_overnight()
    session = "meta10x-gpu"
    gpu = allocate_gpu(session)
    if not gpu:
        save_status(state="expired_no_gpu")
        return 1

    t0 = time.monotonic()
    try:
        save_status(state="uploading_bundle", gpu=gpu)
        bundle = Path("/tmp/meta10x_bundle.tar.gz")
        make_bundle(bundle)
        subprocess.run(["colab", "upload", "-s", session, str(bundle), "/content/meta10x_bundle.tar.gz"], check=True, timeout=90)

        remote_cmd = r"""
set -euo pipefail
mkdir -p /content/repo /content/meta10x_out /content/hf_models
tar -xzf /content/meta10x_bundle.tar.gz -C /content/repo
python3 -c "import tiktoken, safetensors, huggingface_hub" 2>/dev/null || pip install -q tiktoken safetensors huggingface_hub
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== RUNNING EXP 1: GDN REPLAY & FORGETTING SCREEN ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u /content/repo/tools/gdn_replay/colab_replay_screen.py \
  --work-dir /content/hf_models \
  --limit 24 \
  --out /content/meta10x_out/exp1_gdn_replay_screen.json

echo "=== RUNNING EXP 2: BATCH EXPERT SHARING SCREEN ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u /content/repo/tools/batch_expert_share/colab_batch_share_screen.py \
  --work-dir /content/hf_models \
  --batch-sizes 2 4 8 --steps 128 \
  --out /content/meta10x_out/exp2_batch_expert_share.json
"""
        save_status(state="running_exp1_exp2", gpu=gpu)
        p = subprocess.run(
            ["colab", "ssh", "-s", session, "--", "bash", "-lc", remote_cmd],
            timeout=7200,
            check=False,
        )
        log(f"Remote Exp 1 + Exp 2 exited with rc={p.returncode}")

        for fn in ("exp1_gdn_replay_screen.json", "exp2_batch_expert_share.json"):
            subprocess.run(
                ["colab", "download", "-s", session, f"/content/meta10x_out/{fn}", str(OUT_LOCAL / fn)],
                check=False,
                timeout=90,
            )
        save_status(
            state="completed",
            gpu=gpu,
            rc=p.returncode,
            gpu_elapsed_min=round((time.monotonic() - t0) / 60.0, 1),
            exp1_exists=(OUT_LOCAL / "exp1_gdn_replay_screen.json").exists(),
            exp2_exists=(OUT_LOCAL / "exp2_batch_expert_share.json").exists(),
        )
        return p.returncode
    finally:
        log("Stopping all Colab sessions cleanly...")
        subprocess.run(["colab", "stop", "--all"], check=False, timeout=60)
        u = subprocess.run(["colab", "usage"], capture_output=True, text=True, timeout=30)
        log("Post-stop Colab usage:\n" + (u.stdout or "").strip())


if __name__ == "__main__":
    raise SystemExit(main())
