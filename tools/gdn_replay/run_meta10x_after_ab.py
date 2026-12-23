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


def allocate_gpu(session: str, gpus=("L4", "A100", "G4", "H100"), max_wait_h: float = 10.0) -> str | None:
    deadline = time.monotonic() + max_wait_h * 3600.0
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        save_status(state="probing_gpu", attempt=attempt)
        for gpu in gpus:
            log(f"Attempt {attempt}: probing Colab {gpu}...")
            try:
                p = subprocess.run(["colab", "new", "-s", session, "--gpu", gpu], capture_output=True, text=True, timeout=90)
                if p.returncode == 0:
                    log(f"ALLOCATED Colab {gpu} session '{session}'!")
                    return gpu
                log(f"  {gpu} rc={p.returncode}: {(p.stderr or p.stdout or '').strip()[:160]}")
            except subprocess.TimeoutExpired:
                s = subprocess.run(["colab", "sessions"], capture_output=True, text=True)
                if session in s.stdout:
                    log(f"Session '{session}' active after timeout!")
                    return gpu
        log("No L4/A100/G4/H100 available; sleeping 300s before retry...")
        time.sleep(300)
    return None


def make_bundle(tar_path: Path) -> None:
    rels = [
        "tools/qwen4_chat_helper.py",
        "tools/counterfactual_lora/qwen4_cuda_trunk.py",
        "tools/pareto_2bit/quant_2bit_core.py",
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


def run_ssh_stage(session: str, label: str, script: str, timeout_s: int = 3300) -> int:
    log(f"Starting stage '{label}' (fresh SSH token, timeout={timeout_s}s)...")
    p = subprocess.run(
        ["colab", "ssh", "-s", session, "--", "bash", "-lc", script],
        timeout=timeout_s,
        check=False,
    )
    log(f"Stage '{label}' finished with rc={p.returncode}")
    return p.returncode


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Colab GPU runner for Meta-10x Exp 1 (GDN Replay) + Exp 2 (Batch MoE Sharing).")
    ap.add_argument("--no-wait", action="store_true", help="Do not wait for tmux ab-overnight; allocate GPU session immediately.")
    ap.add_argument("--reuse-session", action="store_true", help="Reuse an already-active Colab session without reallocating.")
    ap.add_argument("--only-exp2", action="store_true", help="Skip Exp 1 (already completed) and run only Exp 2.")
    ap.add_argument("--session", default="meta10x-gpu")
    args = ap.parse_args()

    if not args.no_wait and not args.reuse_session:
        wait_for_ab_overnight()
    session = args.session
    if args.reuse_session:
        gpu = "L4-reused"
        log(f"Reusing already-active Colab session '{session}'...")
    else:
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

        stage_setup = r"""
set -euo pipefail
mkdir -p /content/repo /content/meta10x_out /content/hf_models
tar -xzf /content/meta10x_bundle.tar.gz -C /content/repo
python3 -c "import tiktoken, safetensors, huggingface_hub" 2>/dev/null || pip install -q tiktoken safetensors huggingface_hub
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 - <<'PYEOF'
import sys
sys.path.insert(0, "/content/repo/tools/counterfactual_lora")
import qwen4_cuda_trunk as T
from huggingface_hub import snapshot_download
from pathlib import Path
d = Path("/content/hf_models/qwen4_oq3e")
if not (d / "config.json").exists():
    print(f"Downloading {T.PINNED_REPO}@{T.PINNED_REV[:12]} -> {d}", flush=True)
    snapshot_download(repo_id=T.PINNED_REPO, revision=T.PINNED_REV, local_dir=str(d), ignore_patterns=["*.md", "*.txt"])
print("oQ3e READY at", d, flush=True)
PYEOF
"""
        save_status(state="stage_setup_download", gpu=gpu)
        rc0 = run_ssh_stage(session, "setup_and_download_oq3e", stage_setup, timeout_s=1800)
        if rc0 != 0:
            save_status(state="failed_setup", gpu=gpu, rc=rc0)
            return rc0

        rc1 = 0
        if not args.only_exp2:
            stage_exp1 = r"""
set -euo pipefail
echo "=== RUNNING EXP 1: GDN REPLAY & FORGETTING SCREEN ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u /content/repo/tools/gdn_replay/colab_replay_screen.py \
  --work-dir /content/hf_models \
  --limit 24 \
  --out /content/meta10x_out/exp1_gdn_replay_screen.json
"""
            save_status(state="running_exp1", gpu=gpu)
            rc1 = run_ssh_stage(session, "exp1_gdn_replay", stage_exp1, timeout_s=3300)
            subprocess.run(
                ["colab", "download", "-s", session, "/content/meta10x_out/exp1_gdn_replay_screen.json", str(OUT_LOCAL / "exp1_gdn_replay_screen.json")],
                check=False,
                timeout=90,
            )

        stage_exp2 = r"""
set -euo pipefail
echo "=== RUNNING EXP 2: BATCH EXPERT SHARING SCREEN ==="
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 -u /content/repo/tools/batch_expert_share/colab_batch_share_screen.py \
  --work-dir /content/hf_models \
  --batch-sizes 2 4 8 --steps 128 \
  --out /content/meta10x_out/exp2_batch_expert_share.json
"""
        save_status(state="running_exp2", gpu=gpu)
        rc2 = run_ssh_stage(session, "exp2_batch_expert_share", stage_exp2, timeout_s=3300)
        subprocess.run(
            ["colab", "download", "-s", session, "/content/meta10x_out/exp2_batch_expert_share.json", str(OUT_LOCAL / "exp2_batch_expert_share.json")],
            check=False,
            timeout=90,
        )

        save_status(
            state="completed",
            gpu=gpu,
            rc_exp1=rc1,
            rc_exp2=rc2,
            gpu_elapsed_min=round((time.monotonic() - t0) / 60.0, 1),
            exp1_exists=(OUT_LOCAL / "exp1_gdn_replay_screen.json").exists(),
            exp2_exists=(OUT_LOCAL / "exp2_batch_expert_share.json").exists(),
        )
        return 0 if (rc1 == 0 and rc2 == 0) else 1
    finally:
        log(f"Stopping Colab session '{session}' cleanly...")
        subprocess.run(["colab", "stop", "-s", session], check=False, timeout=60)
        u = subprocess.run(["colab", "usage"], capture_output=True, text=True, timeout=30)
        log("Post-stop Colab usage:\n" + (u.stdout or "").strip())


if __name__ == "__main__":
    raise SystemExit(main())
