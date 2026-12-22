#!/usr/bin/env python3
"""CU-guarded Colab A100 launcher for Track A Gate 0 + Mechanism Screen.

Allocates A100 (or falls back to L4 only if --allow-l4), uploads the minimal repo files needed,
runs colab_gate0_and_mech.py detached with polling and a strict wall-clock cap, downloads
gate0_mech_report.json + log, and ALWAYS runs `colab stop` + `colab usage` in finally:.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
REMOTE_ROOT = "/content/qwen4_track_a"
JOB = "gate0_mech"


def log(msg: str) -> None:
    print(f"[trackA {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd, *, check: bool = True, timeout=None, capture: bool = False):
    return subprocess.run(cmd, check=check, timeout=timeout, capture_output=capture, text=capture)


def colab_exec_py(session: str, code: str, timeout: int = 90, retries: int = 4) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp = tf.name
    last_err = None
    try:
        for attempt in range(1, retries + 1):
            try:
                proc = run_cmd(
                    ["colab", "exec", "-s", session, "-f", tmp, "--timeout", str(timeout)],
                    timeout=timeout + 30,
                    capture=True,
                )
                return proc.stdout or ""
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                last_err = exc
                log(f"colab exec attempt {attempt}/{retries} failed ({type(exc).__name__}); retrying in 5s...")
                time.sleep(5)
        raise RuntimeError(f"colab exec failed after {retries} attempts: {last_err}")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def build_bundle(tar_path: Path) -> None:
    """Package only the lightweight Python/eval/reference files needed on Colab (<5 MB)."""
    rel_files = [
        "tools/qwen4_chat_helper.py",
        "tools/counterfactual_lora/qwen4_cuda_trunk.py",
        "tools/pareto_2bit/quant_2bit_core.py",
        "tools/pareto_2bit/colab_pareto_2bit_qat.py",
        "tools/pareto_2bit/make_calib_prompts.py",
        "tools/pareto_2bit_mech/cached_decoder.py",
        "tools/pareto_2bit_mech/colab_gate0_and_mech.py",
        "evals/build_phase2_eval.py",
        "evals/phase2_fast_50.json",
        "evals/phase2_release_240.json",
        "evals/MANIFEST.sha256",
        "results/p2_fast50_baseline_turbo_v3.jsonl",
        "results/p2_track4a_q2_g64_fast50.jsonl",
        "results/p2_track4a_q2_g64_colab_metrics.json",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for rf in rel_files:
            full = REPO / rf
            if not full.is_file():
                raise FileNotFoundError(f"missing bundle file: {full}")
            tf.add(full, arcname=rf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="qwen4-gate0")
    ap.add_argument("--gpus", default="A100,G4,L4", help="Comma-separated Colab GPU fallback order (avoiding expensive H100 by default)")
    ap.add_argument("--max-wall-min", type=int, default=75)
    ap.add_argument("--qat-steps", type=int, default=75)
    ap.add_argument("--out-dir", type=Path, default=REPO / "artifacts" / "track_a_gate0")
    ap.add_argument("--keep-session", action="store_true", help="Keep session alive on success (default: ALWAYS stop)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log("Checking Colab CU balance before launch...")
    run_cmd(["colab", "usage"], check=False)

    gpu_order = [g.strip() for g in args.gpus.split(",") if g.strip()]
    allocated = None
    for gpu in gpu_order:
        log(f"Allocating Colab {gpu} session={args.session}...")
        proc = subprocess.run(
            ["colab", "new", "--gpu", gpu, "-s", args.session],
            env={**os.environ, "COLAB_CLI_RETRIES": "1"},
        )
        if proc.returncode == 0:
            allocated = gpu
            log(f"Allocated Colab GPU: {gpu}")
            break
        log(f"Colab {gpu} unavailable (rc={proc.returncode}), trying next...")
    if not allocated:
        raise RuntimeError(f"Failed to allocate any Colab GPU in {gpu_order}")

    keep = False
    try:
        # Prepare workspace and ensure tiktoken + huggingface_hub + safetensors are installed
        log("Installing lightweight runtime deps (tiktoken, huggingface_hub, safetensors)...")
        setup_py = (
            "import os, subprocess, sys\n"
            f"os.makedirs({REMOTE_ROOT!r}, exist_ok=True)\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'tiktoken', 'huggingface_hub', 'safetensors'])\n"
            "import torch\n"
            "print('READY', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30, 1), 'GiB', flush=True)\n"
        )
        print(colab_exec_py(args.session, setup_py, timeout=180), end="", flush=True)

        # Upload minimal bundle
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "bundle.tar.gz"
            build_bundle(bundle)
            log(f"Uploading bundle ({bundle.stat().st_size / 1e6:.2f} MB)...")
            run_cmd(["colab", "upload", "-s", args.session, str(bundle), f"{REMOTE_ROOT}/bundle.tar.gz"], timeout=180)

        unpack_py = (
            "import tarfile\n"
            f"with tarfile.open({REMOTE_ROOT + '/bundle.tar.gz'!r}, 'r:gz') as tf:\n"
            f"    tf.extractall({REMOTE_ROOT!r})\n"
            "print('UNPACKED_OK', flush=True)\n"
        )
        print(colab_exec_py(args.session, unpack_py, timeout=60), end="", flush=True)

        # Launch detached worker
        out_remote = f"{REMOTE_ROOT}/out"
        log_path = f"{out_remote}/{JOB}.log"
        rc_path = f"{out_remote}/{JOB}.rc"
        cmd = [
            "python3",
            f"{REMOTE_ROOT}/tools/pareto_2bit_mech/colab_gate0_and_mech.py",
            "--out-dir", out_remote,
            "--work-dir", "/content/hf_models",
            "--qat-steps", str(args.qat_steps),
        ]
        launch_py = (
            "import os, shlex, subprocess\n"
            f"os.makedirs({out_remote!r}, exist_ok=True)\n"
            f"for p in ({log_path!r}, {rc_path!r}):\n"
            "    if os.path.exists(p): os.remove(p)\n"
            f"cmd = ' '.join(shlex.quote(x) for x in {cmd!r})\n"
            f"proc = subprocess.Popen(['/bin/bash', '-c', f'PYTHONUNBUFFERED=1 {{cmd}} > {log_path} 2>&1; echo $? > {rc_path}'], start_new_session=True)\n"
            "print(f'[detached] pid={proc.pid}', flush=True)\n"
        )
        print(colab_exec_py(args.session, launch_py, timeout=60), end="", flush=True)

        # Poll output until completion or wall cap
        offset = 0
        deadline = time.monotonic() + args.max_wall_min * 60
        rc_val = None
        while time.monotonic() < deadline:
            time.sleep(20)
            poll_py = (
                "import json, os\n"
                f"lp, rp, off = {log_path!r}, {rc_path!r}, {offset}\n"
                "chunk, new_off = '', off\n"
                "if os.path.exists(lp):\n"
                "    with open(lp, 'rb') as fh:\n"
                "        fh.seek(off)\n"
                "        data = fh.read(65536)\n"
                "        new_off = off + len(data)\n"
                "        chunk = data.decode('utf-8', errors='replace')\n"
                "rc = open(rp).read().strip() if os.path.exists(rp) else None\n"
                "print('POLL_JSON:' + json.dumps({'off': new_off, 'rc': rc, 'chunk': chunk}), flush=True)\n"
            )
            out = colab_exec_py(args.session, poll_py, timeout=60)
            payload = None
            for line in out.splitlines():
                if line.startswith("POLL_JSON:"):
                    payload = json.loads(line[len("POLL_JSON:") :])
            if payload is None:
                continue
            offset = int(payload["off"])
            if payload["chunk"]:
                print(payload["chunk"], end="", flush=True)
            if payload["rc"] is not None:
                rc_val = int(payload["rc"])
                break

        # Download report + log regardless of rc/timeout
        for fn in (f"{JOB}.log", "gate0_mech_report.json", "q2_weights/pareto_2bit_metrics.json"):
            dst = args.out_dir / Path(fn).name
            subprocess.run(["colab", "download", "-s", args.session, f"{out_remote}/{fn}", str(dst)], check=False, timeout=180)

        if rc_val is None:
            log(f"Hit --max-wall-min={args.max_wall_min}; partial results downloaded.")
            return 124
        if rc_val != 0:
            log(f"Remote job failed with rc={rc_val}; log & partial report downloaded to {args.out_dir}")
            return rc_val
        log(f"Gate 0 + Mechanism Screen completed cleanly! Artifacts in {args.out_dir}")
        keep = bool(args.keep_session)
        return 0
    finally:
        if not keep:
            log(f"Stopping Colab session {args.session} to prevent idle CU burn...")
            subprocess.run(["colab", "stop", "-s", args.session], check=False, timeout=120)
        log("Colab CU balance after run:")
        run_cmd(["colab", "usage"], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
