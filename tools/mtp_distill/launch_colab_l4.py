#!/usr/bin/env python3
"""Production Google Colab L4/A100 launcher for Qwen4 MTP KL distillation.

Uses the proven google-colab-cli 0.8.0 pattern from silicon-in-the-loop:
  1. Allocate GPU session (`colab new --gpu L4 -s <session>`)
  2. Upload scripts + 40 MB chunked upload of mtp_pack.safetensors, mtp_traces.bin, mtp_golden.bin
     with remote `cat` reassembly and SHA-256 verification
  3. Launch `colab_distill_mtp.py` detached via `start_new_session=True` and poll with short
     retryable `colab exec -s <session> -f` calls (immune to websocket drops)
  4. Download `mtp_override.safetensors` (~31.5 MB), `distill_metrics.json`, and `train.log`
  5. ALWAYS stop the Colab session (`colab stop -s <session>`) and print `colab usage` in `finally:`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNK_BYTES = 40 * 1024 * 1024
REMOTE_DIR = "/content/mtp_distill"


def log(msg: str) -> None:
    print(f"[distill {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: list[str], *, check: bool = True, timeout: int | None = None, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, timeout=timeout, capture_output=capture, text=capture)


def allocate_session(session: str, gpu_order: list[str]) -> str:
    for gpu in gpu_order:
        log(f"Allocating Colab GPU {gpu} (session={session})...")
        proc = subprocess.run(
            ["colab", "new", "--gpu", gpu, "-s", session],
            env={**os.environ, "COLAB_CLI_RETRIES": "1"},
        )
        if proc.returncode == 0:
            log(f"Allocated Colab GPU: {gpu}")
            return gpu
        log(f"GPU {gpu} unavailable, trying next...")
    raise RuntimeError(f"Could not allocate any GPU in {gpu_order}")


def colab_exec_py(session: str, code: str, timeout: int = 60, retries: int = 4) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp = tf.name
    last_err: Exception | None = None
    try:
        for attempt in range(1, retries + 1):
            try:
                proc = run_cmd(
                    ["colab", "exec", "-s", session, "-f", tmp, "--timeout", str(timeout)],
                    timeout=timeout + 25,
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_with_retries(session: str, local: Path, remote: str, retries: int = 3) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            run_cmd(["colab", "upload", "-s", session, str(local), remote], timeout=300)
            return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            last_err = exc
            log(f"upload {local.name} attempt {attempt}/{retries} failed ({exc}); retrying...")
            time.sleep(5 * attempt)
    raise RuntimeError(f"upload {local} -> {remote} failed: {last_err}")


def chunked_upload(session: str, local: Path, remote_name: str) -> str:
    size_mb = local.stat().st_size / 1e6
    if local.stat().st_size <= CHUNK_BYTES:
        dst = f"{REMOTE_DIR}/{remote_name}"
        log(f"Uploading {local.name} ({size_mb:.1f} MB) directly -> {dst}")
        upload_with_retries(session, local, dst)
        return dst

    digest = sha256_file(local)
    parts_dir = f"{REMOTE_DIR}/.parts/{remote_name}"
    colab_exec_py(session, f"import os; os.makedirs({parts_dir!r}, exist_ok=True)\n")
    n_parts = (local.stat().st_size + CHUNK_BYTES - 1) // CHUNK_BYTES
    log(f"Chunked upload {local.name} ({size_mb:.1f} MB -> {n_parts} parts of <=40 MB)...")
    with tempfile.TemporaryDirectory() as td, open(local, "rb") as f:
        for idx in range(n_parts):
            blob = f.read(CHUNK_BYTES)
            if not blob:
                break
            part_name = f"{remote_name}.part{idx:05d}"
            part_path = Path(td) / part_name
            part_path.write_bytes(blob)
            upload_with_retries(session, part_path, f"{parts_dir}/{part_name}")
            part_path.unlink()
            if (idx + 1) % 5 == 0 or idx + 1 == n_parts:
                log(f"  uploaded {remote_name} part {idx + 1}/{n_parts}")

    dst = f"{REMOTE_DIR}/{remote_name}"
    reassemble = (
        "import glob, hashlib, os, shutil\n"
        f"parts = sorted(glob.glob({parts_dir!r} + '/*.part*'))\n"
        f"h = hashlib.sha256()\n"
        f"with open({dst!r}, 'wb') as out:\n"
        "    for p in parts:\n"
        "        data = open(p, 'rb').read()\n"
        "        out.write(data)\n"
        "        h.update(data)\n"
        f"shutil.rmtree({parts_dir!r}, ignore_errors=True)\n"
        "print('SHA256:' + h.hexdigest(), flush=True)\n"
    )
    out = colab_exec_py(session, reassemble, timeout=180, retries=3)
    if f"SHA256:{digest}" not in out:
        raise RuntimeError(f"SHA-256 mismatch for {remote_name}: expected {digest}, got:\n{out}")
    log(f"Verified remote {dst} SHA-256 ({digest[:12]}...)")
    return dst


def run_detached(session: str, cmd_list: list[str], job_name: str, max_wait_s: int = 3600, poll_s: int = 20) -> None:
    log_path = f"{REMOTE_DIR}/out/{job_name}.log"
    rc_path = f"{REMOTE_DIR}/out/{job_name}.rc"
    launch = (
        "import os, shlex, subprocess\n"
        f"os.makedirs({REMOTE_DIR + '/out'!r}, exist_ok=True)\n"
        f"for p in ({log_path!r}, {rc_path!r}):\n"
        "    if os.path.exists(p): os.remove(p)\n"
        f"cmd = ' '.join(shlex.quote(x) for x in {cmd_list!r})\n"
        f"proc = subprocess.Popen(['/bin/bash', '-c', f'{{cmd}} > {log_path} 2>&1; echo $? > {rc_path}'], start_new_session=True)\n"
        "print(f'[detached] pid={proc.pid}', flush=True)\n"
    )
    print(colab_exec_py(session, launch, timeout=45, retries=4), end="", flush=True)

    offset = 0
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        poll = (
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
        out = colab_exec_py(session, poll, timeout=45, retries=4)
        payload = None
        for line in out.splitlines():
            if line.startswith("POLL_JSON:"):
                payload = json.loads(line[len("POLL_JSON:"):])
        if payload is None:
            continue
        offset = int(payload["off"])
        if payload["chunk"]:
            print(payload["chunk"], end="", flush=True)
        if payload["rc"] is not None:
            rc_val = int(payload["rc"])
            if rc_val != 0:
                raise RuntimeError(f"Remote job {job_name} exited with rc={rc_val}")
            log(f"Remote job {job_name} completed cleanly (rc=0).")
            return
    raise TimeoutError(f"Remote job {job_name} exceeded max_wait_s={max_wait_s}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/distill_out"))
    ap.add_argument("--session", default="qwen4-mtp-distill")
    ap.add_argument("--gpus", default="A100,L4", help="Comma-separated GPU fallback order, e.g. L4 or A100,L4")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--forced-prob", type=float, default=0.35)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--kmax", type=int, default=3)
    ap.add_argument("--init-override", type=Path, default=None, help="warm-start from an mtp_override.safetensors (e.g. distill_r3)")
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--anchor-wd", type=float, default=1e-3)
    ap.add_argument("--poll-s", type=int, default=20)
    ap.add_argument("--max-wait-s", type=int, default=7200)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_order = [g.strip() for g in args.gpus.split(",") if g.strip()]
    allocated = False
    rc = 1
    try:
        allocate_session(args.session, gpu_order)
        allocated = True
        info = colab_exec_py(
            args.session,
            "import os, torch\n"
            f"os.makedirs({REMOTE_DIR + '/out'!r}, exist_ok=True)\n"
            "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)\n",
            timeout=60,
        )
        print(info, end="", flush=True)
        for script in ("qwen4_mtp_torch.py", "colab_distill_mtp.py"):
            upload_with_retries(args.session, HERE / script, f"{REMOTE_DIR}/{script}")
        r_pack = chunked_upload(args.session, args.pack, "mtp_pack.safetensors")
        r_traces = chunked_upload(args.session, args.traces, "mtp_traces.bin")
        r_golden = chunked_upload(args.session, args.golden, "mtp_golden.bin")

        cmd = [
            "python3",
            f"{REMOTE_DIR}/colab_distill_mtp.py",
            "--pack", r_pack,
            "--traces", r_traces,
            "--golden", r_golden,
            "--out-dir", f"{REMOTE_DIR}/out",
            "--act-fmt", "fp16",
            "--steps", str(args.steps),
            "--lr", str(args.lr),
            "--forced-prob", str(args.forced_prob),
            "--grad-accum", str(args.grad_accum),
            "--eval-every", str(args.eval_every),
            "--max-len", str(args.max_len),
            "--anchor-wd", str(args.anchor_wd),
            "--warmup-steps", str(args.warmup_steps),
        ]
        if args.init_override is not None:
            r_init = chunked_upload(args.session, args.init_override, "init_override.safetensors")
            cmd += ["--init-override", r_init]
        cmd += [
            "--kmax", str(args.kmax),
        ]
        run_detached(args.session, cmd, "mtp_distill", max_wait_s=args.max_wait_s, poll_s=args.poll_s)

        for fname in ("mtp_override.safetensors", "distill_metrics.json", "mtp_distill.log"):
            dst = args.out_dir / fname
            log(f"Downloading {fname} -> {dst}")
            run_cmd(["colab", "download", "-s", args.session, f"{REMOTE_DIR}/out/{fname}", str(dst)], timeout=300)
        log(f"ALL DONE! Override saved to {args.out_dir / 'mtp_override.safetensors'}")
        rc = 0
    except Exception as exc:
        log(f"ERROR: {exc}")
        if allocated:
            try:
                run_cmd(["colab", "download", "-s", args.session, f"{REMOTE_DIR}/out/mtp_distill.log", str(args.out_dir / "mtp_distill.log")], check=False, timeout=120)
            except Exception:
                pass
        rc = 1
    finally:
        if allocated:
            log(f"Stopping Colab session {args.session}...")
            subprocess.run(["colab", "stop", "-s", args.session], check=False)
            subprocess.run(["colab", "usage"], check=False)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
