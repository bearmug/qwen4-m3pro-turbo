#!/usr/bin/env python3
"""Colab launcher for colab_extract_swift_delta.py (pattern from the Qwen4 MTP distill launcher).

Allocates a GPU session, uploads the extractor, runs it detached with short retryable polls, downloads the
outputs with SHA-256 verification, and ALWAYS stops the session + prints `colab usage`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE_DIR = "/content/swift_delta"
OUT_FILES = ("swift_delta_r16.safetensors", "swift_delta_r32.safetensors", "swift_delta_r64.safetensors",
             "swift_svd_report.json", "swift_non_attn_audit.json", "extract.log")


def log(msg: str) -> None:
    print(f"[launch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd, *, check=True, timeout=None, capture=False):
    return subprocess.run(cmd, check=check, timeout=timeout, capture_output=capture, text=capture)


def allocate_session(session: str, gpus: list[str]) -> str:
    for gpu in gpus:
        log(f"Allocating Colab GPU {gpu} (session={session})...")
        p = subprocess.run(["colab", "new", "--gpu", gpu, "-s", session], env={**os.environ, "COLAB_CLI_RETRIES": "1"})
        if p.returncode == 0:
            log(f"Allocated {gpu}")
            return gpu
        log(f"{gpu} unavailable")
    raise RuntimeError(f"no GPU available in {gpus}")


def colab_exec_py(session: str, code: str, timeout: int = 60, retries: int = 4) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp = tf.name
    last = None
    try:
        for attempt in range(1, retries + 1):
            try:
                p = run_cmd(["colab", "exec", "-s", session, "-f", tmp, "--timeout", str(timeout)], timeout=timeout + 25, capture=True)
                return p.stdout or ""
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                last = exc
                log(f"exec attempt {attempt}/{retries} failed ({type(exc).__name__}); retry in 5s")
                time.sleep(5)
        raise RuntimeError(f"colab exec failed: {last}")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def upload(session: str, local: Path, remote: str, retries: int = 3) -> None:
    last = None
    for a in range(1, retries + 1):
        try:
            run_cmd(["colab", "upload", "-s", session, str(local), remote], timeout=300)
            return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            last = exc
            time.sleep(5 * a)
    raise RuntimeError(f"upload failed: {last}")


def run_detached(session: str, cmd_list: list[str], job: str, max_wait_s: int, poll_s: int) -> None:
    lp, rp = f"{REMOTE_DIR}/out/{job}.log", f"{REMOTE_DIR}/out/{job}.rc"
    launch = (
        "import os, shlex, subprocess\n"
        f"os.makedirs({REMOTE_DIR + '/out'!r}, exist_ok=True)\n"
        f"for p in ({lp!r}, {rp!r}):\n"
        "    if os.path.exists(p): os.remove(p)\n"
        f"cmd = ' '.join(shlex.quote(x) for x in {cmd_list!r})\n"
        f"proc = subprocess.Popen(['/bin/bash', '-c', f'{{cmd}} > {lp} 2>&1; echo $? > {rp}'], start_new_session=True)\n"
        "print(f'[detached] pid={proc.pid}', flush=True)\n"
    )
    print(colab_exec_py(session, launch, timeout=45), end="", flush=True)
    offset, deadline = 0, time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        poll = (
            "import json, os\n"
            f"lp, rp, off = {lp!r}, {rp!r}, {offset}\n"
            "chunk, new_off = '', off\n"
            "if os.path.exists(lp):\n"
            "    with open(lp, 'rb') as fh:\n"
            "        fh.seek(off); data = fh.read(65536); new_off = off + len(data); chunk = data.decode('utf-8', errors='replace')\n"
            "rc = open(rp).read().strip() if os.path.exists(rp) else None\n"
            "print('POLL_JSON:' + json.dumps({'off': new_off, 'rc': rc, 'chunk': chunk}), flush=True)\n"
        )
        out = colab_exec_py(session, poll, timeout=45)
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
            if int(payload["rc"]) != 0:
                raise RuntimeError(f"remote job exited rc={payload['rc']}")
            log("remote job completed (rc=0)")
            return
    raise TimeoutError("remote job timed out")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=HERE.parents[1] / "artifacts" / "swift_delta")
    ap.add_argument("--session", default="swift-delta")
    ap.add_argument("--gpus", default="L4,A100")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N attention tensors only")
    ap.add_argument("--poll-s", type=int, default=20)
    ap.add_argument("--max-wait-s", type=int, default=3600)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    allocated, rc = False, 1
    try:
        allocate_session(args.session, [g.strip() for g in args.gpus.split(",") if g.strip()])
        allocated = True
        print(colab_exec_py(args.session,
                            "import os, subprocess, torch\n"
                            f"os.makedirs({REMOTE_DIR + '/out'!r}, exist_ok=True)\n"
                            "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n"
                            "print(subprocess.run(['bash','-c','free -g | head -2; df -h /content | tail -1'], capture_output=True, text=True).stdout)\n"
                            "subprocess.run(['pip','install','-q','safetensors','requests'], check=False)\n",
                            timeout=180), end="", flush=True)
        upload(args.session, HERE / "colab_extract_swift_delta.py", f"{REMOTE_DIR}/colab_extract_swift_delta.py")
        cmd = ["python3", f"{REMOTE_DIR}/colab_extract_swift_delta.py", "--out-dir", f"{REMOTE_DIR}/out"]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        # the detached job tees to out/extract.log
        run_detached(args.session, cmd, "extract", args.max_wait_s, args.poll_s)
        sums = colab_exec_py(args.session,
                             "import hashlib, glob, os\n"
                             f"for p in sorted(glob.glob({REMOTE_DIR + '/out/*'!r})):\n"
                             "    if os.path.isfile(p):\n"
                             "        h = hashlib.sha256(open(p,'rb').read()).hexdigest()\n"
                             "        print('SHA:' + os.path.basename(p) + ':' + h)\n", timeout=120)
        remote_sha = {l.split(':')[1]: l.split(':')[2] for l in sums.splitlines() if l.startswith("SHA:")}
        for fname in OUT_FILES:
            src = f"{REMOTE_DIR}/out/{'extract.log' if fname == 'extract.log' else fname}"
            dst = args.out_dir / fname
            log(f"Downloading {fname} -> {dst}")
            run_cmd(["colab", "download", "-s", args.session, src, str(dst)], timeout=600)
            if fname in remote_sha and sha256_file(dst) != remote_sha[fname]:
                raise RuntimeError(f"SHA-256 mismatch for {fname}")
        log(f"ALL DONE -> {args.out_dir}")
        rc = 0
    except Exception as exc:
        log(f"ERROR: {exc}")
        if allocated:
            run_cmd(["colab", "download", "-s", args.session, f"{REMOTE_DIR}/out/extract.log", str(args.out_dir / "extract.log")],
                    check=False, timeout=120)
    finally:
        if allocated:
            log(f"Stopping Colab session {args.session}...")
            subprocess.run(["colab", "stop", "-s", args.session], check=False)
            subprocess.run(["colab", "usage"], check=False)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
