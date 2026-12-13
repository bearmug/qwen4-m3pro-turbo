#!/usr/bin/env python3
"""Colab A100 launcher for PARETO-2BIT-APPLE QAT (pattern of tools/mtp_distill/launch_colab_l4.py).

Allocates A100, uploads core + runner + moe_calib_pack.bin (chunked, SHA-256 verified), runs detached, polls with short
retryable `colab exec -f`, enforces --max-wall-min, downloads metrics/log (+ best weights if they clear the gate) and
ALWAYS runs `colab stop` + `colab usage` in `finally:`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNK_BYTES = 40 * 1024 * 1024
REMOTE_DIR = "/content/pareto_2bit"
JOB = "pareto_2bit"


def log(msg: str) -> None:
    print(f"[pareto2bit {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd, *, check: bool = True, timeout=None, capture: bool = False):
    return subprocess.run(cmd, check=check, timeout=timeout, capture_output=capture, text=capture)


def allocate_session(session: str, gpu_order) -> str:
    for gpu in gpu_order:
        log(f"Allocating Colab GPU {gpu} (session={session})...")
        proc = subprocess.run(["colab", "new", "--gpu", gpu, "-s", session], env={**os.environ, "COLAB_CLI_RETRIES": "1"})
        if proc.returncode == 0:
            log(f"Allocated Colab GPU: {gpu}")
            return gpu
        log(f"GPU {gpu} unavailable, trying next...")
    raise RuntimeError(f"Could not allocate any GPU in {gpu_order}")


def colab_exec_py(session: str, code: str, timeout: int = 60, retries: int = 4) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp = tf.name
    last_err = None
    try:
        for attempt in range(1, retries + 1):
            try:
                proc = run_cmd(["colab", "exec", "-s", session, "-f", tmp, "--timeout", str(timeout)],
                               timeout=timeout + 25, capture=True)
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
    last_err = None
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
    dst = f"{REMOTE_DIR}/{remote_name}"
    digest = sha256_file(local)
    verify = (
        "import hashlib\nh = hashlib.sha256()\n"
        f"with open({dst!r}, 'rb') as f:\n"
        "    for c in iter(lambda: f.read(1 << 20), b''): h.update(c)\n"
        "print('SHA256:' + h.hexdigest(), flush=True)\n"
    )
    if local.stat().st_size <= CHUNK_BYTES:
        log(f"Uploading {local.name} ({size_mb:.1f} MB) directly -> {dst}")
        upload_with_retries(session, local, dst)
        out = colab_exec_py(session, verify, timeout=120, retries=3)
        if f"SHA256:{digest}" not in out:
            raise RuntimeError(f"SHA-256 mismatch for {remote_name}: expected {digest}, got:\n{out}")
        return dst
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
    reassemble = (
        "import glob, hashlib, os, shutil\n"
        f"parts = sorted(glob.glob({parts_dir!r} + '/*.part*'))\n"
        "h = hashlib.sha256()\n"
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


def kill_remote(session: str) -> None:
    try:
        colab_exec_py(session, "import subprocess\nsubprocess.run(['pkill', '-f', 'colab_pareto_2bit_qat.py'])\nprint('killed')\n",
                      timeout=45, retries=2)
    except Exception as exc:  # noqa: BLE001
        log(f"remote kill failed: {exc}")


def run_detached(session: str, cmd_list, max_wait_s: int, poll_s: int = 20) -> None:
    log_path = f"{REMOTE_DIR}/out/{JOB}.log"
    rc_path = f"{REMOTE_DIR}/out/{JOB}.rc"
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
                raise RuntimeError(f"Remote job {JOB} exited with rc={rc_val}")
            log(f"Remote job {JOB} completed cleanly (rc=0).")
            return
    kill_remote(session)
    raise TimeoutError(f"Remote job {JOB} exceeded wall budget {max_wait_s}s (killed)")


def download_with_retries(session: str, remote: str, local: Path, retries: int = 3) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(1, retries + 1):
        try:
            run_cmd(["colab", "download", "-s", session, remote, str(local)], timeout=300)
            return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            last = exc
            time.sleep(4 * attempt)
    raise RuntimeError(f"download {remote} failed: {last}")


def download_weights(session: str, cand: str, layers, dest: Path, workers: int = 4) -> None:
    dest = dest / cand
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [(f"{REMOTE_DIR}/out/{cand}/layer_{int(l):02d}.safetensors", dest / f"layer_{int(l):02d}.safetensors") for l in layers]
    log(f"Downloading {len(jobs)} layer files for {cand} -> {dest}")
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in [ex.submit(download_with_retries, session, r, l) for r, l in jobs]:
            fut.result()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=Path, required=True, help="moe_calib_pack.bin (Q4MC)")
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/pareto_2bit"))
    ap.add_argument("--session", default="pareto2bit")
    ap.add_argument("--gpus", default="A100")
    ap.add_argument("--groups", default="64,128")
    ap.add_argument("--qat-steps", type=int, default=150)
    ap.add_argument("--layers", default="0..39")
    ap.add_argument("--eval-oq3e", action="store_true")
    ap.add_argument("--export-min-cos", type=float, default=0.94)
    ap.add_argument("--hf-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--oq3e-repo", default="mlx-community/Qwen4-35B-A3B-oQ3e-mtp")
    ap.add_argument("--download-best", action="store_true")
    ap.add_argument("--max-wall-min", type=int, default=90)
    ap.add_argument("--poll-s", type=int, default=20)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    allocated, rc = False, 1
    try:
        allocate_session(args.session, [g.strip() for g in args.gpus.split(",") if g.strip()])
        allocated = True
        print(colab_exec_py(
            args.session,
            "import os, subprocess, sys, torch\n"
            f"os.makedirs({REMOTE_DIR + '/out'!r}, exist_ok=True)\n"
            "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', flush=True)\n"
            "try:\n    import huggingface_hub, safetensors\nexcept ImportError:\n"
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub', 'safetensors'], check=True)\n"
            "print('deps ok', flush=True)\n",
            timeout=240))
        for script in ("quant_2bit_core.py", "colab_pareto_2bit_qat.py"):
            upload_with_retries(args.session, HERE / script, f"{REMOTE_DIR}/{script}")
        r_calib = chunked_upload(args.session, args.calib, "moe_calib_pack.bin")
        cmd = ["python3", f"{REMOTE_DIR}/colab_pareto_2bit_qat.py", "--calib", r_calib, "--out-dir", f"{REMOTE_DIR}/out",
               "--groups", args.groups, "--qat-steps", str(args.qat_steps), "--layers", args.layers,
               "--export-min-cos", str(args.export_min_cos), "--hf-repo", args.hf_repo, "--oq3e-repo", args.oq3e_repo]
        if args.eval_oq3e:
            cmd.append("--eval-oq3e")
        remaining = args.max_wall_min * 60 - int(time.monotonic() - t_start) - 120  # keep room for downloads/stop
        if remaining <= 0:
            raise TimeoutError("wall budget exhausted before launch")
        try:
            run_detached(args.session, cmd, max_wait_s=remaining, poll_s=args.poll_s)
        finally:
            for f in ("pareto_2bit.log", "pareto_2bit_metrics.json"):
                try:
                    download_with_retries(args.session, f"{REMOTE_DIR}/out/{f}", args.out_dir / f)
                except Exception as exc:  # noqa: BLE001
                    log(f"could not download {f}: {exc}")
        metrics_file = args.out_dir / "pareto_2bit_metrics.json"
        if args.download_best and metrics_file.exists():
            m = json.loads(metrics_file.read_text())
            best = m.get("best")
            cand = (m.get("candidates") or {}).get(best) if best else None
            if cand and cand.get("mean_val_cos", 0.0) >= args.export_min_cos:
                download_weights(args.session, best, cand["layers"].keys(), args.out_dir / "weights_q2")
            else:
                log("No candidate cleared --export-min-cos (EARLY_KILL); skipping weight download.")
        log("ALL DONE.")
        rc = 0
    except Exception as exc:  # noqa: BLE001
        log(f"ERROR: {exc}")
        rc = 1
    finally:
        if allocated:
            log(f"Stopping Colab session {args.session}...")
            subprocess.run(["colab", "stop", "-s", args.session], check=False)
            subprocess.run(["colab", "usage"], check=False)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
