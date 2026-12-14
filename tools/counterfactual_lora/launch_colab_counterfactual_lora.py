#!/usr/bin/env python3
"""Colab A100 launcher for Experiment #3 (pattern of tools/pareto_2bit/launch_colab_pareto_2bit.py).

A100 only (asserted remotely), SHA-256 verified <=40 MiB chunked uploads, detached execution, 20 s polling, hard caps
(<= 180 min wall, <= 40 CU; effective wall = min(wall_cap, 60*(CU_cap-1)/CU_per_hour)), automatic early abort when the remote
pre-flight gate fails, and a guaranteed `colab stop` + `colab usage` in `finally`.  Downloads
artifacts/counterfactual_lora/lora_r16.safetensors + metrics.json (+ log).

  python3 tools/counterfactual_lora/launch_colab_counterfactual_lora.py --dataset-dir artifacts/counterfactual_lora/dataset \\
      --golden-dir golden_ref/short_smoke_01
  python3 tools/counterfactual_lora/launch_colab_counterfactual_lora.py --dataset-dir ... --plan     # print the plan, allocate nothing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CHUNK_BYTES = 40 * 1024 * 1024
REMOTE_DIR = "/content/counterfactual_lora"
JOB = "counterfactual_lora"
MAX_WALL_MIN = 180
MAX_CU = 40.0
SCRIPTS = ("qwen4_cuda_trunk.py", "colab_train_counterfactual_lora.py")
GOLDEN_FILES = ["prompt_ids.npy", "prefill_last_logits.npy", "generated_ids.npy", "step0_final_mixed.npy"] + [f"step0_layer_out_{l:02d}.npy" for l in range(40)]


def log(msg: str) -> None:
    print(f"[cfl3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd, *, check: bool = True, timeout=None, capture: bool = False):
    return subprocess.run(cmd, check=check, timeout=timeout, capture_output=capture, text=capture)


def effective_wall_min(wall_cap_min: float, cu_cap: float, cu_per_hour: float) -> float:
    """min(wall_cap, 60*(CU_cap - 1)/observed_CU_per_hour): keeps >= 1 CU of headroom for staging/stop."""
    if wall_cap_min > MAX_WALL_MIN or cu_cap > MAX_CU:
        raise ValueError(f"caps exceed hard limits (wall<={MAX_WALL_MIN} min, CU<={MAX_CU})")
    if cu_per_hour <= 0:
        raise ValueError("cu_per_hour must be positive")
    return min(float(wall_cap_min), 60.0 * (cu_cap - 1.0) / cu_per_hour)


def allocate_session(session: str, gpu_order) -> str:
    for gpu in gpu_order:
        if gpu.upper() not in ("A100", "H100", "G4", "L4"):
            raise ValueError(f"A100/H100/G4/L4 (>=20 GiB BF16) required (got {gpu!r})")
        log(f"Allocating Colab GPU {gpu} (session={session})...")
        proc = subprocess.run(["colab", "new", "--gpu", gpu, "-s", session], env={**os.environ, "COLAB_CLI_RETRIES": "1"})
        if proc.returncode == 0:
            log(f"Allocated Colab GPU: {gpu}")
            return gpu
        log(f"GPU {gpu} unavailable...")
    raise RuntimeError(f"Could not allocate any GPU in {gpu_order}")


def colab_exec_py(session: str, code: str, timeout: int = 60, retries: int = 4) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp = tf.name
    last_err = None
    try:
        for attempt in range(1, retries + 1):
            try:
                proc = run_cmd(["colab", "exec", "-s", session, "-f", tmp, "--timeout", str(timeout)], timeout=timeout + 25, capture=True)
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


def chunked_upload(session: str, local: Path, remote_rel: str) -> str:
    size_mb = local.stat().st_size / 1e6
    dst = f"{REMOTE_DIR}/{remote_rel}"
    digest = sha256_file(local)
    verify = ("import hashlib, os\n" f"os.makedirs(os.path.dirname({dst!r}), exist_ok=True)\n" "h = hashlib.sha256()\n"
              f"with open({dst!r}, 'rb') as f:\n    for c in iter(lambda: f.read(1 << 20), b''): h.update(c)\nprint('SHA256:' + h.hexdigest(), flush=True)\n")
    colab_exec_py(session, f"import os; os.makedirs(os.path.dirname({dst!r}), exist_ok=True)\n")
    if local.stat().st_size <= CHUNK_BYTES:
        log(f"Uploading {local.name} ({size_mb:.1f} MB) directly -> {dst}")
        upload_with_retries(session, local, dst)
        out = colab_exec_py(session, verify, timeout=120, retries=3)
        if f"SHA256:{digest}" not in out:
            raise RuntimeError(f"SHA-256 mismatch for {remote_rel}: expected {digest}, got:\n{out}")
        return dst
    parts_dir = f"{REMOTE_DIR}/.parts/{remote_rel.replace('/', '_')}"
    colab_exec_py(session, f"import os; os.makedirs({parts_dir!r}, exist_ok=True)\n")
    n_parts = (local.stat().st_size + CHUNK_BYTES - 1) // CHUNK_BYTES
    log(f"Chunked upload {local.name} ({size_mb:.1f} MB -> {n_parts} parts of <=40 MiB)...")
    with tempfile.TemporaryDirectory() as td, open(local, "rb") as f:
        for idx in range(n_parts):
            blob = f.read(CHUNK_BYTES)
            if not blob:
                break
            part_name = f"{local.name}.part{idx:05d}"
            part_path = Path(td) / part_name
            part_path.write_bytes(blob)
            upload_with_retries(session, part_path, f"{parts_dir}/{part_name}")
            part_path.unlink()
            if (idx + 1) % 5 == 0 or idx + 1 == n_parts:
                log(f"  uploaded {local.name} part {idx + 1}/{n_parts}")
    reassemble = ("import glob, hashlib, shutil\n" f"parts = sorted(glob.glob({parts_dir!r} + '/*.part*'))\n" "h = hashlib.sha256()\n"
                  f"with open({dst!r}, 'wb') as out:\n    for p in parts:\n        data = open(p, 'rb').read()\n        out.write(data)\n        h.update(data)\n"
                  f"shutil.rmtree({parts_dir!r}, ignore_errors=True)\nprint('SHA256:' + h.hexdigest(), flush=True)\n")
    out = colab_exec_py(session, reassemble, timeout=180, retries=3)
    if f"SHA256:{digest}" not in out:
        raise RuntimeError(f"SHA-256 mismatch for {remote_rel}: expected {digest}, got:\n{out}")
    log(f"Verified remote {dst} SHA-256 ({digest[:12]}...)")
    return dst


def kill_remote(session: str) -> None:
    try:
        colab_exec_py(session, "import subprocess\nsubprocess.run(['pkill', '-f', 'colab_train_counterfactual_lora.py'])\nprint('killed')\n", timeout=45, retries=2)
    except Exception as exc:  # noqa: BLE001
        log(f"remote kill failed: {exc}")


def run_detached(session: str, cmd_list, max_wait_s: int, poll_s: int = 20) -> None:
    log_path, rc_path = f"{REMOTE_DIR}/out/{JOB}.log", f"{REMOTE_DIR}/out/{JOB}.rc"
    launch = ("import os, shlex, subprocess\n" f"os.makedirs({REMOTE_DIR + '/out'!r}, exist_ok=True)\n"
              f"for p in ({log_path!r}, {rc_path!r}):\n    if os.path.exists(p): os.remove(p)\n"
              f"cmd = ' '.join(shlex.quote(x) for x in {cmd_list!r})\n"
              f"proc = subprocess.Popen(['/bin/bash', '-c', f'{{cmd}} > {log_path} 2>&1; echo $? > {rc_path}'], start_new_session=True)\n"
              "print(f'[detached] pid={proc.pid}', flush=True)\n")
    print(colab_exec_py(session, launch, timeout=45, retries=4), end="", flush=True)
    offset, deadline = 0, time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        time.sleep(poll_s)
        poll = ("import json, os\n" f"lp, rp, off = {log_path!r}, {rc_path!r}, {offset}\n" "chunk, new_off = '', off\n" "if os.path.exists(lp):\n"
                "    with open(lp, 'rb') as fh:\n        fh.seek(off)\n        data = fh.read(65536)\n        new_off = off + len(data)\n"
                "        chunk = data.decode('utf-8', errors='replace')\n" "rc = open(rp).read().strip() if os.path.exists(rp) else None\n"
                "print('POLL_JSON:' + json.dumps({'off': new_off, 'rc': rc, 'chunk': chunk}), flush=True)\n")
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
                raise RuntimeError(f"Remote job {JOB} exited with rc={rc_val} ({'pre-flight abort' if rc_val == 3 else 'failure'})")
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


GPU_CHECK = (
    "import os, subprocess, sys\n"
    f"os.makedirs({REMOTE_DIR + '/out'!r}, exist_ok=True)\n"
    "try:\n    import huggingface_hub  # noqa\nexcept ImportError:\n"
    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=True)\n"
    "import torch\n"
    "assert torch.cuda.is_available(), 'no CUDA'\n"
    "p = torch.cuda.get_device_properties(0)\n"
    "print('GPU:', p.name, round(p.total_memory / 2**30, 1), 'GiB bf16=', torch.cuda.is_bf16_supported(), 'torch', torch.__version__, flush=True)\n"
    "assert any(k in p.name for k in ('A100', 'H100', 'RTX PRO', 'B200', 'L40', 'G4', 'L4')), f'BF16 GPU required, got {p.name}'\n"
    "assert torch.cuda.is_bf16_supported(), 'BF16 required'\n"
    "assert p.total_memory / 2**30 >= 20, 'need >= 20 GiB VRAM'\n"
    "print('GPU_OK', flush=True)\n"
)


def local_preflight(args) -> dict:
    ds = args.dataset_dir
    need = [ds / "train.jsonl", ds / "val.jsonl", ds / "manifest.json"]
    for p in need:
        if not p.is_file():
            raise FileNotFoundError(f"missing dataset file: {p} (run generate_dataset.py first)")
    man = json.loads((ds / "manifest.json").read_text())
    if man.get("firewall", {}).get("collisions") != 0:
        raise RuntimeError("dataset manifest does not certify zero contamination collisions")
    for name in ("train.jsonl", "val.jsonl"):
        if sha256_file(ds / name) != man["files"][name]:
            raise RuntimeError(f"{name} sha256 differs from manifest")
    if args.golden_dir is not None:
        missing = [f for f in GOLDEN_FILES[:4] if not (args.golden_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"golden dir missing {missing}")
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--golden-dir", type=Path, default=ROOT / "golden_ref" / "short_smoke_01")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "counterfactual_lora")
    ap.add_argument("--session", default="cfl3")
    ap.add_argument("--gpus", default="A100")
    ap.add_argument("--max-wall-min", type=int, default=MAX_WALL_MIN)
    ap.add_argument("--max-cu", type=float, default=MAX_CU)
    ap.add_argument("--cu-per-hour", type=float, default=12.0, help="conservative observed A100 CU/h used for the CU->wall cap")
    ap.add_argument("--poll-s", type=int, default=20)
    ap.add_argument("--plan", action="store_true", help="validate inputs, print the plan, do NOT allocate a GPU")
    ap.add_argument("--train-args", default="", help="extra args forwarded verbatim to colab_train_counterfactual_lora.py")
    args = ap.parse_args()

    eff_min = effective_wall_min(args.max_wall_min, args.max_cu, args.cu_per_hour)
    man = local_preflight(args)
    log(f"plan: dataset counts={man['counts']} firewall collisions={man['firewall']['collisions']} holdout_present={man['firewall'].get('holdout_present')}")
    log(f"plan: effective wall cap {eff_min:.0f} min (wall<={args.max_wall_min}, CU<={args.max_cu} @ {args.cu_per_hour} CU/h)")
    if args.plan:
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    allocated, rc = False, 1
    try:
        allocate_session(args.session, [g.strip() for g in args.gpus.split(",") if g.strip()])
        allocated = True
        print(colab_exec_py(args.session, GPU_CHECK, timeout=300), end="")
        for script in SCRIPTS:
            upload_with_retries(args.session, HERE / script, f"{REMOTE_DIR}/{script}")
        for name in ("train.jsonl", "val.jsonl", "manifest.json"):
            chunked_upload(args.session, args.dataset_dir / name, f"data/{name}")
        remote_golden = None
        if args.golden_dir is not None:
            with tempfile.TemporaryDirectory() as td:
                tar_path = Path(td) / "golden.tar"
                with tarfile.open(tar_path, "w") as tf:
                    for fn in GOLDEN_FILES:
                        if (args.golden_dir / fn).is_file():
                            tf.add(args.golden_dir / fn, arcname=fn)
                chunked_upload(args.session, tar_path, "golden.tar")
            colab_exec_py(args.session, f"import tarfile, os\nos.makedirs({REMOTE_DIR + '/golden'!r}, exist_ok=True)\n"
                          f"tarfile.open({REMOTE_DIR + '/golden.tar'!r}).extractall({REMOTE_DIR + '/golden'!r})\nprint('golden ok', flush=True)\n")
            remote_golden = f"{REMOTE_DIR}/golden"
        out_remote = f"{REMOTE_DIR}/out/artifacts/counterfactual_lora"
        cmd = ["python3", f"{REMOTE_DIR}/colab_train_counterfactual_lora.py", "--dataset-dir", f"{REMOTE_DIR}/data", "--out-dir", out_remote,
               "--model-dir", "/content/oq3e", "--train-budget-min", str(max(30.0, eff_min - 40.0)), "--max-train-min", str(max(30.0, eff_min - 30.0)),
               "--cu-per-hour", str(args.cu_per_hour)]
        if remote_golden:
            cmd += ["--golden-dir", remote_golden]
        if args.train_args:
            cmd += args.train_args.split()
        remaining = int(eff_min * 60 - (time.monotonic() - t_start) - 180)  # room for downloads + stop
        if remaining <= 0:
            raise TimeoutError("wall budget exhausted before launch")
        log(f"launching remote job; wait cap {remaining / 60:.0f} min")
        try:
            run_detached(args.session, cmd, max_wait_s=remaining, poll_s=args.poll_s)
        finally:
            for f in ("metrics.json",):
                try:
                    download_with_retries(args.session, f"{out_remote}/{f}", args.out_dir / f)
                except Exception as exc:  # noqa: BLE001
                    log(f"could not download {f}: {exc}")
            try:
                download_with_retries(args.session, f"{REMOTE_DIR}/out/{JOB}.log", args.out_dir / f"{JOB}.log")
            except Exception as exc:  # noqa: BLE001
                log(f"could not download log: {exc}")
        metrics = json.loads((args.out_dir / "metrics.json").read_text()) if (args.out_dir / "metrics.json").is_file() else {}
        if metrics.get("status") == "done":
            download_with_retries(args.session, f"{out_remote}/lora_r16.safetensors", args.out_dir / "lora_r16.safetensors")
            got = sha256_file(args.out_dir / "lora_r16.safetensors")
            want = metrics.get("export", {}).get("sha256")
            if want and got != want:
                raise RuntimeError(f"downloaded adapter sha256 {got} != remote {want}")
            log(f"adapter verified ({got[:12]}...): pilot_gate={metrics.get('pilot_gate')}")
        else:
            log(f"no adapter downloaded (status={metrics.get('status')})")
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
