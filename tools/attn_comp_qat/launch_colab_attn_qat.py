#!/usr/bin/env python3
"""Run N1 on a bounded Colab L4/A100; download one verified delta and merge locally."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safetensors import safe_open

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.attn_comp_qat import BASENAMES, BASE_OVERRIDE, DELTA_FILE, ROOT, default_config
from tools.attn_comp_qat.colab_attn_comp_qat import (
    TEACHER_REPO, TEACHER_REV, atomic_json, check_calib, record_merged,
)
from tools.attn_comp_qat.quant_attn_core import (
    BITS, MIB, candidate_summary, rank_targets, read_targets, require_n1_inventory,
)
from tools.gdn_gate_qat.launch_colab_gdn_qat import (
    CHUNK, CLEANUP, Budget, cli, get_record, remote_py, sha256_file, stop_and_check,
)
from tools.gdn_gate_qat.quant_gdn_core import validate_override as validate_gdn

REMOTE = "/content/attn_comp_qat"
OUT = f"{REMOTE}/out"
WORKERS = 4
POLL = 15
CODE = (
    "tools/attn_comp_qat/__init__.py", "tools/attn_comp_qat/quant_attn_core.py",
    "tools/attn_comp_qat/colab_attn_comp_qat.py", "tools/gdn_gate_qat/__init__.py",
    "tools/gdn_gate_qat/quant_gdn_core.py", "tools/gdn_gate_qat/colab_gdn_gate_qat.py",
)


def log(text):
    print(f"[attn-colab {time.strftime('%H:%M:%S')}] {text}", flush=True)


def upload_calib(budget, session, local, staging):
    """Spool at most four chunks at a time; verify chunk and whole-file SHA on Colab."""
    dst = f"{REMOTE}/activations_attn.safetensors"
    parts, h = [], hashlib.sha256()

    def upload(path):
        budget.run(["upload", "-s", session, str(path), f"{REMOTE}/parts/{path.name}"], 120, 3)
        path.unlink()

    with local.open("rb") as src, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        while True:
            work = []
            for _ in range(WORKERS):
                if not (data := src.read(CHUNK)):
                    break
                part = staging / f"calib.{len(parts):04d}.bin"
                part.write_bytes(data)
                parts.append((part.name, len(data), hashlib.sha256(data).hexdigest()))
                h.update(data)
                work.append(part)
            if not work:
                break
            budget.usage(force=True)
            list(pool.map(upload, work))
    if not parts:
        raise ValueError("empty calibration input")
    digest = h.hexdigest()
    code = f"""import hashlib, json, os, shutil
from pathlib import Path
root, dst = Path({REMOTE!r}) / 'parts', Path({dst!r})
tmp = dst.with_suffix('.tmp')
if not dst.exists():
    h = hashlib.sha256()
    with tmp.open('wb') as out:
        for name, size, expected in {parts!r}:
            data = (root / name).read_bytes()
            if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f'invalid upload chunk: {{name}}')
            h.update(data)
            out.write(data)
    if h.hexdigest() != {digest!r}:
        raise ValueError('reassembled SHA-256 mismatch')
    os.replace(tmp, dst)
    shutil.rmtree(root)
with dst.open('rb') as f:
    print('SHA256:' + json.dumps(hashlib.file_digest(f, 'sha256').hexdigest()), flush=True)
"""
    if get_record(remote_py(budget, session, code, 120), "SHA256:") != digest:
        raise ValueError("remote activation SHA-256 mismatch")
    return dst, digest


def run_detached(budget, session, calib, digest):
    budget.usage(force=True)
    lease = int(budget.remaining()) - 5
    if lease <= 0:
        raise TimeoutError("not enough budget to lease the trainer")
    cmd = shlex.join(["timeout", "--kill-after=5s", str(lease), "python3", "-u",
                      f"{REMOTE}/tools/attn_comp_qat/colab_attn_comp_qat.py", "--config", f"{REMOTE}/config.json",
                      "--calib", calib, "--calib-sha256", digest, "--out-dir", OUT, "--delta-only"])
    shell = f"{cmd} > train.log 2>&1; rc=$?; printf '%s\\n' \"$rc\" > train.rc.tmp; mv train.rc.tmp train.rc"
    launch = f"""import fcntl, json, subprocess
from pathlib import Path
out = Path({OUT!r})
with (out / 'launch.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    pidfile = out / 'train.pid'
    if not pidfile.exists():
        child = subprocess.Popen(['/bin/bash', '-c', {shell!r}], cwd=out, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        pidfile.write_text(str(child.pid))
    print('PID:' + json.dumps(int(pidfile.read_text())), flush=True)
"""
    log(f"detached trainer PID {get_record(remote_py(budget, session, launch), 'PID:')}")
    offset = 0
    while True:
        time.sleep(min(POLL, budget.remaining()))
        budget.usage(force=True)
        poll = f"""import json
from pathlib import Path
root = Path({OUT!r})
rcfile, logfile = root / 'train.rc', root / 'train.log'
rc = rcfile.read_text() if rcfile.exists() else None
buf = b''
if logfile.exists():
    with logfile.open('rb') as f:
        f.seek({offset})
        buf = f.read(32768)
print('POLL:' + json.dumps([len(buf), buf.decode('utf-8', 'replace'), rc]), flush=True)
"""
        n, text, rc = get_record(remote_py(budget, session, poll, 20, 2), "POLL:")
        offset += n
        if text:
            print(text, end="", flush=True)
        if rc is not None and n < 32768:
            if int(rc):
                raise RuntimeError(f"trainer failed with rc={rc.strip()}")
            return


def download(budget, session, staging, targets, calib_digest, config_digest):
    def get(name):
        path = staging / name
        budget.run(["download", "-s", session, f"{OUT}/{name}", str(path)], 120, 3)
        return path

    budget.usage(force=True)
    results = json.loads(get("metrics.json").read_bytes())
    if (results.get("complete") is not True or results.get("teacher_revision") != TEACHER_REV or
            results.get("teacher_repo") != TEACHER_REPO or results.get("calib_sha256") != calib_digest or
            results.get("config_sha256") != config_digest):
        raise ValueError("unexpected metrics provenance or incomplete training")
    records = results["projections"]
    if (results["rate_control_ranking"] != rank_targets(targets, records) or
            results["candidates"] != candidate_summary(targets, records) or
            any(rec["exported_vs_fake_max_abs_err"] != 0.0 for rec in records.values())):
        raise ValueError("inconsistent training metrics")
    rec = results["delta"]
    total = rec["bytes"]
    payload = sum(t.payload_bytes(BITS) for t in targets)
    if (rec["file"] != DELTA_FILE or type(total) is not int or not payload < total <= payload + MIB or
            not re.fullmatch(r"[a-f0-9]{64}", rec["sha256"])):
        raise ValueError("invalid delta manifest")
    split = f"""import hashlib, json
from pathlib import Path
root, name = Path({OUT!r}), {DELTA_FILE!r}
parts = []
with (root / name).open('rb') as f:
    for i, block in enumerate(iter(lambda: f.read({CHUNK}), b'')):
        part = f'{{name}}.{{i:04d}}.bin'
        (root / part).write_bytes(block)
        parts.append([len(block), hashlib.sha256(block).hexdigest()])
print('SPLIT:' + json.dumps(parts), flush=True)
"""
    parts = get_record(remote_py(budget, session, split), "SPLIT:")
    expected_sizes = [min(CHUNK, total - off) for off in range(0, total, CHUNK)]
    if [p[0] for p in parts] != expected_sizes or any(not re.fullmatch(r"[a-f0-9]{64}", p[1]) for p in parts):
        raise ValueError("invalid delta chunk manifest")

    def fetch(item):
        i, (size, digest) = item
        part = get(f"{DELTA_FILE}.{i:04d}.bin")
        if part.stat().st_size != size or sha256_file(part) != digest:
            raise ValueError(f"delta chunk failed SHA-256/size check: {part.name}")
        return part

    delta = staging / DELTA_FILE
    h = hashlib.sha256()
    with delta.open("wb") as out, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for start in range(0, len(parts), WORKERS):
            budget.usage(force=True)
            for path in pool.map(fetch, enumerate(parts[start:start + WORKERS], start)):
                data = path.read_bytes()
                h.update(data)
                out.write(data)
                path.unlink()
    if h.hexdigest() != rec["sha256"]:
        raise ValueError("reassembled delta SHA-256 mismatch")
    log(f"verified {DELTA_FILE} ({total / MIB:.2f} MiB)")
    return results, delta


def preflight(budget, session):
    code = f"""import subprocess, sys, torch
from pathlib import Path
if not torch.cuda.is_available():
    raise RuntimeError('No CUDA')
p = torch.cuda.get_device_properties(0)
if p.total_memory < 20 * 2**30 or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise RuntimeError(f'native BF16 GPU >=20 GiB physical VRAM required: {{p}}')
try:
    from safetensors.torch import save_file
    import requests
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'safetensors>=0.5', 'requests'], check=True)
for d in ('out', 'parts', 'tools/attn_comp_qat', 'tools/gdn_gate_qat'):
    (Path({REMOTE!r}) / d).mkdir(parents=True, exist_ok=True)
print('PREFLIGHT:true', flush=True)
"""
    deadline = time.monotonic() + min(15.0, max(6.0, budget.remaining()))
    ready = False
    last_err = ""
    while time.monotonic() < deadline:
        try:
            cli(["ls", "-s", session, "/content"], 12)
            time.sleep(1)
            ready = True
            break
        except (subprocess.SubprocessError, OSError) as exc:
            last_err = getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or str(exc)
            time.sleep(3)
    if not ready:
        raise RuntimeError(f"Colab runtime proxy unhealthy (ls /content failed for 15s): {last_err.strip()[:160]}")
    if get_record(remote_py(budget, session, code, 90, 4), "PREFLIGHT:") is not True:
        raise RuntimeError("remote preflight failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=default_config())
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--base-override", type=Path, default=BASE_OVERRIDE)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/attn_comp_qat")
    ap.add_argument("--session", default="attn-qat", help="prefix for a unique session name")
    ap.add_argument("--gpu", default="L4", choices=("L4", "G4", "A100", "H100"))
    ap.add_argument("--max-wall-min", type=float, default=60)
    ap.add_argument("--max-cu", type=float, default=10)
    args = ap.parse_args()
    if not (CLEANUP / 60 < args.max_wall_min <= 60 and 1 < args.max_cu <= 10):
        ap.error("wall/CU caps must fit cleanup reserve and be <=60 minutes / <=10 CU")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}", args.session):
        ap.error("invalid Colab session prefix")
    inputs = {args.calib.resolve(), args.config.resolve(), args.base_override.resolve()}
    if inputs & {(args.out_dir / name).resolve() for name in (*BASENAMES.values(), "metrics.json")}:
        ap.error("an output aliases an input")
    session = f"{args.session}-{uuid.uuid4().hex[:8]}"

    try:
        validate_gdn(args.base_override, "z5_o5")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".incoming-") as temp:
            staging = Path(temp)
            config = staging / "config.json"
            config.write_bytes(args.config.read_bytes())
            targets = read_targets(config)
            require_n1_inventory(targets)
            config_digest = sha256_file(config)
            with safe_open(str(args.calib), framework="pt", device="cpu") as sf:
                check_calib(sf, targets)

            budget = Budget(args.max_wall_min, args.max_cu)
            budget.usage(before=True)
            log(f"allocating {args.gpu}, session={session}")
            try:
                log(budget.run(["new", "--gpu", args.gpu, "-s", session], 240).strip())
                budget.usage(force=True)
                preflight(budget, session)
                for name in CODE:
                    budget.usage()
                    budget.run(["upload", "-s", session, str(ROOT / name), f"{REMOTE}/{name}"], 45, 3)
                budget.run(["upload", "-s", session, str(config), f"{REMOTE}/config.json"], 45, 3)
                calib, digest = upload_calib(budget, session, args.calib, staging)
                run_detached(budget, session, calib, digest)
                results, delta = download(budget, session, staging, targets, digest, config_digest)
            finally:
                # A second interrupt must not cut off stop and the post-stop usage check.
                handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
                try:
                    stop_and_check(session, budget)
                finally:
                    for sig, old in handlers.items():
                        signal.signal(sig, old)

            # No paid runtime is needed to validate, merge, or publish the overrides.
            record_merged(results, staging, args.base_override, delta, targets)
            atomic_json(staging / "metrics.json", results)
            for name in (*BASENAMES.values(), "metrics.json"):
                os.replace(staging / name, args.out_dir / name)
    except (Exception, KeyboardInterrupt) as exc:
        log(f"ERROR: {exc}")
        return 1
    log(f"published all three verified overrides and metrics under {args.out_dir}")
    return 0


if __name__ == "__main__":
    def _sigterm(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM")

    signal.signal(signal.SIGTERM, _sigterm)
    raise SystemExit(main())
