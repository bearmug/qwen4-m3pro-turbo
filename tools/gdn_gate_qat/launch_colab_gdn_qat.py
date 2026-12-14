#!/usr/bin/env python3
"""Launch one bounded A100-80GB Colab session for all three GDN QAT candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

if __package__:
    from . import CANDIDATES, GDN_LAYERS, TEACHER_REV, artifact_name
else:
    from __init__ import CANDIDATES, GDN_LAYERS, TEACHER_REV, artifact_name

HERE = Path(__file__).resolve().parent
REMOTE = "/content/gdn_gate_qat"
CHUNK = 40 * 1024**2
POLL = 20
CLEANUP = 75  # Reserve wall time for bounded stop retries and usage verification.


def log(text):
    print(f"[gdn-colab {time.strftime('%H:%M:%S')}] {text}", flush=True)


def parse_usage(text):
    balance = re.search(r"Current balance:\s*([\d.]+) compute units", text)
    rate = re.search(r"Usage rate:\s*([\d.]+)/hr", text)
    count = re.search(r"Active assignments:\s*(\d+)", text)
    if not (balance and rate and count):
        raise ValueError(f"cannot verify Colab CU accounting: {text!r}")
    return float(balance[1]), float(rate[1]), int(count[1])


def cli(args, timeout):
    p = subprocess.run(["colab", *args], text=True, capture_output=True, timeout=timeout,
                       env={"COLAB_CLI_RETRIES": "1", **os.environ, "NO_COLOR": "1"})
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, p.args, p.stdout, p.stderr)
    return p.stdout


class Budget:
    def __init__(self, wall_min, cu):
        self.start = time.monotonic()
        self.wall_s, self.cu = wall_min * 60, cu
        self.rate = self.sampled = 0.0
        self.baseline = None

    @property
    def limit(self):
        rate_limit = 3600 * (self.cu - 1) / self.rate if self.rate > 0 else math.inf
        return self.start + min(self.wall_s, rate_limit)

    def remaining(self):
        seconds = self.limit - time.monotonic() - CLEANUP
        if seconds <= 0:
            raise TimeoutError("wall/CU budget reached (reserved time for Colab stop)")
        return seconds

    def run(self, args, timeout, retries=1):
        for attempt in range(retries):
            try:
                return cli(args, min(timeout, self.remaining()))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                detail = (getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or str(exc))
                if attempt + 1 == retries:
                    raise RuntimeError(f"colab {args[0]} failed: {detail}") from exc
                log(f"colab {args[0]} failed, retrying: {str(detail).strip()[:300]}")
                time.sleep(min(2, self.remaining()))

    def usage(self, *, before=False, force=False):
        if not (before or force) and time.monotonic() - self.sampled < 60:
            return
        raw = self.run(["usage"], 15)
        bal, rate, count = parse_usage(raw)
        self.sampled = time.monotonic()
        if before:
            if count != 0 or rate != 0:
                raise RuntimeError("start with no active Colab assignments so the CU cap is attributable")
            if bal < self.cu:
                raise RuntimeError(f"insufficient Colab balance ({bal:.2f} < {self.cu:.2f} CU)")
            self.baseline = bal
        else:
            if count != 1 or rate <= 0:
                raise RuntimeError(f"expected exactly one metered assignment, got {count} at {rate:.2f} CU/h")
            self.rate = max(self.rate, rate + 0.01)  # CLI reports rate rounded to cents.
            if self.baseline - bal >= self.cu - 1:
                raise TimeoutError("running CU spend reached the reserve threshold")
            self.remaining()
        log(raw.strip())


def remote_py(budget, session, code, timeout=45, retries=3):
    with tempfile.NamedTemporaryFile("w", suffix=".py") as tmp:
        tmp.write(code)
        tmp.flush()
        return budget.run(["exec", "-s", session, "-f", tmp.name, "--timeout", str(timeout)], timeout + 8, retries)


def get_record(stdout, tag):
    records = [line[len(tag):] for line in stdout.splitlines() if line.startswith(tag)]
    if len(records) != 1:
        raise RuntimeError(f"expected one {tag} record: {stdout!r}")
    return json.loads(records[0])


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def upload_calib(budget, session, local):
    from concurrent.futures import ThreadPoolExecutor
    parts = []
    complete = hashlib.sha256()
    dst = f"{REMOTE}/activations.safetensors"
    with tempfile.TemporaryDirectory() as td, local.open("rb") as f:
        work = []
        for i, data in enumerate(iter(lambda: f.read(CHUNK), b"")):
            part = Path(td) / f"part-{i:04d}"
            part.write_bytes(data)
            parts.append((part.name, len(data), hashlib.sha256(data).hexdigest()))
            complete.update(data)
            work.append((part, len(data)))

        def _send(item):
            part, sz = item
            budget.run(["upload", "-s", session, str(part), f"{REMOTE}/parts/{part.name}"], 120, 3)
            part.unlink()
            log(f"uploaded activation part {part.name} ({sz} bytes)")

        with ThreadPoolExecutor(max_workers=4) as pool:
            for idx in range(0, len(work), 4):
                budget.usage()
                list(pool.map(_send, work[idx:idx + 4]))
    digest = complete.hexdigest()
    if not parts:
        raise ValueError("empty calibration input")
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
    result = get_record(remote_py(budget, session, code, 120), "SHA256:")
    if result != digest:
        raise RuntimeError("Colab activation SHA-256 check failed")
    return dst, digest


def run_detached(budget, session, calib, digest):
    out = f"{REMOTE}/out"
    lease = int(budget.remaining())
    cmd = shlex.join(["timeout", "--kill-after=5s", str(lease), "python3", "-u", f"{REMOTE}/colab_gdn_gate_qat.py",
                      "--calib", calib, "--calib-sha256", digest, "--out-dir", out])
    shell = f"{cmd} > train.log 2>&1; rc=$?; printf '%s\\n' \"$rc\" > train.rc.tmp; mv train.rc.tmp train.rc"
    code = f"""import fcntl, json, subprocess
from pathlib import Path
out = Path({out!r})
with (out / 'launch.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    pidfile = out / 'train.pid'
    if not pidfile.exists():
        child = subprocess.Popen(['/bin/bash', '-c', {shell!r}], cwd=out, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        pidfile.write_text(str(child.pid))
    print('PID:' + json.dumps(int(pidfile.read_text())), flush=True)
"""
    log(f"detached trainer PID {get_record(remote_py(budget, session, code), 'PID:')}")
    offset = 0
    next_poll = time.monotonic() + POLL
    while True:
        time.sleep(max(0, min(next_poll - time.monotonic(), budget.remaining())))
        next_poll = time.monotonic() + POLL
        budget.usage(force=True)
        poll = f"""import json
from pathlib import Path
root = Path({out!r})
rc = (root / 'train.rc').read_text() if (root / 'train.rc').exists() else None
buf = b''
if (root / 'train.log').exists():
    with (root / 'train.log').open('rb') as f:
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


def download(budget, session, staging, digest):
    def get(name):
        budget.usage()
        budget.run(["download", "-s", session, f"{REMOTE}/out/{name}", str(staging / name)], 300, 3)
        return staging / name

    m = json.loads(get("metrics.json").read_text())
    if (m.get("complete") is not True or m.get("teacher_revision") != TEACHER_REV or m.get("calib_sha256") != digest or
            set(m.get("candidates", {})) != CANDIDATES.keys()):
        raise RuntimeError("unexpected metrics provenance or incomplete candidate set")
    for c, bits in CANDIDATES.items():
        rec = m["candidates"][c]
        name = artifact_name(c)
        if (rec["file"] != name or rec["bits"] != list(bits) or
                set(rec["layers"]) != {str(l) for l in GDN_LAYERS}):
            raise RuntimeError(f"incomplete candidate {c}")
        # colab download uses the contents API (base64 JSON). Bound response sizes in both directions.
        split = f"""import json
from pathlib import Path
root = Path({REMOTE + '/out'!r})
with (root / {name!r}).open('rb') as f:
    parts = []
    for i, block in enumerate(iter(lambda: f.read({CHUNK}), b'')):
        part = f'{name}.{{i:04d}}.bin'
        (root / part).write_bytes(block)
        parts.append(len(block))
print('SPLIT:' + json.dumps(parts), flush=True)
"""
        sizes = get_record(remote_py(budget, session, split), "SPLIT:")
        total = rec["bytes"]
        expected = [min(CHUNK, total - off) for off in range(0, total, CHUNK)]
        if not sizes or sizes != expected:
            raise RuntimeError(f"artifact part sizes mismatch: {name}")
        path = staging / name
        with path.open("wb") as out:
            for i, size in enumerate(sizes):
                part = get(f"{name}.{i:04d}.bin")
                if part.stat().st_size != size:
                    raise RuntimeError(f"download part size mismatch: {part.name}")
                out.write(part.read_bytes())
                part.unlink()
        if sha256_file(path) != rec["sha256"]:
            raise RuntimeError(f"download checksum mismatch: {name}")
        log(f"verified {name}")
    budget.usage(force=True)


def stop_and_check(session, budget):
    for _ in range(3):
        # Even if stop fails or allocation timed out, usage must be checked.
        try:
            log(cli(["stop", "-s", session], 20).strip())
        except (subprocess.SubprocessError, OSError) as exc:
            log(f"colab stop: {exc}")
            try:
                sess_out = cli(["sessions"], 15)
                for m in re.finditer(r"\[\?\]\s+(\S+)", sess_out):
                    ep = m.group(1)
                    log(f"stopping orphan Colab endpoint: {ep}")
                    log(cli(["stop", "-s", ep], 20).strip())
            except (subprocess.SubprocessError, OSError) as exc2:
                log(f"colab sessions/orphan stop: {exc2}")
        time.sleep(2)
        try:
            usage = cli(["usage"], 15)
            log(usage.strip())
            balance, rate, count = parse_usage(usage)
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            log(f"post-stop usage failed: {exc}")
            continue
        if count == 0 and rate == 0:
            spent = budget.baseline - balance
            log(f"verified zero Colab assignments; billed {spent:.2f} CU")
            if spent > budget.cu or time.monotonic() - budget.start > budget.wall_s:
                raise RuntimeError("verified usage exceeded experiment budget")
            return
    raise RuntimeError(f"cannot verify cleanup for {session}; check colab stop -s {session} and colab usage")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE.parents[1] / "artifacts/gdn_gate_qat")
    ap.add_argument("--session", default="gdn-qat", help="prefix for a unique session name")
    ap.add_argument("--gpu", default="A100", choices=["A100", "H100", "L4"], help="Colab GPU type")
    ap.add_argument("--max-wall-min", type=float, default=90)
    ap.add_argument("--max-cu", type=float, default=20)
    args = ap.parse_args()
    if not (CLEANUP / 60 < args.max_wall_min <= 90 and 1 < args.max_cu <= 20):
        ap.error("wall/CU caps must fit cleanup reserve and be <=90 minutes / <=20 CU")
    if not args.calib.is_file() or args.calib.stat().st_size == 0:
        ap.error(f"missing or empty activation file: {args.calib}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}", args.session):
        ap.error("invalid Colab session prefix")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = f"{args.session}-{uuid.uuid4().hex[:8]}"

    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".incoming-") as temp:
        staging = Path(temp)
        budget = Budget(args.max_wall_min, args.max_cu)
        try:
            budget.usage(before=True)
            log(f"allocating {args.gpu}, session={session}")
            try:
                log(budget.run(["new", "--gpu", args.gpu, "-s", session], 180).strip())
                budget.usage(force=True)
                preflight = f"""import os, subprocess, sys, torch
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
for d in ('out', 'parts'):
    os.makedirs(os.path.join({REMOTE!r}, d), exist_ok=True)
print('PREFLIGHT:true', flush=True)
"""
                if get_record(remote_py(budget, session, preflight, 90, 1), "PREFLIGHT:") is not True:
                    raise RuntimeError("remote preflight failed")
                for name in ("__init__.py", "quant_gdn_core.py", "colab_gdn_gate_qat.py"):
                    budget.run(["upload", "-s", session, str(HERE / name), f"{REMOTE}/{name}"], 45, 3)
                path, digest = upload_calib(budget, session, args.calib)
                log(f"verified activation SHA-256 {digest}")
                run_detached(budget, session, path, digest)
                download(budget, session, staging, digest)
            finally:
                # Protect bounded cleanup from a second Ctrl-C/SIGTERM while stop/usage are in flight.
                handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
                try:
                    stop_and_check(session, budget)
                finally:
                    for sig, old in handlers.items():
                        signal.signal(sig, old)
        except (Exception, KeyboardInterrupt) as exc:
            log(f"ERROR: {exc}")
            return 1
        for name in (*map(artifact_name, CANDIDATES), "metrics.json"):
            os.replace(staging / name, args.out_dir / name)
    log(f"published all three verified overrides and metrics under {args.out_dir}")
    return 0


if __name__ == "__main__":
    # Let SIGTERM unwind into the same cleanup path as Ctrl-C.
    def _sigterm(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM")
    signal.signal(signal.SIGTERM, _sigterm)
    raise SystemExit(main())
