#!/usr/bin/env python3
"""Bounded Colab L4 launcher for the Production-Targeted MTP Distill R5 run (colab_distill_mtp_r5.py).

  * GPU: `--gpu L4` (22 GiB). The remote preflight accepts ANY native-BF16 CUDA GPU with >= 20 GiB. COLAB_CLI_RETRIES=1.
  * Uploads (4 parallel workers, 40 MiB chunks, per-chunk + whole-file SHA-256 verified remotely before use):
      traces_r5.bin, mtp_golden_r5.bin, R3 mtp_override.safetensors (warm-start/anchor/baseline), and the base pack
      (artifacts/mtp_pack.safetensors -> mtp_base_pack.safetensors; same --pack flow as launch_colab_l4.py, which also takes a
      pre-extracted pack made by extract_mtp_pack.py rather than extracting it itself).
  * Hard caps: <= 8 CU and <= 90 min (CU baseline/rate checked via `colab usage`, 75 s reserved for cleanup).
  * `finally`: `colab stop -s <session>` + `colab usage` (verified zero assignments + billed CU) -- even on Ctrl-C/SIGTERM.
  * Downloads (4 parallel SHA-256-verified 40 MiB parts): distill_metrics.json, train.log and -- only if metrics say improved --
    mtp_override.safetensors  ->  artifacts/distill_r5/.
  * `--plan` prints the full plan as JSON and NEVER calls the colab CLI (no GPU allocated).
Exit codes: 0 = improved override published, 3 = ran cleanly but gate not passed (R3 stays), 1 = error, 2 = bad inputs.
"""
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
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REMOTE = "/content/mtp_distill_r5"
CHUNK = 40 * 1024**2
WORKERS = 4
POLL = 20
CLEANUP = 75  # seconds reserved for bounded stop retries + usage verification
MAX_WALL_MIN, MAX_CU_CAP = 90, 8.0
SCRIPTS = ("qwen4_mtp_torch.py", "colab_distill_mtp.py", "colab_distill_mtp_r5.py")
OUTPUTS = ("distill_metrics.json", "train.log")


def log(text):
    print(f"[r5-colab {time.strftime('%H:%M:%S')}] {text}", flush=True)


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
    """Wall-clock (<= 90 min) and CU (<= 8) governor; every colab call is clipped to the remaining budget."""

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
            raise TimeoutError("wall/CU budget reached (time reserved for Colab stop)")
        return seconds

    def run(self, args, timeout, retries=1):
        for attempt in range(retries):
            try:
                return cli(args, min(timeout, self.remaining()))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                detail = getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or str(exc)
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
            self.rate = max(self.rate, rate + 0.01)  # CLI rounds the rate to cents
            if self.baseline - bal >= self.cu - 1:
                raise TimeoutError("running CU spend reached the reserve threshold")
            self.remaining()
        log(raw.strip())


def wait_ready(budget, session, timeout_s=15):
    """Poll `colab ls /content` (which does not evict sessions on 404) until Jupyter is serving."""
    deadline = time.monotonic() + min(timeout_s, max(6.0, budget.remaining()))
    last_err = ""
    while time.monotonic() < deadline:
        try:
            cli(["ls", "-s", session, "/content"], 12)
            time.sleep(1)
            return
        except (subprocess.SubprocessError, OSError) as exc:
            last_err = getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or str(exc)
            time.sleep(3)
    raise RuntimeError(f"Colab runtime proxy unhealthy (ls /content failed for {timeout_s}s): {last_err.strip()[:160]}")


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
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------
# transfers: 4 parallel workers, 40 MiB chunks, SHA-256 per chunk and per file
# --------------------------------------------------------------------------------------------------------------
def upload_file(budget, session, local: Path, remote_name: str):
    dst = f"{REMOTE}/{remote_name}"
    parts, whole = [], hashlib.sha256()

    def send(path: Path):
        budget.run(["upload", "-s", session, str(path), f"{REMOTE}/parts/{path.name}"], 180, 3)
        path.unlink()

    with tempfile.TemporaryDirectory() as td, local.open("rb") as f, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        idx, done = 0, False
        while not done:
            batch = []
            for _ in range(WORKERS):
                data = f.read(CHUNK)
                if not data:
                    done = True
                    break
                part = Path(td) / f"{remote_name}.part-{idx:05d}"
                part.write_bytes(data)
                parts.append((part.name, len(data), hashlib.sha256(data).hexdigest()))
                whole.update(data)
                batch.append(part)
                idx += 1
            if batch:
                budget.usage()
                list(pool.map(send, batch))
                log(f"uploaded {remote_name}: {idx} part(s) of <=40 MiB")
    if not parts:
        raise ValueError(f"empty input file: {local}")
    digest = whole.hexdigest()
    code = f"""import hashlib, json, os
from pathlib import Path
root, dst = Path({REMOTE!r}) / 'parts', Path({dst!r})
if not dst.exists():
    tmp = dst.with_suffix(dst.suffix + '.tmp')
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
    for name, _, _ in {parts!r}:
        (root / name).unlink(missing_ok=True)
else:
    h = hashlib.sha256()
    with dst.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
print('SHA256:' + json.dumps(h.hexdigest()), flush=True)
"""
    if get_record(remote_py(budget, session, code, 180), "SHA256:") != digest:
        raise RuntimeError(f"remote SHA-256 check failed for {remote_name}")
    log(f"verified remote {dst} sha256={digest[:16]}...")
    return dst, digest


def download_file(budget, session, remote_rel: str, local: Path, expect_sha: str | None = None, expect_bytes: int | None = None):
    """Split on the VM into <=40 MiB parts (contents API is base64 JSON), pull parts with 4 workers, verify SHA-256."""
    src = f"{REMOTE}/out/{remote_rel}"
    split = f"""import hashlib, json
from pathlib import Path
src = Path({src!r})
sizes, shas = [], []
with src.open('rb') as f:
    for i, block in enumerate(iter(lambda: f.read({CHUNK}), b'')):
        (src.parent / f'{{src.name}}.dl{{i:04d}}').write_bytes(block)
        sizes.append(len(block)); shas.append(hashlib.sha256(block).hexdigest())
print('SPLIT:' + json.dumps([sizes, shas]), flush=True)
"""
    sizes, shas = get_record(remote_py(budget, session, split, 90), "SPLIT:")
    if expect_bytes is not None and sum(sizes) != expect_bytes:
        raise RuntimeError(f"remote size mismatch for {remote_rel}: {sum(sizes)} != {expect_bytes}")
    local.parent.mkdir(parents=True, exist_ok=True)

    def get(i):
        part = local.with_name(f"{local.name}.dl{i:04d}")
        budget.run(["download", "-s", session, f"{src}.dl{i:04d}", str(part)], 300, 3)
        if part.stat().st_size != sizes[i] or sha256_file(part) != shas[i]:
            raise RuntimeError(f"download part corrupt: {part.name}")
        return part

    budget.usage()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        parts = list(pool.map(get, range(len(sizes))))
    with local.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
            part.unlink()
    digest = sha256_file(local)
    if expect_sha is not None and digest != expect_sha:
        raise RuntimeError(f"download SHA-256 mismatch for {remote_rel}")
    log(f"downloaded {remote_rel} ({local.stat().st_size} bytes, sha256={digest[:16]}...)")


# --------------------------------------------------------------------------------------------------------------
# plan / remote command
# --------------------------------------------------------------------------------------------------------------
def inputs(args):
    return [
        (args.traces, "traces_r5.bin"),
        (args.golden, "mtp_golden_r5.bin"),
        (args.init_override, "init_override_r3.safetensors"),
        (args.pack, "mtp_base_pack.safetensors"),
    ]


def trainer_cmd(args, lease_s: int | None):
    budget_s = max(300, (lease_s or int(args.max_wall_min * 60)) - 480)
    return ["python3", "-u", f"{REMOTE}/colab_distill_mtp_r5.py",
            "--pack", f"{REMOTE}/mtp_base_pack.safetensors", "--traces", f"{REMOTE}/traces_r5.bin",
            "--golden", f"{REMOTE}/mtp_golden_r5.bin", "--init-override", f"{REMOTE}/init_override_r3.safetensors",
            "--out-dir", f"{REMOTE}/out", "--kmax", "3", "--steps", str(args.steps), "--lr", "8e-6", "--lr-min", "1e-6",
            "--warmup-steps", "15", "--anchor-wd", "0.02", "--grad-clip", "0.5", "--ema-decay", "0.995",
            "--eval-every", "20", "--val-count", "40", "--expect-seqs", "200", "--seed", str(args.seed),
            "--act-fmt", "fp16", "--time-budget-s", str(budget_s)]


def make_plan(args):
    ins = []
    for path, remote in inputs(args):
        ex = path.is_file()
        size = path.stat().st_size if ex else None
        ins.append({"local": str(path), "remote": f"{REMOTE}/{remote}", "exists": ex, "bytes": size,
                    "chunks_40MiB": (size + CHUNK - 1) // CHUNK if size else None})
    return {
        "plan_only": True, "colab_cli_calls": 0, "gpu": args.gpu, "gpu_policy": "any native CUDA BF16 GPU with >= 20 GiB",
        "env": {"COLAB_CLI_RETRIES": "1"},
        "caps": {"max_cu": args.max_cu, "max_wall_min": args.max_wall_min, "cleanup_reserve_s": CLEANUP},
        "parallel_workers": WORKERS, "chunk_bytes": CHUNK, "integrity": "SHA-256 per chunk + per file",
        "scripts": [str(HERE / s) for s in SCRIPTS], "uploads": ins,
        "remote_cmd": shlex.join(trainer_cmd(args, None)),
        "downloads": [f"{REMOTE}/out/mtp_override.safetensors (only if metrics.improved)", *[f"{REMOTE}/out/{o}" for o in OUTPUTS]],
        "publish_dir": str(args.out_dir),
        "finally": ["colab stop -s <session>", "colab usage (verify 0 assignments, billed CU <= cap)"],
        "ready": all(i["exists"] for i in ins),
        "missing": [i["local"] for i in ins if not i["exists"]],
    }


def run_detached(budget, session):
    out = f"{REMOTE}/out"
    lease = int(budget.remaining())
    cmd = shlex.join(["timeout", "--kill-after=5s", str(lease), *trainer_cmd(ARGS, lease)])
    shell = f"{cmd} > train.log 2>&1; rc=$?; printf '%s\\n' \"$rc\" > train.rc.tmp; mv train.rc.tmp train.rc"
    code = f"""import fcntl, json, subprocess
from pathlib import Path
out = Path({out!r})
out.mkdir(parents=True, exist_ok=True)
with (out / 'launch.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    pidfile = out / 'train.pid'
    if not pidfile.exists():
        child = subprocess.Popen(['/bin/bash', '-c', {shell!r}], cwd=out, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        pidfile.write_text(str(child.pid))
    print('PID:' + json.dumps(int(pidfile.read_text())), flush=True)
"""
    log(f"detached R5 trainer PID {get_record(remote_py(budget, session, code), 'PID:')} (lease {lease}s)")
    offset, next_poll = 0, time.monotonic() + POLL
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
                raise RuntimeError(f"R5 trainer failed with rc={rc.strip()}")
            return


def stop_and_check(session, budget):
    for attempt in range(3):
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
            if budget.baseline is not None:
                spent = budget.baseline - balance
                log(f"verified zero Colab assignments; billed {spent:.2f} CU in {(time.monotonic() - budget.start) / 60:.1f} min")
                if spent > budget.cu or time.monotonic() - budget.start > budget.wall_s:
                    raise RuntimeError("verified usage exceeded experiment budget")
            return
    raise RuntimeError(f"cannot verify cleanup for {session}; run `colab stop -s {session}` and `colab usage`")


ARGS = None


def main(argv=None):
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, default=REPO / "artifacts/mtp_pack.safetensors", help="base MTP pack (extract_mtp_pack.py output)")
    ap.add_argument("--traces", type=Path, default=REPO / "artifacts/traces_r5.bin")
    ap.add_argument("--golden", type=Path, default=REPO / "artifacts/mtp_golden_r5.bin")
    ap.add_argument("--init-override", type=Path, default=REPO / "artifacts/distill_r3/mtp_override.safetensors")
    ap.add_argument("--out-dir", type=Path, default=REPO / "artifacts/distill_r5")
    ap.add_argument("--session", default="mtp-r5", help="prefix for a unique session name")
    ap.add_argument("--gpu", default="L4", choices=["L4", "G4", "A100", "H100"], help="Colab GPU type (preflight enforces BF16 + >=20 GiB)")
    ap.add_argument("--max-wall-min", type=float, default=90)
    ap.add_argument("--max-cu", type=float, default=MAX_CU_CAP)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--plan", action="store_true", help="print the plan as JSON; never calls the colab CLI")
    args = ap.parse_args(argv)
    ARGS = args
    if not (CLEANUP / 60 < args.max_wall_min <= MAX_WALL_MIN and 1 < args.max_cu <= MAX_CU_CAP):
        ap.error(f"caps must be <= {MAX_WALL_MIN} minutes / <= {MAX_CU_CAP:g} CU (and leave cleanup reserve)")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}", args.session):
        ap.error("invalid Colab session prefix")
    if args.plan:
        print(json.dumps(make_plan(args), indent=1))
        return 0
    for path, _ in inputs(args):
        if not path.is_file() or path.stat().st_size == 0:
            ap.error(f"missing or empty input: {path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = f"{args.session}-{uuid.uuid4().hex[:8]}"
    rc = 1

    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".incoming-") as temp:
        staging = Path(temp)
        budget = Budget(args.max_wall_min, args.max_cu)
        try:
            budget.usage(before=True)
            log(f"allocating {args.gpu}, session={session}")
            try:
                log(budget.run(["new", "--gpu", args.gpu, "-s", session], 240).strip())
                budget.usage(force=True)
                wait_ready(budget, session)
                preflight = f"""import os, subprocess, sys, torch
if not torch.cuda.is_available():
    raise RuntimeError('No CUDA')
p = torch.cuda.get_device_properties(0)
if p.total_memory < 20 * 2**30 or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise RuntimeError(f'native BF16 GPU >=20 GiB physical VRAM required: {{p}}')
for d in ('out', 'parts'):
    os.makedirs(os.path.join({REMOTE!r}, d), exist_ok=True)
print('PREFLIGHT:true', flush=True)
"""
                if get_record(remote_py(budget, session, preflight, 90, 4), "PREFLIGHT:") is not True:
                    raise RuntimeError("remote preflight failed")
                for name in SCRIPTS:
                    budget.run(["upload", "-s", session, str(HERE / name), f"{REMOTE}/{name}"], 60, 3)
                for path, remote in inputs(args):
                    upload_file(budget, session, path, remote)
                run_detached(budget, session)
                m_local = staging / "distill_metrics.json"
                download_file(budget, session, "distill_metrics.json", m_local)
                try:
                    download_file(budget, session, "train.log", staging / "train.log")
                except Exception as exc:  # log is informational only
                    log(f"train.log download failed: {exc}")
                m = json.loads(m_local.read_text())
                log("metrics: " + json.dumps({k: m.get(k) for k in ("step0_val", "best_raw_val", "best_ema_val", "val_accept_proxy", "step0_accept_proxy", "improved", "best_step", "best_source")}))
                if m.get("improved") is True:
                    ov_sha = m.get("override_sha256")
                    ov_bytes = m.get("override_bytes")
                    if not (isinstance(ov_sha, str) and re.fullmatch(r"[0-9a-f]{64}", ov_sha) and type(ov_bytes) is int and ov_bytes > 0):
                        raise RuntimeError(f"invalid override manifest in metrics: sha={ov_sha!r} bytes={ov_bytes!r}")
                    download_file(budget, session, "mtp_override.safetensors", staging / "mtp_override.safetensors",
                                  expect_sha=ov_sha, expect_bytes=ov_bytes)
                    rc = 0
                else:
                    log("gate NOT passed (min(raw,ema) >= step0_val): no override published; R3 remains the production head")
                    rc = 3
            except BaseException as exc:
                log(f"run error before cleanup: {exc}")
                try:  # best-effort failure log (bounded; the stop below is unconditional)
                    cli(["download", "-s", session, f"{REMOTE}/out/train.log", str(args.out_dir / "train_failed.log")], 60)
                except Exception:
                    pass
                raise
            finally:
                # ALWAYS: colab stop + colab usage (even if `colab new` timed out half-way). Protect it from a second Ctrl-C/SIGTERM.
                handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
                try:
                    stop_and_check(session, budget)
                finally:
                    for sig, old in handlers.items():
                        signal.signal(sig, old)
        except (Exception, KeyboardInterrupt) as exc:
            log(f"ERROR: {exc}")
            rc = 1
        if rc in (0, 3):
            if rc == 3:
                (args.out_dir / "mtp_override.safetensors").unlink(missing_ok=True)
            for p in sorted(staging.iterdir()):
                if p.name in ("mtp_override.safetensors", *OUTPUTS):
                    os.replace(p, args.out_dir / p.name)
            log(f"published {sorted(q.name for q in args.out_dir.iterdir() if q.is_file())} under {args.out_dir}")
    return rc


if __name__ == "__main__":
    def _sigterm(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM")
    signal.signal(signal.SIGTERM, _sigterm)
    raise SystemExit(main())
