#!/usr/bin/env python3
"""Bounded Colab launcher for WS2 on-policy Q4_g64-QAT DFlash2 distillation.

  * GPU: `--gpu A100` (default) or `L4` (preflight verifies native BF16 + >=20 GiB VRAM).
  * Hard caps: <= 15 CU and <= 90 min (CU baseline/rate checked via `colab usage`, 90s reserved for stop).
  * 4 parallel workers, 40 MiB chunks, per-chunk + whole-file SHA-256 verification.
  * Unconditional `finally:` stops session + verifies 0 active assignments via `colab usage`.
  * Exit codes: 0 = improved model.safetensors published, 3 = ran cleanly but gate not passed, 1 = error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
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
REMOTE = "/content/dflash_distill_v3"
CHUNK = 40 * 1024**2
WORKERS = 4
POLL = 20
CLEANUP = 90
MAX_WALL_MIN, MAX_CU_CAP = 90.0, 20.0
SCRIPTS = ("dflash2_torch.py", "colab_distill_dflash2.py")


def log(text: str) -> None:
    print(f"[df-colab {time.strftime('%H:%M:%S')}] {text}", flush=True)


def parse_usage(text: str):
    balance = re.search(r"Current balance:\s*([\d.]+) compute units", text)
    rate = re.search(r"Usage rate:\s*([\d.]+)/hr", text)
    count = re.search(r"Active assignments:\s*(\d+)", text)
    if not (balance and rate and count):
        raise ValueError(f"cannot verify Colab CU accounting: {text!r}")
    return float(balance[1]), float(rate[1]), int(count[1])


def cli(args, timeout: float) -> str:
    p = subprocess.run(
        ["colab", *args],
        text=True,
        capture_output=True,
        timeout=timeout,
        env={"COLAB_CLI_RETRIES": "1", **os.environ, "NO_COLOR": "1"},
    )
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, p.args, p.stdout, p.stderr)
    return p.stdout


class Budget:
    def __init__(self, wall_min: float, cu: float):
        self.start = time.monotonic()
        self.wall_s, self.cu = wall_min * 60.0, cu
        self.rate = self.sampled = 0.0
        self.baseline = None

    @property
    def limit(self) -> float:
        rate_limit = 3600.0 * (self.cu - 1.0) / self.rate if self.rate > 0 else math.inf
        return self.start + min(self.wall_s, rate_limit)

    def remaining(self) -> float:
        seconds = self.limit - time.monotonic() - CLEANUP
        if seconds <= 0:
            raise TimeoutError("wall/CU budget reached (time reserved for Colab stop)")
        return seconds

    def run(self, args, timeout: float, retries: int = 1) -> str:
        for attempt in range(retries):
            try:
                return cli(args, min(timeout, self.remaining()))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                detail = getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or str(exc)
                if attempt + 1 == retries:
                    raise RuntimeError(f"colab {args[0]} failed: {detail}") from exc
                log(f"colab {args[0]} failed, retrying: {str(detail).strip()[:240]}")
                time.sleep(min(2.0, self.remaining()))
        raise RuntimeError("unreachable")

    def usage(self, *, before: bool = False, force: bool = False) -> None:
        if not (before or force) and time.monotonic() - self.sampled < 60.0:
            return
        raw = self.run(["usage"], 15)
        bal, rate, count = parse_usage(raw)
        self.sampled = time.monotonic()
        if before:
            if count != 0 or rate != 0:
                raise RuntimeError("start with no active Colab assignments so CU cap is attributable")
            if bal < self.cu:
                raise RuntimeError(f"insufficient Colab balance ({bal:.2f} < {self.cu:.2f} CU)")
            self.baseline = bal
        else:
            if count != 1 or rate <= 0:
                raise RuntimeError(f"expected 1 active assignment, got {count} at {rate:.2f} CU/h")
            self.rate = max(self.rate, rate + 0.01)
            if self.baseline - bal >= self.cu - 1.0:
                raise TimeoutError("running CU spend reached reserve threshold")
            self.remaining()
        log(raw.strip())


def wait_ready(budget: Budget, session: str, timeout_s: float = 30.0) -> None:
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
    raise RuntimeError(f"Colab proxy unhealthy: {last_err.strip()[:160]}")


def remote_py(budget: Budget, session: str, code: str, timeout: int = 45, retries: int = 3) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py") as tmp:
        tmp.write(code)
        tmp.flush()
        return budget.run(["exec", "-s", session, "-f", tmp.name, "--timeout", str(timeout)], timeout + 10, retries)


def get_record(stdout: str, tag: str):
    records = [line[len(tag) :] for line in stdout.splitlines() if line.startswith(tag)]
    if len(records) != 1:
        raise RuntimeError(f"expected one {tag} record: {stdout!r}")
    return json.loads(records[0])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def upload_file(budget: Budget, session: str, local: Path, remote_name: str) -> str:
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
    digest = whole.hexdigest()
    code = f"""import hashlib, json, os
from pathlib import Path
root, dst = Path({REMOTE!r}) / 'parts', Path({dst!r})
if not dst.exists():
    tmp = dst.with_suffix(dst.suffix + '.tmp')
    h = hashlib.sha256()
    with tmp.open('wb') as out:
        for i_p, (name, size, expected) in enumerate({parts!r}):
            data = (root / name).read_bytes()
            if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f'invalid upload chunk: {{name}}')
            h.update(data)
            out.write(data)
            if (i_p + 1) % 10 == 0:
                print(f'reassemble {{i_p+1}}/{len(parts)}', flush=True)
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
    return dst


def download_file(
    budget: Budget,
    session: str,
    remote_rel: str,
    local: Path,
    expect_sha: str | None = None,
    expect_bytes: int | None = None,
) -> None:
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


def stop_and_check(session: str, budget: Budget) -> None:
    for _ in range(3):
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
                log(f"orphan stop: {exc2}")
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
                log(f"verified 0 Colab assignments; billed {spent:.2f} CU in {(time.monotonic() - budget.start) / 60:.1f} min")
            return
    raise RuntimeError(f"cannot verify cleanup for {session}; run `colab stop -s {session}` and `colab usage`")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, nargs="+", required=True)
    ap.add_argument("--embed-lm", type=Path, default=REPO / "artifacts/dflash_distill/embed_lm_pack.safetensors")
    ap.add_argument("--init-dir", type=Path, default=REPO / "artifacts/dflash2_qwen4")
    ap.add_argument("--out-dir", type=Path, default=REPO / "artifacts/dflash2_qwen4_v3")
    ap.add_argument("--session", default="df-v3")
    ap.add_argument("--gpu", default="A100", choices=["L4", "G4", "A100", "H100"])
    ap.add_argument("--max-wall-min", type=float, default=75.0)
    ap.add_argument("--max-cu", type=float, default=15.0)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--passes-per-epoch", type=int, default=2)
    ap.add_argument("--batch-anchors", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--anchor-wd", type=float, default=0.01)
    ap.add_argument("--min-gain", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()

    if not (CLEANUP / 60 < args.max_wall_min <= MAX_WALL_MIN and 1.0 < args.max_cu <= MAX_CU_CAP):
        ap.error(f"caps must be <= {MAX_WALL_MIN} min and <= {MAX_CU_CAP} CU")

    init_weights = args.init_dir / "model.safetensors"
    init_config = args.init_dir / "config.json"
    upload_list = [
        (init_weights, "init_model.safetensors"),
        (args.embed_lm, "embed_lm_pack.safetensors"),
    ]
    remote_traces = []
    for i, tp in enumerate(args.traces):
        rname = f"traces_{i}.bin"
        upload_list.append((tp, rname))
        remote_traces.append(f"{REMOTE}/{rname}")

    if args.plan:
        print(
            json.dumps(
                {
                    "gpu": args.gpu,
                    "max_cu": args.max_cu,
                    "max_wall_min": args.max_wall_min,
                    "uploads": [
                        {"local": str(p), "remote": f"{REMOTE}/{rn}", "exists": p.is_file(), "bytes": p.stat().st_size if p.is_file() else 0}
                        for p, rn in upload_list
                    ],
                    "out_dir": str(args.out_dir),
                },
                indent=2,
            )
        )
        return 0

    for p, _ in upload_list:
        if not p.is_file() or p.stat().st_size == 0:
            ap.error(f"missing or empty input: {p}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = f"{args.session}-{uuid.uuid4().hex[:8]}"
    rc = 1

    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".incoming-") as td:
        staging = Path(td)
        budget = Budget(args.max_wall_min, args.max_cu)
        try:
            budget.usage(before=True)
            log(f"allocating {args.gpu}, session={session}")
            try:
                log(budget.run(["new", "--gpu", args.gpu, "-s", session], 240).strip())
                budget.usage(force=True)
                wait_ready(budget, session)
                preflight = f"""import os, torch
if not torch.cuda.is_available():
    raise RuntimeError('No CUDA')
p = torch.cuda.get_device_properties(0)
print('GPU:', p.name, 'VRAM_GiB:', round(p.total_memory / 2**30, 1), flush=True)
if p.total_memory < 20 * 2**30 or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise RuntimeError(f'native BF16 >=20 GiB required: {{p}}')
for d in ('out', 'parts'):
    os.makedirs(os.path.join({REMOTE!r}, d), exist_ok=True)
print('PREFLIGHT:true', flush=True)
"""
                out_pf = remote_py(budget, session, preflight, 90, 4)
                log(out_pf.strip())
                if get_record(out_pf, "PREFLIGHT:") is not True:
                    raise RuntimeError("remote preflight failed")

                for name in SCRIPTS:
                    budget.run(["upload", "-s", session, str(HERE / name), f"{REMOTE}/{name}"], 60, 3)
                for p, rname in upload_list:
                    upload_file(budget, session, p, rname)

                # Launch detached trainer
                lease = int(budget.remaining())
                time_budget_s = max(300, lease - 420)
                tcmd = [
                    "python3",
                    "-u",
                    f"{REMOTE}/colab_distill_dflash2.py",
                    "--traces",
                    *remote_traces,
                    "--init-weights",
                    f"{REMOTE}/init_model.safetensors",
                    "--embed-lm",
                    f"{REMOTE}/embed_lm_pack.safetensors",
                    "--out-dir",
                    f"{REMOTE}/out",
                    "--epochs",
                    str(args.epochs),
                    "--passes-per-epoch",
                    str(args.passes_per_epoch),
                    "--batch-anchors",
                    str(args.batch_anchors),
                    "--lr",
                    str(args.lr),
                    "--anchor-wd",
                    str(args.anchor_wd),
                    "--min-gain",
                    str(args.min_gain),
                    "--seed",
                    str(args.seed),
                    "--time-budget-s",
                    str(time_budget_s),
                ]
                out_dir_r = f"{REMOTE}/out"
                shell = f"{shlex.join(['timeout', '--kill-after=5s', str(lease), *tcmd])} > train.log 2>&1; rc=$?; printf '%s\\n' \"$rc\" > train.rc.tmp; mv train.rc.tmp train.rc"
                launch_code = f"""import fcntl, json, subprocess
from pathlib import Path
out = Path({out_dir_r!r})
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
                pid = get_record(remote_py(budget, session, launch_code), "PID:")
                log(f"detached trainer PID {pid} (lease {lease}s, time_budget {time_budget_s}s)")

                offset, next_poll = 0, time.monotonic() + POLL
                poll_fails = 0
                while True:
                    time.sleep(max(0.0, min(next_poll - time.monotonic(), budget.remaining())))
                    next_poll = time.monotonic() + POLL
                    try:
                        budget.usage(force=True)
                    except Exception as u_exc:
                        log(f"transient usage poll warning: {str(u_exc)[:160]}")
                    poll_code = f"""import json
from pathlib import Path
root = Path({out_dir_r!r})
rc = (root / 'train.rc').read_text() if (root / 'train.rc').exists() else None
buf = b''
if (root / 'train.log').exists():
    with (root / 'train.log').open('rb') as f:
        f.seek({offset})
        buf = f.read(32768)
print('POLL:' + json.dumps([len(buf), buf.decode('utf-8', 'replace'), rc]), flush=True)
"""
                    try:
                        n, text, rc_s = get_record(remote_py(budget, session, poll_code, 30, 3), "POLL:")
                        poll_fails = 0
                    except Exception as p_exc:
                        poll_fails += 1
                        log(f"transient poll error ({poll_fails}/10): {str(p_exc)[:180]}")
                        if poll_fails >= 10:
                            raise
                        time.sleep(min(10.0, budget.remaining()))
                        continue
                    offset += n
                    if text:
                        print(text, end="", flush=True)
                    if rc_s is not None and n < 32768:
                        if int(rc_s.strip()):
                            raise RuntimeError(f"trainer failed rc={rc_s.strip()}")
                        break

                download_file(budget, session, "summary.json", staging / "summary.json")
                try:
                    download_file(budget, session, "train.log", staging / "train.log")
                except Exception as exc:
                    log(f"train.log download skipped: {exc}")

                summary = json.loads((staging / "summary.json").read_text())
                log(
                    f"summary: base_R={summary['base_q4']['R_sel']:.4f} -> best_R={summary['best_q4']['R_sel']:.4f} "
                    f"(gain={summary['gain_r_sel_q4']:+.4f}, exported={summary['exported']}, R12_extrap={summary['r12_geometric_extrap']:.3f})"
                )
                if summary.get("exported"):
                    download_file(
                        budget,
                        session,
                        "model.safetensors",
                        staging / "model.safetensors",
                        expect_sha=summary.get("model_sha256"),
                        expect_bytes=summary.get("model_bytes"),
                    )
                    shutil.move(str(staging / "model.safetensors"), str(args.out_dir / "model.safetensors"))
                    shutil.copy2(str(init_config), str(args.out_dir / "config.json"))
                    rc = 0
                else:
                    rc = 3
                shutil.move(str(staging / "summary.json"), str(args.out_dir / "summary.json"))
                if (staging / "train.log").exists():
                    shutil.move(str(staging / "train.log"), str(args.out_dir / "train.log"))
            except BaseException as exc:
                log(f"run error before cleanup: {exc}")
                try:
                    cli(["download", "-s", session, f"{REMOTE}/out/train.log", str(args.out_dir / "train_failed.log")], 60)
                except Exception:
                    pass
                raise
            finally:
                handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
                try:
                    stop_and_check(session, budget)
                finally:
                    for sig, h in handlers.items():
                        signal.signal(sig, h)
        except BaseException as exc:
            log(f"FATAL: {exc}")
            return 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
