#!/usr/bin/env python3
"""Bounded Colab launcher for DFlash2 v4 Q4_g64-QAT distillation.

  * AUTO tries A100, H100, G4, L4, then T4; preflight requires SM 7.5+ and >=14 GiB.
  * Shared 10 CU ceiling across attempts; stop at 9 CU or earlier to reserve cleanup time.
  * 4 parallel workers, 40 MiB chunks, per-chunk + whole-file SHA-256 verification.
  * Unconditional `finally:` stops session + verifies 0 active assignments via `colab usage`.
  * Exit codes: 0 = improved model published, 3 = clean budget stop or no export, 1 = error.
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
REMOTE = "/content/dflash_distill_v4"
CHUNK = 40 * 1024**2
WORKERS = 4
POLL = 20
CLEANUP = 90
MAX_WALL_MIN, MAX_CU_CAP = 90.0, 10.0
CU_RESERVE = 1.0
# Bound the unmetered allocation interval until Colab reports a session rate.
PENDING_RATE = 40.0
AUTO_GPUS = ("A100", "H100", "G4", "L4", "T4")
SCRIPTS = ("dflash2_torch.py", "colab_distill_dflash2.py")


def log(text: str) -> None:
    print(f"[df-colab {time.strftime('%H:%M:%S')}] {text}", flush=True)


class AccountingError(RuntimeError):
    pass


class BudgetStop(TimeoutError):
    pass


def parse_usage(text: str):
    def field(pattern, convert):
        matches = re.findall(pattern, text, flags=re.MULTILINE)
        if len(matches) != 1:
            raise AccountingError(f"cannot verify Colab CU accounting: {text!r}")
        value = convert(matches[0])
        if not math.isfinite(value) or value < 0:
            raise AccountingError(f"invalid Colab CU accounting: {text!r}")
        return value

    number = r"([0-9]+(?:\.[0-9]+)?)"
    return (field(rf"^[ \t]*Current balance:[ \t]*{number} compute units[ \t]*$", float),
            field(rf"^[ \t]*Usage rate:[ \t]*{number}/hr[ \t]*$", float),
            field(r"^[ \t]*Active assignments:[ \t]*([0-9]+)[ \t]*$", int))


def cli(args, timeout: float) -> str:
    p = subprocess.run(
        ["colab", *args],
        text=True,
        capture_output=True,
        timeout=timeout,
        env={**os.environ, "COLAB_CLI_RETRIES": "1", "NO_COLOR": "1"},
    )
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, p.args, p.stdout, p.stderr)
    return p.stdout


class Budget:
    def __init__(self, wall_min: float, cu: float):
        if not CU_RESERVE < cu <= MAX_CU_CAP:
            raise ValueError(f"CU cap must be in ({CU_RESERVE}, {MAX_CU_CAP}]")
        self.start = time.monotonic()
        self.wall_s, self.cu = wall_min * 60.0, cu
        self.rate = self.sampled = self.closed_spend = self.observed_spend = 0.0
        self.baseline = None
        self.active_start = None
        self.rate_verified = False

    @property
    def stop_cu(self) -> float:
        return self.cu - CU_RESERVE

    def spent(self, now: float) -> float:
        estimate = self.closed_spend
        if self.active_start is not None:
            estimate += (now - self.active_start) * self.rate / 3600.0
        # Extrapolate from the balance sample as well, in case billing is ahead of the timer.
        observed = self.observed_spend + max(0.0, now - self.sampled) * self.rate / 3600.0
        return max(estimate, observed)

    def remaining(self) -> float:
        now = time.monotonic()
        spend_left = self.stop_cu - self.spent(now)
        cu_seconds = spend_left * 3600.0 / self.rate if self.rate else math.inf
        seconds = min(self.start + self.wall_s - now, cu_seconds) - CLEANUP
        if spend_left <= 0 or seconds <= 0:
            raise BudgetStop("wall/CU budget reached (time reserved for Colab stop)")
        return seconds

    def begin_attempt(self) -> None:
        if self.baseline is None or self.active_start is not None:
            raise AccountingError("need a verified idle account before allocation")
        self.remaining()
        self.active_start = self.sampled = time.monotonic()
        self.rate = PENDING_RATE
        self.rate_verified = False

    def record_balance(self, balance: float) -> None:
        if self.baseline is None or balance > self.baseline:
            raise AccountingError("CU balance changed inconsistently with the shared baseline")
        spent = round(self.baseline - balance, 2)  # colab usage prints cents of CU
        if spent < self.observed_spend:
            raise AccountingError("CU balance increased during the run")
        if spent > self.cu:
            raise AccountingError(f"shared CU ceiling exceeded: billed {spent:.2f} > {self.cu:.2f}")
        self.observed_spend = max(self.observed_spend, spent)

    def record_stopped(self, balance: float) -> None:
        self.record_balance(balance)
        now = time.monotonic()
        self.closed_spend = max(self.observed_spend, self.closed_spend +
                                (now - self.active_start) * self.rate / 3600.0)
        self.active_start = None
        self.rate = 0.0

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
        try:
            raw = self.run(["usage"], 15)
        except BudgetStop:
            raise
        except (RuntimeError, OSError) as exc:
            raise AccountingError(f"cannot read Colab usage: {exc}") from exc
        bal, rate, count = parse_usage(raw)
        if before:
            if self.baseline is not None or count != 0 or rate != 0:
                raise AccountingError("need one idle Colab baseline so the CU cap is attributable")
            if bal < self.cu:
                raise AccountingError(f"insufficient Colab balance ({bal:.2f} < {self.cu:.2f} CU)")
            self.baseline = bal
        else:
            if self.active_start is None or count != 1 or not 0 < rate <= PENDING_RATE:
                raise AccountingError(f"unexpected Colab assignment count/rate: {count} at {rate:.2f} CU/h")
            self.record_balance(bal)
            rate += 0.01  # round reported rate upward
            self.rate = max(self.rate, rate) if self.rate_verified else rate
            self.rate_verified = True
        self.sampled = time.monotonic()
        log(raw.strip())
        self.remaining()


def wait_ready(budget: Budget, session: str, timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + min(timeout_s, budget.remaining())
    last_err = ""
    while time.monotonic() < deadline:
        try:
            cli(["ls", "-s", session, "/content"], min(25, budget.remaining(), deadline - time.monotonic()))
            return
        except (subprocess.SubprocessError, OSError) as exc:
            last_err = getattr(exc, "stderr", "") or getattr(exc, "stdout", "") or str(exc)
            time.sleep(max(0.0, min(3.0, budget.remaining(), deadline - time.monotonic())))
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
                budget.usage(force=True)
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

    parts = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for start in range(0, len(sizes), WORKERS):
            budget.usage(force=True)
            parts.extend(pool.map(get, range(start, min(start + WORKERS, len(sizes)))))
    with local.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
            part.unlink()
    digest = sha256_file(local)
    if expect_sha is not None and digest != expect_sha:
        raise RuntimeError(f"download SHA-256 mismatch for {remote_rel}")
    log(f"downloaded {remote_rel} ({local.stat().st_size} bytes, sha256={digest[:16]}...)")


def stop_and_check(session: str, budget: Budget) -> None:
    deadline = time.monotonic() + CLEANUP
    handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}

    def cleanup_cli(args, timeout):
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired(args, timeout)
        return cli(args, min(timeout, left))

    try:
        for _ in range(3):
            try:
                log(cleanup_cli(["stop", "-s", session], 15).strip())
            except (subprocess.SubprocessError, OSError) as exc:
                log(f"colab stop: {exc}")
                try:
                    sess_out = cleanup_cli(["sessions"], 8)
                    for ep in re.findall(r"\[\?\]\s+(\S+)", sess_out):
                        log(f"stopping orphan Colab endpoint: {ep}")
                        log(cleanup_cli(["stop", "-s", ep], 15).strip())
                except (subprocess.SubprocessError, OSError) as exc2:
                    log(f"orphan stop: {exc2}")
            time.sleep(max(0.0, min(2, deadline - time.monotonic())))
            try:
                usage = cleanup_cli(["usage"], 10)
                log(usage.strip())
                balance, rate, count = parse_usage(usage)
            except (subprocess.SubprocessError, OSError, AccountingError) as exc:
                log(f"post-stop usage failed: {exc}")
                continue
            if count == 0 and rate == 0:
                budget.record_stopped(balance)
                log(f"verified 0 Colab assignments; shared billed spend={budget.observed_spend:.2f} CU")
                return
        raise AccountingError(f"cannot verify cleanup for {session}; run `colab stop -s {session}` and `colab usage`")
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def gpu_candidates(gpu: str) -> tuple[str, ...]:
    return AUTO_GPUS if gpu == "AUTO" else (gpu,)


def preflight_session(budget: Budget, session: str) -> None:
    wait_ready(budget, session)
    code = f"""import os, torch
if not torch.cuda.is_available():
    raise RuntimeError('No CUDA')
p = torch.cuda.get_device_properties(0)
print('GPU:', p.name, 'SM:', (p.major, p.minor), 'VRAM_GiB:', round(p.total_memory / 2**30, 1), flush=True)
if p.total_memory < 14 * 2**30 or (p.major, p.minor) < (7, 5):
    raise RuntimeError(f'SM >= 7.5 and >=14 GiB required: {{p}}')
for d in ('out', 'parts'):
    os.makedirs(os.path.join({REMOTE!r}, d), exist_ok=True)
print('PREFLIGHT:true', flush=True)
"""
    out = remote_py(budget, session, code, 45, 2)
    log(out.strip())
    if get_record(out, "PREFLIGHT:") is not True:
        raise RuntimeError("remote preflight failed")


def select_session(budget: Budget, session_prefix: str, gpu: str) -> str:
    last_error = None
    for candidate in gpu_candidates(gpu):
        session = f"{session_prefix}-{candidate.lower()}-{uuid.uuid4().hex[:8]}"
        budget.begin_attempt()
        keep = False
        try:
            log(f"allocating {candidate}, session={session}")
            log(budget.run(["new", "--gpu", candidate, "-s", session], 120).strip())
            budget.usage(force=True)
            preflight_session(budget, session)
            budget.usage(force=True)
            keep = True
            return session
        except (AccountingError, BudgetStop):
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            log(f"{candidate} allocation/preflight failed: {exc}")
            last_error = exc
        finally:
            if not keep:
                stop_and_check(session, budget)
    raise RuntimeError("no requested Colab GPU passed allocation and preflight") from last_error


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, nargs="+", required=True)
    ap.add_argument("--replace-traces", type=Path, nargs="+", default=[])
    ap.add_argument("--embed-lm", type=Path, default=REPO / "artifacts/dflash_distill/embed_lm_pack.safetensors")
    ap.add_argument("--init-dir", type=Path, default=REPO / "artifacts/dflash2_qwen4_v3_r2")
    ap.add_argument("--out-dir", type=Path, default=REPO / "artifacts/dflash2_qwen4_v4")
    ap.add_argument("--session", default="df-v4")
    ap.add_argument("--gpu", default="AUTO", choices=("AUTO", *AUTO_GPUS))
    ap.add_argument("--max-wall-min", type=float, default=75.0)
    ap.add_argument("--max-cu", type=float, default=MAX_CU_CAP)
    ap.add_argument("--num-layers", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--passes-per-epoch", type=int, default=1)
    ap.add_argument("--batch-anchors", type=int)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--anchor-wd", type=float, default=0.005)
    ap.add_argument("--first-mismatch-boost", type=float, default=2.0)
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

    remote_replacements = []
    for i, tp in enumerate(args.replace_traces):
        rname = f"replace_traces_{i}.bin"
        upload_list.append((tp, rname))
        remote_replacements.append(f"{REMOTE}/{rname}")

    if args.plan:
        print(
            json.dumps(
                {
                    "gpu": args.gpu,
                    "gpu_order": gpu_candidates(args.gpu),
                    "max_cu": args.max_cu,
                    "stop_cu": args.max_cu - CU_RESERVE,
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
    rc = 1

    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".incoming-") as td:
        staging = Path(td)
        budget = Budget(args.max_wall_min, args.max_cu)
        try:
            budget.usage(before=True)
            session = select_session(budget, args.session, args.gpu)
            try:
                for name in SCRIPTS:
                    budget.run(["upload", "-s", session, str(HERE / name), f"{REMOTE}/{name}"], 60, 3)
                for p, rname in upload_list:
                    upload_file(budget, session, p, rname)

                # Launch detached trainer
                budget.usage(force=True)
                lease = int(budget.remaining())
                time_budget_s = lease - 420  # leave time to export, download and verify
                if time_budget_s <= 0:
                    raise BudgetStop("insufficient budget to start training and retrieve artifacts")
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
                    "--num-layers",
                    str(args.num_layers),
                    "--epochs",
                    str(args.epochs),
                    "--passes-per-epoch",
                    str(args.passes_per_epoch),
                    "--first-mismatch-boost",
                    str(args.first_mismatch_boost),
                    "--device", "cuda",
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
                if args.batch_anchors is not None:
                    tcmd.extend(("--batch-anchors", str(args.batch_anchors)))
                if remote_replacements:
                    tcmd.extend(("--replace-traces", *remote_replacements))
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
                    budget.usage(force=True)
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
                    except BudgetStop:
                        raise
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
                except (AccountingError, BudgetStop):
                    raise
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
                budget.usage(force=True)
            finally:
                stop_and_check(session, budget)
            # Never publish a result until the final spend and cleanup have been verified.
            if summary.get("exported"):
                shutil.move(str(staging / "model.safetensors"), str(args.out_dir / "model.safetensors"))
                cfg = json.loads(init_config.read_text())
                cfg["num_hidden_layers"] = int(args.num_layers)
                if "max_window_layers" in cfg:
                    cfg["max_window_layers"] = int(args.num_layers)
                if "layer_types" in cfg and isinstance(cfg["layer_types"], list) and cfg["layer_types"]:
                    lt0 = cfg["layer_types"][0]
                    cfg["layer_types"] = [lt0] * int(args.num_layers)
                (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
                rc = 0
            else:
                rc = 3
            shutil.move(str(staging / "summary.json"), str(args.out_dir / "summary.json"))
            if (staging / "train.log").exists():
                shutil.move(str(staging / "train.log"), str(args.out_dir / "train.log"))
        except BudgetStop as exc:
            log(f"stopped cleanly: {exc}")
            return 3
        except BaseException as exc:
            log(f"FATAL: {exc}")
            return 1
    return rc


def interrupted(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    sys.exit(main())
