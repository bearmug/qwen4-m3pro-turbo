#!/usr/bin/env python3
"""Local driver for the Colab GPU distillation run.

  1. chunked upload (<= 40 MB parts, remote `cat` reassembly + sha256 check) so a single `colab upload` never times out
  2. detached remote run (colab_run_detached; immune to websocket drops) polled via a DONE/FAILED marker file
  3. download mtp_override.safetensors (~25 MB) + distill_metrics.json
  4. ALWAYS stop the Colab VM in `finally:`

The Colab CLI surface is wrapped by shell templates (override with flags / env) because the exact subcommand spelling is
environment specific:  {src} {dst} {cmd} are substituted with shlex quoting.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHUNK = 40 * 1024 * 1024
REMOTE_DIR = "/content/mtp_distill"

DEFAULT_TEMPLATES = {
    "upload": os.environ.get("QWEN4_COLAB_UPLOAD", "colab upload {src} {dst}"),
    "exec": os.environ.get("QWEN4_COLAB_EXEC", "colab exec {cmd}"),
    "detached": os.environ.get("QWEN4_COLAB_DETACHED", "colab_run_detached {cmd}"),
    "download": os.environ.get("QWEN4_COLAB_DOWNLOAD", "colab download {src} {dst}"),
    "stop": os.environ.get("QWEN4_COLAB_STOP", "colab stop"),
}


class Colab:
    def __init__(self, templates: dict, dry_run: bool = False):
        self.t, self.dry = templates, dry_run

    def _run(self, key: str, check: bool = True, timeout: float | None = None, **kw) -> subprocess.CompletedProcess:
        argv = shlex.split(self.t[key].format(**{k: shlex.quote(str(v)) for k, v in kw.items()}))
        print("[colab]", " ".join(argv)[:240], flush=True)
        if self.dry:
            return subprocess.CompletedProcess(argv, 0, "", "")
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"{key} failed rc={r.returncode}: {r.stderr.strip()[-500:] or r.stdout.strip()[-500:]}")
        return r

    def exec(self, cmd: str, **kw):
        return self._run("exec", cmd=cmd, **kw)

    def upload(self, src: Path, dst: str):
        return self._run("upload", src=src, dst=dst, timeout=900)

    def detached(self, cmd: str):
        return self._run("detached", cmd=cmd)

    def download(self, src: str, dst: Path):
        return self._run("download", src=src, dst=dst, timeout=900)

    def stop(self):
        return self._run("stop", check=False, timeout=120)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def chunked_upload(c: Colab, local: Path, remote_name: str):
    """Split into <=40 MB parts, upload each, `cat` them back together remotely and verify sha256."""
    digest = sha256_file(local)
    parts_dir = f"{REMOTE_DIR}/.parts/{remote_name}"
    c.exec(f"mkdir -p {shlex.quote(parts_dir)}")
    names = []
    with tempfile.TemporaryDirectory() as td, open(local, "rb") as f:
        i = 0
        while True:
            blob = f.read(CHUNK)
            if not blob:
                break
            pn = f"{remote_name}.part{i:05d}"
            pp = Path(td) / pn
            pp.write_bytes(blob)
            for attempt in range(3):
                try:
                    c.upload(pp, f"{parts_dir}/{pn}")
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"[upload] {pn} attempt {attempt + 1} failed: {e}", file=sys.stderr)
                    if attempt == 2:
                        raise
                    time.sleep(5 * (attempt + 1))
            pp.unlink()
            names.append(pn)
            i += 1
    dst = f"{REMOTE_DIR}/{remote_name}"
    c.exec(f"cd {shlex.quote(parts_dir)} && cat {remote_name}.part* > {shlex.quote(dst)} && sha256sum {shlex.quote(dst)}")
    if not c.dry:
        r = c.exec(f"sha256sum {shlex.quote(dst)}")
        if digest not in r.stdout:
            raise RuntimeError(f"sha256 mismatch for {remote_name}: local {digest}, remote {r.stdout.strip()}")
    c.exec(f"rm -rf {shlex.quote(parts_dir)}")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("distill_out"))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--poll-s", type=float, default=30.0)
    ap.add_argument("--timeout-s", type=float, default=4 * 3600)
    ap.add_argument("--extra", default="", help="extra args passed to colab_distill_mtp.py")
    ap.add_argument("--dry-run", action="store_true")
    for k, v in DEFAULT_TEMPLATES.items():
        ap.add_argument(f"--{k}-cmd", default=v)
    args = ap.parse_args()

    c = Colab({k: getattr(args, f"{k}_cmd") for k in DEFAULT_TEMPLATES}, dry_run=args.dry_run)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rc = 1
    try:
        c.exec(f"mkdir -p {REMOTE_DIR}/out && rm -f {REMOTE_DIR}/out/DONE {REMOTE_DIR}/out/FAILED")
        c.exec("pip -q install safetensors numpy 2>&1 | tail -1")
        for f in ("qwen4_mtp_torch.py", "colab_distill_mtp.py"):
            c.upload(HERE / f, f"{REMOTE_DIR}/{f}")
        pack = chunked_upload(c, args.pack, "mtp_pack.safetensors")
        traces = chunked_upload(c, args.traces, "traces.bin")
        golden = chunked_upload(c, args.golden, "mtp_golden.bin")
        run = (
            f"cd {REMOTE_DIR} && (python colab_distill_mtp.py --pack {pack} --traces {traces} --golden {golden} "
            f"--out-dir {REMOTE_DIR}/out --steps {args.steps} --lr {args.lr} {args.extra} > {REMOTE_DIR}/out/train.log 2>&1 "
            f"&& touch {REMOTE_DIR}/out/DONE || touch {REMOTE_DIR}/out/FAILED)"
        )
        c.detached(run)
        t0 = time.time()
        while not args.dry_run:
            if time.time() - t0 > args.timeout_s:
                raise TimeoutError("remote distillation timed out")
            time.sleep(args.poll_s)
            try:
                ls = c.exec(f"ls {REMOTE_DIR}/out").stdout.split()
                tail = c.exec(f"tail -n 2 {REMOTE_DIR}/out/train.log", check=False).stdout
            except Exception as e:  # noqa: BLE001  (transient websocket / CLI hiccup: the detached job keeps running)
                print(f"[poll] transient error: {e}", file=sys.stderr)
                continue
            print(tail.strip()[-400:], flush=True)
            if "FAILED" in ls:
                c.download(f"{REMOTE_DIR}/out/train.log", args.out_dir / "train.log")
                raise RuntimeError("remote run FAILED (see train.log; parity gate failure exits with code 2)")
            if "DONE" in ls:
                break
        for n in ("mtp_override.safetensors", "distill_metrics.json", "train.log"):
            c.download(f"{REMOTE_DIR}/out/{n}", args.out_dir / n)
        print(f"[done] downloaded to {args.out_dir} -> use QWEN4_MTP_OVERRIDE={args.out_dir / 'mtp_override.safetensors'}")
        rc = 0
    except Exception as e:  # noqa: BLE001
        print(f"[error] {e}", file=sys.stderr)
        rc = 1
    finally:
        try:
            c.stop()  # ALWAYS release the Colab VM
        except Exception as e:  # noqa: BLE001
            print(f"[stop] failed: {e}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
