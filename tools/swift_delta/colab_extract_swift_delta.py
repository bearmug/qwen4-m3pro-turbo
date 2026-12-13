#!/usr/bin/env python3
"""Colab-side: extract the Swift-minus-Base attention delta for Qwen4-35B-A3B and export low-rank LoRA overlays.

Streams only the needed BF16 tensor byte ranges from Hugging Face (HTTP Range) for
  ukisai/Swift-Qwen4-35B-A3B   vs   Qwen/Qwen4-35B-A3B
and writes, into --out-dir:
  swift_delta_r{16,32,64}.safetensors   (engine --lora contract: .lora_a/.lora_b F16 + lora_meta.scale F32=1.0)
  swift_svd_report.json                 (per-tensor delta norm, SVD energy / rel. error at several ranks)
  swift_non_attn_audit.json             (exact byte comparison of non-attention tensors, sampled windows for big ones)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SWIFT = "ukisai/Swift-Qwen4-35B-A3B"
BASE = "Qwen/Qwen4-35B-A3B"
ATTN_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))\.weight$"
)
AUDIT_LAYERS = {0, 3, 19, 20, 38, 39}
SKIP_AUDIT = ("ple_embedding", "ngram")
RANKS = (8, 16, 32, 64, 128, 256)
EXPORT_RANKS = (16, 32, 64)


def log(msg: str) -> None:
    print(f"[swift-delta {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=8, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=None)
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16))
    s.headers["User-Agent"] = "Mozilla/5.0"
    return s


SESSION = make_session()


def url_of(repo: str, name: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{name}"


def get_range(repo: str, name: str, start: int, length: int) -> bytes:
    if length <= 0:
        return b""
    hdr = {"Range": f"bytes={start}-{start + length - 1}"}
    for attempt in range(6):
        try:
            r = SESSION.get(url_of(repo, name), headers=hdr, timeout=120)
            if r.status_code in (200, 206):
                data = r.content
                if r.status_code == 200 and len(data) != length:
                    data = data[start:start + length]
                if len(data) == length:
                    return data
        except requests.RequestException as exc:
            log(f"range retry {attempt} {repo}/{name}: {exc}")
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed range fetch {repo}/{name} {start}+{length}")


class Repo:
    def __init__(self, repo: str):
        self.repo = repo
        self.wmap = SESSION.get(url_of(repo, "model.safetensors.index.json"), timeout=60).json()["weight_map"]
        self._hdr: dict[str, tuple[int, dict]] = {}

    def header(self, shard: str) -> tuple[int, dict]:
        if shard not in self._hdr:
            n = struct.unpack("<Q", get_range(self.repo, shard, 0, 8))[0]
            h = json.loads(get_range(self.repo, shard, 8, n))
            self._hdr[shard] = (8 + n, h)
        return self._hdr[shard]

    def info(self, key: str) -> dict:
        shard = self.wmap[key]
        base, h = self.header(shard)
        m = h[key]
        return {"shard": shard, "dtype": m["dtype"], "shape": m["shape"], "start": base + m["data_offsets"][0],
                "nbytes": m["data_offsets"][1] - m["data_offsets"][0]}

    def fetch(self, key: str, off: int = 0, length: int | None = None) -> bytes:
        i = self.info(key)
        length = i["nbytes"] - off if length is None else length
        return get_range(self.repo, i["shard"], i["start"] + off, length)


def audit_one(sw: Repo, bs: Repo, key: str) -> dict:
    a, b = sw.info(key), bs.info(key)
    rec = {"key": key, "shape": a["shape"], "dtype": a["dtype"], "nbytes": a["nbytes"]}
    if a["shape"] != b["shape"] or a["dtype"] != b["dtype"] or a["nbytes"] != b["nbytes"]:
        rec.update(changed=True, note="shape/dtype mismatch", base_shape=b["shape"], base_dtype=b["dtype"])
        return rec
    n = a["nbytes"]
    window = 16 << 20
    if n <= 64 << 20:
        offs = [(0, n)]
        rec["mode"] = "full"
    else:
        offs = [(0, window), ((n // 2) // 16 * 16, window), (n - window, window)]
        rec["mode"] = "3x16MiB-windows"
    total = 0
    for off, ln in offs:
        x, y = sw.fetch(key, off, ln), bs.fetch(key, off, ln)
        total += ln
        if x != y:
            rec.setdefault("windows_differ", []).append(off)
    rec["changed"] = bool(rec.get("windows_differ"))
    rec["bytes_compared"] = total
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/swift_delta/out"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N attention tensors")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from safetensors.torch import save_file

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={dev} torch={torch.__version__}")
    sw, bs = Repo(SWIFT), Repo(BASE)
    log(f"swift keys={len(sw.wmap)} base keys={len(bs.wmap)} identical key set={set(sw.wmap) == set(bs.wmap)}")

    attn_keys = sorted((k for k in sw.wmap if ATTN_RE.match(k)), key=lambda k: (int(ATTN_RE.match(k).group(1)), k))
    if args.limit:
        attn_keys = attn_keys[: args.limit]
    log(f"attention projections to extract: {len(attn_keys)}")

    # ---- non-attention audit ----
    audit_keys = []
    for k in sorted(sw.wmap):
        if ATTN_RE.match(k) or any(s in k for s in SKIP_AUDIT):
            continue
        m = re.search(r"\.layers\.(\d+)\.", k)
        if m and int(m.group(1)) not in AUDIT_LAYERS:
            continue
        audit_keys.append(k)
    log(f"non-attention tensors to audit: {len(audit_keys)}")
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        audit = list(ex.map(lambda k: audit_one(sw, bs, k), audit_keys))
    changed_non_attn = [a for a in audit if a.get("changed")]
    log(f"audit done in {time.time() - t0:.0f}s: changed non-attn tensors = {len(changed_non_attn)} / {len(audit)}")
    for a in changed_non_attn[:40]:
        log(f"  CHANGED non-attn: {a['key']} {a.get('windows_differ') or a.get('note')}")
    (args.out_dir / "swift_non_attn_audit.json").write_text(json.dumps(
        {"audited": len(audit), "changed": len(changed_non_attn), "records": audit}, indent=1))

    # ---- attention delta + SVD ----
    def load_pair(k: str):
        ia, ib = sw.info(k), bs.info(k)
        assert ia["shape"] == ib["shape"] and ia["dtype"] == ib["dtype"] == "BF16", (k, ia, ib)
        xa, xb = sw.fetch(k), bs.fetch(k)
        shape = ia["shape"]
        ta = torch.frombuffer(bytearray(xa), dtype=torch.bfloat16).reshape(shape)
        tb = torch.frombuffer(bytearray(xb), dtype=torch.bfloat16).reshape(shape)
        return ta, tb

    lora = {r: {} for r in EXPORT_RANKS}
    report = []

    def prefix_of(k: str) -> str:
        m = ATTN_RE.match(k)
        return f"language_model.model.layers.{m.group(1)}.{m.group(2)}"

    from collections import deque
    with ThreadPoolExecutor(args.workers) as ex:
        pending = deque()
        nxt = 0
        LOOKAHEAD = 8  # bound host RAM: at most this many BF16 pairs in flight
        for idx, k in enumerate(attn_keys):
            while nxt < len(attn_keys) and len(pending) < LOOKAHEAD:
                pending.append((attn_keys[nxt], ex.submit(load_pair, attn_keys[nxt])))
                nxt += 1
            k2, fut = pending.popleft()
            assert k2 == k
            ta, tb = fut.result()
            frac = (ta != tb).float().mean().item()
            W = ta.to(dev).float()
            Wb = tb.to(dev).float()
            delta = W - Wb
            dfro = delta.norm().item()
            bfro = Wb.norm().item()
            rec = {"key": k, "shape": list(ta.shape), "frac_changed": frac, "delta_fro": dfro, "base_fro": bfro,
                   "rel_delta": dfro / max(bfro, 1e-30), "max_abs": delta.abs().max().item()}
            if dfro > 0:
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                e = S.double() ** 2
                tot = e.sum().item()
                cum = torch.cumsum(e, 0) / tot
                rec["energy"] = {str(r): (cum[min(r, len(S)) - 1].item()) for r in RANKS}
                rec["rel_err_svd"] = {str(r): math.sqrt(max(0.0, 1.0 - rec["energy"][str(r)])) for r in RANKS}
                rec["eff_rank"] = {f"{p}": int((cum < p).sum().item()) + 1 for p in (0.9, 0.95, 0.99, 0.999)}
                rec["top_sv"] = [round(float(v), 4) for v in S[:8].tolist()]
                for R in EXPORT_RANKS:
                    r_use = min(R, S.shape[0])
                    sq = torch.sqrt(S[:r_use].clamp_min(0.0))
                    B = (U[:, :r_use] * sq.unsqueeze(0)).to(torch.float16)
                    A = (sq.unsqueeze(1) * Vh[:r_use, :]).to(torch.float16)
                    recon = B.float() @ A.float()
                    rec[f"fp16_rel_err_r{R}"] = ((recon - delta).norm().item() / dfro)
                    pre = prefix_of(k)
                    lora[R][pre + ".lora_a"] = A.cpu().contiguous()
                    lora[R][pre + ".lora_b"] = B.cpu().contiguous()
                del U, S, Vh
            report.append(rec)
            if (idx + 1) % 10 == 0 or idx + 1 == len(attn_keys):
                log(f"  svd {idx + 1}/{len(attn_keys)}  last={k} frac={frac:.4f} rel_delta={rec['rel_delta']:.4f}")

    for R in EXPORT_RANKS:
        tensors = dict(lora[R])
        tensors["lora_meta.scale"] = torch.tensor([1.0], dtype=torch.float32)
        path = args.out_dir / f"swift_delta_r{R}.safetensors"
        save_file(tensors, str(path))
        log(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(tensors) - 1} tensors)")

    def stat(vals):
        vals = [v for v in vals if v is not None]
        return {"n": len(vals), "mean": statistics.fmean(vals), "median": statistics.median(vals),
                "min": min(vals), "max": max(vals)} if vals else {}

    summary = {
        "attention_tensors": len(report),
        "changed_attention_tensors": sum(1 for r in report if r["delta_fro"] > 0),
        "changed_non_attention_tensors": len(changed_non_attn),
        "frac_changed": stat([r["frac_changed"] for r in report]),
        "rel_delta": stat([r["rel_delta"] for r in report]),
        "energy": {str(r): stat([x["energy"][str(r)] for x in report if "energy" in x]) for r in RANKS},
        "fp16_rel_err": {f"r{R}": stat([x.get(f"fp16_rel_err_r{R}") for x in report]) for R in EXPORT_RANKS},
        "eff_rank_99": stat([x["eff_rank"]["0.99"] for x in report if "eff_rank" in x]),
    }
    (args.out_dir / "swift_svd_report.json").write_text(json.dumps({"summary": summary, "per_tensor": report}, indent=1))
    log("SUMMARY " + json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
