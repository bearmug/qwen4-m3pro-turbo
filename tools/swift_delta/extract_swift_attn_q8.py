#!/usr/bin/env python3
"""Stream the 130 Swift attention projections (8-bit gs64, U32 + BF16 scales/biases) from
mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp into one small safetensors override (~1.3 GB), bytes verbatim."""
from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import argparse
SOURCES = {"ukisai-mlx8": ("ukisai/Swift-Qwen4-35B-A3B-MLX-8bit", "swift_attn_q8_g64_override.safetensors"),
           "oq8e": ("mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp", "swift_attn_q8_override.safetensors")}
REPO = SOURCES["ukisai-mlx8"][0]
OUT_NAME = SOURCES["ukisai-mlx8"][1]
OUT = Path(__file__).resolve().parents[2] / "artifacts" / "swift_delta"
ATTN = re.compile(r"^language_model\.model\.layers\.(\d+)\.(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj))\.(weight|scales|biases)$")
KN = {"self_attn.q_proj": (2048, 8192), "self_attn.k_proj": (2048, 512), "self_attn.v_proj": (2048, 512),
      "self_attn.o_proj": (4096, 2048), "linear_attn.in_proj_qkv": (2048, 8192), "linear_attn.in_proj_z": (2048, 4096),
      "linear_attn.out_proj": (4096, 2048)}
S = requests.Session()
S.mount("https://", HTTPAdapter(max_retries=Retry(total=8, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=None), pool_maxsize=16))
S.headers["User-Agent"] = "Mozilla/5.0"


def url(n): return f"https://huggingface.co/{REPO}/resolve/main/{n}"


def rng(shard, start, length):
    for a in range(6):
        try:
            r = S.get(url(shard), headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=180)
            if r.status_code in (200, 206) and len(r.content) == length:
                return r.content
        except requests.RequestException as e:
            print("retry", shard, e, flush=True)
        time.sleep(2 * (a + 1))
    raise RuntimeError(f"range failed {shard} {start}+{length}")


def main() -> int:
    global REPO, OUT_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=sorted(SOURCES), default="ukisai-mlx8")
    REPO, OUT_NAME = SOURCES[ap.parse_args().source]
    OUT.mkdir(parents=True, exist_ok=True)
    wm = S.get(url("model.safetensors.index.json"), timeout=60).json()["weight_map"]
    keys = sorted(k for k in wm if ATTN.match(k))
    assert len(keys) == 390, f"expected 390 attention tensors, got {len(keys)}"
    hdrs = {}
    for shard in sorted({wm[k] for k in keys}):
        n = struct.unpack("<Q", rng(shard, 0, 8))[0]
        hdrs[shard] = (8 + n, json.loads(rng(shard, 8, n)))
    items = []
    gs_seen = set()
    for k in keys:
        m = ATTN.match(k)
        K, N = KN[m.group(2)]
        base, h = hdrs[wm[k]]
        t = h[k]
        words = t["shape"][1] if m.group(3) == "weight" else None
        if m.group(3) == "weight":
            assert t["dtype"] == "U32" and t["shape"][0] == N, (k, t)
            bits = t["shape"][1] * 32 // K
            assert t["shape"][1] * 32 == K * bits and bits in (3, 4, 5, 6, 8), (k, t)
        else:
            assert t["dtype"] in ("BF16", "F16") and len(t["shape"]) == 2 and t["shape"][0] == N, (k, t)
            gs = K // t["shape"][1]
            assert gs * t["shape"][1] == K and gs in (32, 64, 128) and (gs & (gs - 1)) == 0, (k, t, gs)
            gs_seen.add(gs)
            assert gs == 64, f"{k}: group size {gs} != 64 (fused decode kernels need gs64)"
        s, e = t["data_offsets"]
        items.append((k, wm[k], base + s, e - s, t["dtype"], t["shape"]))
    print(f"group sizes seen: {sorted(gs_seen)}")
    print(f"validated {len(items)} tensors; total {sum(i[3] for i in items) / 1e6:.1f} MB", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        blobs = list(ex.map(lambda i: rng(i[1], i[2], i[3]), items))
    print(f"downloaded in {time.time() - t0:.0f}s", flush=True)
    import numpy as np
    import torch
    conv = 0
    for i, (k, sh_, st_, n_, dt, shp) in enumerate(items):
        if dt == "F16":  # engine reads BF16 scales/biases
            t16 = torch.frombuffer(bytearray(blobs[i]), dtype=torch.float16).reshape(shp)
            assert torch.isfinite(t16.float()).all(), k
            blobs[i] = t16.to(torch.bfloat16).view(torch.int16).numpy().tobytes()
            items[i] = (k, sh_, st_, n_, "BF16", shp)
            conv += 1
    print(f"converted {conv} F16 scale/bias tensors to BF16", flush=True)
    header, off = {}, 0
    for (k, _, _, n, dt, sh) in items:
        header[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + n]}
        off += n
    header["__metadata__"] = {"format": "pt", "source": REPO, "kind": "swift_attn_q8_override"}
    hj = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    path = OUT / OUT_NAME
    h256 = hashlib.sha256()
    with open(path, "wb") as f:
        for part in (struct.pack("<Q", len(hj)), hj, *blobs):
            f.write(part)
            h256.update(part)
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        names = list(f.keys())
        assert len(names) == 390
        import torch
        for k in names:
            if k.endswith((".scales", ".biases")):
                assert torch.isfinite(f.get_tensor(k).float()).all(), k
    (OUT / (OUT_NAME + ".manifest.json")).write_text(json.dumps(
        {"repo": REPO, "tensors": 390, "bytes": path.stat().st_size, "sha256": h256.hexdigest(),
         "entries": {i[0]: {"dtype": i[4], "shape": i[5], "nbytes": i[3]} for i in items}}, indent=1))
    print(f"wrote {path} {path.stat().st_size / 1e9:.3f} GB sha256={h256.hexdigest()[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
