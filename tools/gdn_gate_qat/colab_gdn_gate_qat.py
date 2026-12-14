#!/usr/bin/env python3
"""A100 trainer. Fetches only the pinned BF16 teacher's 60 GDN z/out projections."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from safetensors import safe_open

if __package__:
    from . import CANDIDATES, GDN_LAYERS, PROJECTIONS, TEACHER_REPO, TEACHER_REV, artifact_name, projection_key
    from .quant_gdn_core import atomic_safetensors, export_override, fit_pair, projection_tensors
else:
    from __init__ import CANDIDATES, GDN_LAYERS, PROJECTIONS, TEACHER_REPO, TEACHER_REV, artifact_name, projection_key
    from quant_gdn_core import atomic_safetensors, export_override, fit_pair, projection_tensors

ROWS, TRAIN, STEPS, BATCH, EVAL_EVERY, SEED = 4096, 3072, 150, 512, 25, 4
TEACHER_URL = f"https://huggingface.co/{TEACHER_REPO}/resolve/{TEACHER_REV}"


def require_a100():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required (no CPU/GPU fallback)")
    prop = torch.cuda.get_device_properties(0)
    if (prop.total_memory < 20 * 2**30 or
            not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError(f"need native CUDA BF16 GPU with >=20 GiB physical VRAM, got {prop}")
    return prop.name, prop.total_memory


def log(text):
    print(f"[gdn-qat {time.strftime('%H:%M:%S')}] {text}", flush=True)


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def teacher_key(layer, proj):
    return f"model.language_model.layers.{layer}.linear_attn.{proj}.weight"


class Teacher:
    """Range reader patterned on Swift Delta, never accepts a fallback full shard response."""
    def __init__(self, http):
        self.http = http
        resp = http.get(f"{TEACHER_URL}/model.safetensors.index.json", timeout=(10, 45))
        resp.raise_for_status()
        self.wmap = resp.json()["weight_map"]
        self.allowed = {teacher_key(l, p) for l in GDN_LAYERS for p in PROJECTIONS}
        if not self.allowed <= self.wmap.keys():
            raise ValueError(f"pinned teacher is missing requested weights: {sorted(self.allowed - self.wmap.keys())}")
        self.headers = {}
        self.payload_bytes = 0

    def read_range(self, shard, start, length):
        if not re.fullmatch(r"model-\d+-of-\d+\.safetensors", shard) or start < 0 or length <= 0:
            raise ValueError("invalid teacher range")
        end = start + length - 1
        for retry in range(4):
            try:
                with self.http.get(f"{TEACHER_URL}/{shard}", stream=True, timeout=(10, 40), headers={
                        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}) as r:
                    if r.status_code in (429, 500, 502, 503, 504):
                        r.raise_for_status()
                    cr = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                    if (r.status_code != 206 or not cr or tuple(map(int, cr.groups()[:2])) != (start, end) or
                            int(cr[3]) <= end or r.headers.get("Content-Encoding", "identity").lower() != "identity" or
                            ("Content-Length" in r.headers and int(r.headers["Content-Length"]) != length)):
                        raise ValueError(f"unvalidated HTTP range: {r.status_code} {r.headers.get('Content-Range')} (requested {start}-{end})")
                    data = bytearray()
                    for block in r.iter_content(chunk_size=1 << 20):
                        data.extend(block)
                        if len(data) > length:
                            raise ValueError("HTTP range overrun")
                    if len(data) != length:
                        raise requests.exceptions.ChunkedEncodingError("HTTP range truncated")
                    return data, int(cr[3])
            except requests.RequestException:
                if retry == 3:
                    raise
                time.sleep(2**retry)
        raise AssertionError("unreachable")

    def fetch(self, layer, proj):
        shape = PROJECTIONS[proj]
        key = teacher_key(layer, proj)
        if key not in self.allowed:
            raise ValueError(f"not a GDN teacher projection: {key}")
        shard = self.wmap[key]
        if shard not in self.headers:
            prefix, size = self.read_range(shard, 0, 8)
            n, = struct.unpack("<Q", prefix)
            if not 0 < n <= min(size - 8, 32 << 20):
                raise ValueError(f"invalid safetensors header length for {shard}")
            raw, total = self.read_range(shard, 8, n)
            if size != total:
                raise ValueError(f"inconsistent shard size for {shard}")
            self.headers[shard] = (8 + n, total, json.loads(raw))
        base, size, hdr = self.headers[shard]
        info = hdr[key]
        lo, hi = info["data_offsets"]
        if (info["dtype"] != "BF16" or tuple(info["shape"]) != shape or
                hi - lo != 2 * shape[0] * shape[1] or not 0 <= lo < hi <= size - base):
            raise ValueError(f"invalid teacher tensor: {key}, {info}")
        raw, total = self.read_range(shard, base + lo, hi - lo)
        if size != total:
            raise ValueError(f"inconsistent shard size for {shard}")
        self.payload_bytes += len(raw)
        return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape)

    def pair(self, layer):
        return tuple(self.fetch(layer, proj) for proj in PROJECTIONS)


def check_calib(sf):
    meta = sf.metadata() or {}
    if any(meta.get(k) != v for k, v in {"schema": "gdn_calib_v1", "train_rows": str(TRAIN),
                                         "val_rows": str(ROWS - TRAIN), "samples_per_prompt": "32"}.items()):
        raise ValueError("invalid calibration split or format")
    layout = {"x": ("F16", (ROWS, 2048)), "y": ("F16", (ROWS, 32, 128)), "norm_w": ("BF16", (128,))}
    expected = {f"layers.{layer}.{suffix}": spec for layer in GDN_LAYERS for suffix, spec in layout.items()}
    if set(sf.keys()) != expected.keys():
        raise ValueError("calibration must contain exactly 30 GDN x/y/norm triplets")
    for key, (dtype, shape) in expected.items():
        sl = sf.get_slice(key)
        if sl.get_dtype() != dtype or tuple(sl.get_shape()) != shape:
            raise ValueError(f"calibration shape/dtype mismatch: {key}")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/content/gdn_gate_qat/out"))
    ap.add_argument("--calib-sha256", help="activation SHA-256 verified by the launcher")
    args = ap.parse_args()
    gpu, vram = require_a100()
    log(f"GPU: {gpu} ({vram / 2**30:.1f} GiB) native CUDA BF16; torch={torch.__version__}")
    torch.manual_seed(SEED)
    # FP32 reconstruction/gradients (TF32 GEMM on A100); affine params round to BF16 in fake quantization.
    torch.set_float32_matmul_precision("high")
    digest = args.calib_sha256 or sha256_file(args.calib)
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        ap.error("bad --calib-sha256")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = out / ".checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for candidate in CANDIDATES:
        (checkpoints / candidate).mkdir(exist_ok=True)
    mani = {"teacher_repo": TEACHER_REPO, "teacher_revision": TEACHER_REV, "calib_sha256": digest, "seed": str(SEED)}
    results = {**mani, "seed": SEED, "gpu": gpu, "vram_bytes": vram, "torch_version": str(torch.__version__),
               "settings": {"steps": STEPS, "eval_every": EVAL_EVERY, "batch_size": BATCH, "train_rows": TRAIN,
                            "val_rows": ROWS - TRAIN, "wls_rounds": 5, "weight_lr": 1e-4, "affine_lr": 2.5e-5,
                            "weight_decay": 0, "matmul_precision": "high"},
               "candidates": {c: {"bits": list(b), "layers": {}} for c, b in CANDIDATES.items()}, "complete": False}
    metrics_path = out / "metrics.json"
    tensors = {c: {} for c in CANDIDATES}
    with safe_open(str(args.calib), framework="pt", device="cpu") as sf, requests.Session() as http, ThreadPoolExecutor(1) as pool:
        results["calib_metadata"] = check_calib(sf)
        atomic_json(metrics_path, results)
        teacher = Teacher(http)
        pending = pool.submit(teacher.pair, GDN_LAYERS[0])
        for i, layer in enumerate(GDN_LAYERS):
            z_fp, o_fp = (t.cuda().float() for t in pending.result())
            if i + 1 < len(GDN_LAYERS):
                pending = pool.submit(teacher.pair, GDN_LAYERS[i + 1])
            x, y, norm = (sf.get_tensor(f"layers.{layer}.{p}").cuda() for p in ("x", "y", "norm_w"))
            for candidate, bits in CANDIDATES.items():
                prefix = f"layer {layer:02} {candidate}"
                seed = SEED + layer  # matched minibatches across candidates for each layer
                z, o, rec = fit_pair(x, y, norm, z_fp, o_fp, bits, train_rows=TRAIN, steps=STEPS, batch_size=BATCH,
                                     eval_every=EVAL_EVERY, seed=seed, report=lambda m: log(f"{prefix} val {m}"))
                rec["seed"] = seed
                log(f"{prefix} saturation_teacher_abs_z_gt_5={rec['teacher_saturation_abs_z_gt_5']:.6g} "
                    f"RTN={rec['rtn']} WLS={rec['wls_step0']} best={rec['best']}")
                packed = {**projection_tensors(layer, "in_proj_z", z.export()),
                          **projection_tensors(layer, "out_proj", o.export())}
                atomic_safetensors(checkpoints / candidate / f"layer_{layer:02}.safetensors", packed, metadata={
                    **mani, "candidate": candidate, "layer": str(layer), "best_step": str(rec["best"]["step"])})
                tensors[candidate].update(packed)
                results["candidates"][candidate]["layers"][str(layer)] = rec
                atomic_json(metrics_path, results)
                del z, o
        results["teacher_payload_bytes"] = teacher.payload_bytes
        if teacher.payload_bytes != 2 * len(GDN_LAYERS) * sum(n * k for n, k in PROJECTIONS.values()):
            raise RuntimeError("unexpected teacher payload byte count")
    for candidate, weights in tensors.items():
        path = out / artifact_name(candidate)
        export_override(path, weights, candidate, metadata=mani)
        results["candidates"][candidate].update(file=path.name, bytes=path.stat().st_size, sha256=sha256_file(path))
        log(f"validated {path.name} (180 tensors)")
    results["complete"] = True
    atomic_json(metrics_path, results)
    shutil.rmtree(checkpoints)


if __name__ == "__main__":
    main()
