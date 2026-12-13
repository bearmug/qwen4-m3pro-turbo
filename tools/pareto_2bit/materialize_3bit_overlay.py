#!/usr/bin/env python3
"""Materialize a 2-bit expert set as a 3-bit g=64 overlay model dir (zero engine changes, zero-error dequant).

Layout of --out-dir: symlinks to every untouched file/shard of --base-model (strictly read-only), real rewritten shards
for shards that contain switch_mlp expert tensors, and a fresh model.safetensors.index.json. The 2-bit codes {0..3}
(g=64 or g=128) are embedded in the 3-bit g=64 container with identical bf16 scales/biases (g=128 pairs duplicated),
so qwen4_engine's existing 3b/g64 kernels reproduce the 2-bit dequantization bit-exactly.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quant_2bit_core as qc  # noqa: E402

DEFAULT_BASE = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))
TARGET_RX = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.switch_mlp\.(gate|up|down)_proj\.(weight|scales|biases)$")


def target_of(name: str):
    if "mtp" in name.split("."):
        return None
    m = TARGET_RX.search(name)
    return (int(m.group(1)), m.group(2), m.group(3)) if m else None


def repack_tensor_set(w2, s, b, gs: int, chunk: int = 16):
    """2-bit words [E,O,K/16] + scales/biases [E,O,K/gs] -> (w3 [E,O,3K/32] u32, s3, b3 [E,O,K/64]), expert-chunked."""
    K = s.shape[-1] * gs
    ws, ss, bs = [], [], []
    for e0 in range(0, w2.shape[0], chunk):
        q = qc.unpack_mlx_u32(w2[e0:e0 + chunk], K, 2)
        w3, s3, b3 = qc.repack_2bit_to_3bit_g64(q, s[e0:e0 + chunk], b[e0:e0 + chunk], gs)
        ws.append(w3), ss.append(s3), bs.append(b3)
    return np.concatenate(ws), torch_cat(ss), torch_cat(bs), K


def torch_cat(ts):
    import torch
    return torch.cat(ts)


def materialize(base: Path, q2_dir: Path, gs: int, out_dir: Path, seed: int = 0) -> dict:
    base, q2_dir, out_dir = Path(base), Path(q2_dir), Path(out_dir)
    if gs not in (64, 128):
        raise ValueError("group size must be 64 or 128")
    idx = json.loads((base / "model.safetensors.index.json").read_text())
    wmap: Dict[str, str] = idx["weight_map"]
    targets: Dict[str, Tuple[int, str, str]] = {n: t for n in wmap if (t := target_of(n))}
    layers = sorted({t[0] for t in targets.values()})
    if not targets:
        raise RuntimeError("no switch_mlp tensors found in base index")
    if len(targets) != len(layers) * 9:
        raise RuntimeError(f"expected 9 tensors per layer, found {len(targets)} for {len(layers)} layers")
    q2_files = {}
    for l in layers:
        p = q2_dir / f"layer_{l:02d}.safetensors"
        if not p.is_file():
            raise FileNotFoundError(f"missing 2-bit layer file {p}")
        f = qc.StFile(p)
        meta_gs = f.metadata.get("group_size")
        if meta_gs is not None and int(meta_gs) != gs:
            raise ValueError(f"{p} group_size metadata {meta_gs} != --group-size {gs}")
        q2_files[l] = f

    out_dir.mkdir(parents=True, exist_ok=True)
    mod_shards = sorted({wmap[n] for n in targets})
    for entry in sorted(base.iterdir()):
        if entry.name.startswith(".") or entry.name in mod_shards or entry.name == "model.safetensors.index.json":
            continue
        dst = out_dir / entry.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(entry.resolve(), dst)

    replaced: Dict[str, Tuple[str, Tuple[int, ...], np.ndarray]] = {}
    for shard in mod_shards:
        src = qc.StFile(base / shard)
        tensors = {}
        for name in src.names():
            dt, shape, arr = src.get(name)
            t = target_of(name) if wmap.get(name) == shard else None
            if t is None:
                tensors[name] = (dt, shape, arr)
                continue
        # second pass handles targets grouped per (layer, proj) so repack happens once for the weight/scales/biases triple
        done = set()
        for name in src.names():
            t = target_of(name) if wmap.get(name) == shard else None
            if t is None or (t[0], t[1]) in done:
                continue
            l, p, _ = t
            done.add((l, p))
            qf = q2_files[l]
            _, _, w2 = qf.get(f"{p}_proj.weight")
            _, _, s_u16 = qf.get(f"{p}_proj.scales")
            _, _, b_u16 = qf.get(f"{p}_proj.biases")
            w3, s3, b3, K = repack_tensor_set(w2, qc.u16_to_bf16_t(s_u16), qc.u16_to_bf16_t(b_u16), gs)
            new = {
                "weight": ("U32", tuple(w3.shape), w3),
                "scales": ("BF16", tuple(s3.shape), qc.bf16_t_to_u16(s3)),
                "biases": ("BF16", tuple(b3.shape), qc.bf16_t_to_u16(b3)),
            }
            for kind, tup in new.items():
                full = next(n for n, tt in targets.items() if tt == (l, p, kind))
                if wmap[full] != shard:
                    raise RuntimeError(f"{full} not in expected shard {shard}")
                base_dt, base_shape, _ = src.get(full)
                if tuple(base_shape) != tuple(tup[1]) or base_dt != tup[0]:
                    raise RuntimeError(f"{full}: base {base_dt}{base_shape} vs new {tup[0]}{tup[1]}")
                tensors[full] = tup
                replaced[full] = tup
        qc.st_write(out_dir / shard, tensors, metadata=src.metadata or None)

    # new index (same names/shards; total_size refreshed)
    total = 0
    for shard in sorted(set(wmap.values())):
        h = qc.StFile(out_dir / shard).header
        total += sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in h.items() if k != "__metadata__")
    new_idx = dict(idx)
    new_idx["metadata"] = {**idx.get("metadata", {}), "total_size": total}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2))

    # verification on a random check tensor: dequant(2-bit source) vs dequant(3-bit g64 written overlay) must be identical
    rng = random.Random(seed)
    l = rng.choice(layers)
    p = rng.choice(["gate", "up", "down"])
    qf = q2_files[l]
    _, _, w2 = qf.get(f"{p}_proj.weight")
    _, _, s2 = qf.get(f"{p}_proj.scales")
    _, _, b2 = qf.get(f"{p}_proj.biases")
    K = s2.shape[-1] * gs
    ref = qc.dequantize_mlx_affine_t(w2, qc.u16_to_bf16_t(s2), qc.u16_to_bf16_t(b2), K, 2, gs)
    names = {k: next(n for n, tt in targets.items() if tt == (l, p, k)) for k in ("weight", "scales", "biases")}
    got_f = {k: qc.StFile(out_dir / wmap[n]).get(n)[2] for k, n in names.items()}
    got = qc.dequantize_mlx_affine_t(got_f["weight"], qc.u16_to_bf16_t(got_f["scales"]), qc.u16_to_bf16_t(got_f["biases"]), K, 3, 64)
    diff = float((ref - got).abs().max())
    if diff != 0.0:
        raise RuntimeError(f"verification failed: layer {l} {p} max_abs_diff={diff}")
    return {"layers": layers, "n_replaced": len(replaced), "modified_shards": mod_shards,
            "check": {"layer": l, "proj": p, "max_abs_diff": diff}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--group-size", type=int, choices=(64, 128), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.out_dir.resolve() == args.base_model.resolve():
        raise SystemExit("refusing to write into the base model dir")
    rep = materialize(args.base_model, args.q2_dir, args.group_size, args.out_dir, args.seed)
    print(json.dumps(rep, indent=1))
    print(f"[overlay] OK: {rep['n_replaced']} tensors repacked 2b/g{args.group_size} -> 3b/g64; "
          f"check max_abs_diff={rep['check']['max_abs_diff']}")
    print(f"[overlay] run: qwen4_engine --model {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
