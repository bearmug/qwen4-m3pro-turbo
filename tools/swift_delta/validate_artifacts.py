#!/usr/bin/env python3
"""CPU-only validation of the staged artifacts against the engine's loader contracts."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2] / "artifacts"
KN = {"self_attn.q_proj": (2048, 8192), "self_attn.k_proj": (2048, 512), "self_attn.v_proj": (2048, 512),
      "self_attn.o_proj": (4096, 2048), "linear_attn.in_proj_qkv": (2048, 8192), "linear_attn.in_proj_z": (2048, 4096),
      "linear_attn.out_proj": (4096, 2048)}
fails = 0


def check(cond, msg):
    global fails
    if not cond:
        fails += 1
        print("FAIL", msg)


def validate_lora(path: Path) -> None:
    with safe_open(str(path), framework="np") as f:
        names = set(f.keys())
        scale = f.get_tensor("lora_meta.scale")
        check(scale.dtype == np.float32 and scale.shape == (1,) and np.isfinite(scale).all(), "lora_meta.scale F32[1]")
        mods = {n.rsplit(".", 1)[0] for n in names if n != "lora_meta.scale"}
        for m in sorted(mods):
            check(m + ".lora_a" in names and m + ".lora_b" in names, f"{m} a/b pair")
            proj = m.split(".layers.")[1].split(".", 1)[1]
            K, N = KN[proj]
            a, b = f.get_tensor(m + ".lora_a"), f.get_tensor(m + ".lora_b")
            r = a.shape[0]
            check(a.dtype == np.float16 and b.dtype == np.float16, f"{m} F16")
            check(1 <= r <= 64 and a.shape == (r, K) and b.shape == (N, r), f"{m} shapes a{a.shape} b{b.shape}")
            check(np.isfinite(a).all() and np.isfinite(b).all(), f"{m} finite")
        print(f"{path.name}: {len(mods)} modules, scale={float(scale[0])}")


def validate_attn(path: Path) -> None:
    n_proj = 0
    gs_count = {}
    bits_count = {}
    with safe_open(str(path), framework="np") as f:
        names = set(f.keys())
        check(len(names) == 390, f"390 tensors expected, got {len(names)}")
        for l in range(40):
            projs = (["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
                     if (l + 1) % 4 == 0 else ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"])
            for p in projs:
                pre = f"language_model.model.layers.{l}.{p}"
                K, N = KN[p]
                for suf in (".weight", ".scales", ".biases"):
                    check(pre + suf in names, f"missing {pre + suf}")
                sl = f.get_slice(pre + ".weight")
                ss, sb = f.get_slice(pre + ".scales"), f.get_slice(pre + ".biases")
                w_shape, s_shape = sl.get_shape(), ss.get_shape()
                check(sl.get_dtype() == "U32" and ss.get_dtype() == "BF16" and sb.get_dtype() == "BF16", f"{pre} dtypes")
                check(s_shape == sb.get_shape() and s_shape[0] == N and w_shape[0] == N, f"{pre} shapes")
                gs = K // s_shape[1]
                bits = w_shape[1] * 32 // K
                check(gs * s_shape[1] == K and gs in (32, 64, 128), f"{pre} gs={gs}")
                check(w_shape[1] * 32 == K * bits and bits in (3, 4, 5, 6, 8), f"{pre} bits={bits}")
                for suf in (".scales", ".biases"):
                    raw = np.frombuffer(f.get_tensor(pre + suf).tobytes() if False else b"", dtype=np.uint8)
                n_proj += 1
                gs_count[gs] = gs_count.get(gs, 0) + 1
                bits_count[bits] = bits_count.get(bits, 0) + 1
    check(n_proj == 130, f"130 projections expected, got {n_proj}")
    # finite check on raw BF16 words (exponent != all ones)
    data = path.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    hdr = json.loads(data[8:8 + n])
    base = 8 + n
    for k, t in hdr.items():
        if k == "__metadata__" or not k.endswith((".scales", ".biases")):
            continue
        s, e = t["data_offsets"]
        u16 = np.frombuffer(data[base + s:base + e], dtype=np.uint16)
        check(bool(((u16 & 0x7F80) != 0x7F80).all()), f"{k} has non-finite BF16")
    print(f"{path.name}: {n_proj} projections, group sizes {gs_count}, bits {bits_count}")


def main() -> int:
    validate_lora(ROOT / "atomicchat_pi_lora" / "lora_r8.safetensors")
    validate_attn(ROOT / "swift_delta" / (sys.argv[1] if len(sys.argv) > 1 else "swift_attn_q8_g64_override.safetensors"))
    print("VALIDATION", "FAILED" if fails else "PASSED", f"({fails} failures)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
