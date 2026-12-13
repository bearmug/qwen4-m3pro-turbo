#!/usr/bin/env python3
"""Convert a PEFT LoRA (AtomicChat/Qwen4-35B-A3B-Pi-LoRA) into the qwen4-m3pro-turbo --lora contract.

Engine contract (src/engine.mm load_lora): per module prefix
  language_model.model.layers.<l>.self_attn.<proj>.lora_a  F16 [r, K]
  language_model.model.layers.<l>.self_attn.<proj>.lora_b  F16 [N, r]
  lora_meta.scale                                           F32 [1]   (alpha / r)
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

REPO = "AtomicChat/Qwen4-35B-A3B-Pi-LoRA"
HERE = Path(__file__).resolve().parents[2]
OUT_DIR = HERE / "artifacts" / "atomicchat_pi_lora"
KEY_RE = re.compile(r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.lora_([AB])(?:\.default)?\.weight$")
EXPECT = {"q_proj": (2048, 8192), "k_proj": (2048, 512), "v_proj": (2048, 512), "o_proj": (4096, 2048)}  # (K, N)


def fetch(name: str) -> Path:
    dst = OUT_DIR / name
    if not dst.exists():
        url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            dst.write_bytes(r.read())
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR / "lora_r8.safetensors"))
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(fetch("adapter_config.json").read_text())
    r_cfg, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    st = fetch("adapter_model.safetensors")
    out: dict[str, np.ndarray] = {}
    with safe_open(str(st), framework="np") as f:
        for k in sorted(f.keys()):
            print(f"  peft {k} {f.get_slice(k).get_shape()} {f.get_slice(k).get_dtype()}")
            m = KEY_RE.search(k)
            if not m:
                raise SystemExit(f"unrecognised PEFT key: {k}")
            layer, proj, ab = int(m.group(1)), m.group(2), m.group(3)
            t = f.get_tensor(k).astype(np.float32)
            if not np.isfinite(t).all():
                raise SystemExit(f"non-finite values in {k}")
            K, N = EXPECT[proj]
            prefix = f"language_model.model.layers.{layer}.self_attn.{proj}"
            if ab == "A":
                assert t.shape == (r_cfg, K), (k, t.shape)
                out[prefix + ".lora_a"] = np.ascontiguousarray(t.astype(np.float16))
            else:
                assert t.shape == (N, r_cfg), (k, t.shape)
                out[prefix + ".lora_b"] = np.ascontiguousarray(t.astype(np.float16))
    scale = alpha / r_cfg
    out["lora_meta.scale"] = np.array([scale], dtype=np.float32)
    save_file(out, args.out)
    print(f"wrote {args.out}: {len(out) - 1} tensors, r={r_cfg}, alpha={alpha}, scale={scale}")


if __name__ == "__main__":
    main()
