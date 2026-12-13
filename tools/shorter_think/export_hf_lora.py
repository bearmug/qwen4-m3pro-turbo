#!/usr/bin/env python3
"""Export qwen4-m3pro-turbo's native unmerged FP16 LoRA safetensors to PEFT or mlx-lm format.

Native qwen4-m3pro-turbo layout (`lora_r16.safetensors`):
  - `lora_meta.scale`: F32 [1] scalar (`alpha / rank`, default 1.0)
  - `<prefix>.lora_a`: F16 [r, in_dim]
  - `<prefix>.lora_b`: F16 [out_dim, r]

Export formats:
  - `peft`: writes `adapter_model.safetensors` + `adapter_config.json`. Remaps MLX's
    `language_model.model.layers.*` prefix to Hugging Face Transformers' Qwen4 module path:
      * `--peft-arch conditional` (default, `Qwen4ExpForConditionalGeneration` / VLM):
        `base_model.model.model.language_model.layers.*`
      * `--peft-arch causal` (`Qwen4ExpForCausalLM`):
        `base_model.model.model.layers.*`
  - `mlx`: writes `adapters.safetensors` + `adapter_config.json` (with explicit
    `lora_parameters.keys` for the 6 target projections) with `<prefix>.lora_a` [in_dim, r]
    and `<prefix>.lora_b` [r, out_dim] (transposed for `x @ A @ B`, tested with `oMLX`).

Uses only the Python standard library + NumPy (no torch/peft required).
"""
import argparse
import json
import os
import shutil
import struct
import sys
import tempfile

import numpy as np

BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B"

_NP_TO_ST = {
    np.dtype(np.float16): "F16",
    np.dtype(np.float32): "F32",
}
_ST_TO_NP = {
    "F16": np.float16,
    "F32": np.float32,
}


def load_safetensors(path):
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hdr_len))
        data_start = 8 + hdr_len
        meta = hdr.pop("__metadata__", {}) or {}
        tensors = {}
        for name, info in hdr.items():
            dt = _ST_TO_NP.get(info["dtype"])
            if dt is None:
                raise ValueError(f"unsupported dtype {info['dtype']} for tensor {name}")
            s, e = info["data_offsets"]
            f.seek(data_start + s)
            raw = f.read(e - s)
            tensors[name] = np.frombuffer(raw, dtype=dt).reshape(info["shape"]).copy()
    return tensors, meta


def save_safetensors(path, tensors, metadata=None):
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        st_dtype = _NP_TO_ST.get(arr.dtype)
        if st_dtype is None:
            raise ValueError(f"unsupported dtype {arr.dtype} for tensor {name}")
        raw = arr.tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)


def _remap_peft_prefix(mlx_prefix, peft_arch):
    """Map MLX `language_model.model.layers.<rest>` to HF Transformers Qwen4 module path."""
    needle = "language_model.model.layers."
    if mlx_prefix.startswith(needle):
        rest = mlx_prefix[len(needle):]
        if peft_arch == "conditional":
            return f"base_model.model.model.language_model.layers.{rest}"
        if peft_arch == "causal":
            return f"base_model.model.model.layers.{rest}"
        raise ValueError(f"unknown peft_arch: {peft_arch}")
    return f"base_model.model.{mlx_prefix}"


def export_lora(input_path, out_dir, fmt="peft", scale_override=None, base_model=BASE_MODEL_ID, peft_arch="conditional"):
    tensors, _ = load_safetensors(input_path)
    if "lora_meta.scale" in tensors:
        scale = float(tensors["lora_meta.scale"].reshape(-1)[0])
    else:
        scale = 1.0
    if scale_override is not None:
        scale = float(scale_override)

    os.makedirs(out_dir, exist_ok=True)
    exported = {}
    ranks = set()
    target_modules = set()
    target_keys = set()
    layers = set()

    for name, arr in tensors.items():
        if name == "lora_meta.scale":
            continue
        if name.endswith(".lora_a"):
            prefix = name[:-len(".lora_a")]
            ranks.add(int(arr.shape[0]))
            target_modules.add(prefix.rsplit(".", 1)[-1])
            parts = prefix.split(".")
            if "layers" in parts:
                idx = parts.index("layers")
                if idx + 1 < len(parts) and parts[idx + 1].isdigit():
                    layers.add(int(parts[idx + 1]))
                    if idx + 2 < len(parts):
                        target_keys.add(".".join(parts[idx + 2:]))
            if fmt == "peft":
                exported[f"{_remap_peft_prefix(prefix, peft_arch)}.lora_A.weight"] = np.ascontiguousarray(arr)
            elif fmt == "mlx":
                exported[f"{prefix}.lora_a"] = np.ascontiguousarray(arr.T)
            else:
                raise ValueError(f"unknown format: {fmt}")
        elif name.endswith(".lora_b"):
            prefix = name[:-len(".lora_b")]
            ranks.add(int(arr.shape[1]))
            if fmt == "peft":
                exported[f"{_remap_peft_prefix(prefix, peft_arch)}.lora_B.weight"] = np.ascontiguousarray(arr)
            elif fmt == "mlx":
                exported[f"{prefix}.lora_b"] = np.ascontiguousarray(arr.T)
        else:
            raise ValueError(f"unexpected tensor key: {name}")

    if len(ranks) != 1:
        raise ValueError(f"expected uniform rank, found {sorted(ranks)}")
    rank = next(iter(ranks))
    alpha = round(scale * rank, 6)

    if fmt == "peft":
        weights_file = os.path.join(out_dir, "adapter_model.safetensors")
        save_safetensors(weights_file, exported, metadata={"format": "pt"})
        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": base_model,
            "r": rank,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": sorted(target_modules),
        }
    else:
        weights_file = os.path.join(out_dir, "adapters.safetensors")
        save_safetensors(weights_file, exported, metadata={"format": "mlx"})
        config = {
            "fine_tune_type": "lora",
            "model": base_model,
            "num_layers": len(layers),
            "lora_parameters": {
                "rank": rank,
                "scale": scale,
                "dropout": 0.0,
                "keys": sorted(target_keys),
            },
        }

    cfg_path = os.path.join(out_dir, "adapter_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    return {
        "format": fmt,
        "weights_file": weights_file,
        "config_file": cfg_path,
        "num_tensors": len(exported),
        "rank": rank,
        "scale": scale,
        "lora_alpha": alpha,
        "num_layers": len(layers),
        "target_modules": sorted(target_modules),
    }


def self_test():
    tmp = tempfile.mkdtemp(prefix="export_hf_lora_test_")
    try:
        rng = np.random.default_rng(42)
        a = rng.standard_normal((16, 64)).astype(np.float16)
        b = rng.standard_normal((128, 16)).astype(np.float16)
        x = rng.standard_normal((4, 64)).astype(np.float64)
        scale = 1.5
        src = os.path.join(tmp, "lora_r16.safetensors")
        save_safetensors(src, {
            "lora_meta.scale": np.array([scale], dtype=np.float32),
            "language_model.model.layers.0.linear_attn.in_proj_qkv.lora_a": a,
            "language_model.model.layers.0.linear_attn.in_proj_qkv.lora_b": b,
        })
        ref = scale * ((x @ a.astype(np.float64).T) @ b.astype(np.float64).T)

        peft_dir = os.path.join(tmp, "peft")
        info_p = export_lora(src, peft_dir, fmt="peft", peft_arch="conditional")
        pt_t, _ = load_safetensors(info_p["weights_file"])
        pa = pt_t["base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"]
        pb = pt_t["base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight"]
        assert np.array_equal(pa, a) and np.array_equal(pb, b), "PEFT conditional tensor mismatch"
        out_p = (info_p["lora_alpha"] / info_p["rank"]) * ((x @ pa.astype(np.float64).T) @ pb.astype(np.float64).T)
        assert np.allclose(ref, out_p, atol=1e-11, rtol=1e-11), "PEFT output mismatch"

        peft_c_dir = os.path.join(tmp, "peft_causal")
        info_pc = export_lora(src, peft_c_dir, fmt="peft", peft_arch="causal")
        pt_tc, _ = load_safetensors(info_pc["weights_file"])
        assert "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight" in pt_tc

        mlx_dir = os.path.join(tmp, "mlx")
        info_m = export_lora(src, mlx_dir, fmt="mlx")
        mx_t, _ = load_safetensors(info_m["weights_file"])
        mx_cfg = json.load(open(info_m["config_file"]))
        assert mx_cfg["lora_parameters"]["keys"] == ["linear_attn.in_proj_qkv"], mx_cfg
        ma = mx_t["language_model.model.layers.0.linear_attn.in_proj_qkv.lora_a"]
        mb = mx_t["language_model.model.layers.0.linear_attn.in_proj_qkv.lora_b"]
        assert np.array_equal(ma, a.T) and np.array_equal(mb, b.T), "MLX tensor mismatch"
        out_m = info_m["scale"] * ((x @ ma.astype(np.float64)) @ mb.astype(np.float64))
        assert np.allclose(ref, out_m, atol=1e-11, rtol=1e-11), "MLX output mismatch"

        print("SELF-TEST PASSED")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", help="Path to native lora_r16.safetensors")
    ap.add_argument("--out-dir", help="Output directory for exported adapter")
    ap.add_argument("--format", choices=("peft", "mlx"), default="peft")
    ap.add_argument("--peft-arch", choices=("conditional", "causal"), default="conditional",
                    help="Transformers Qwen4 class path for PEFT export (default: conditional / VLM)")
    ap.add_argument("--scale", type=float, default=None, help="Override lora_meta.scale (e.g. 2.0)")
    ap.add_argument("--base-model", default=BASE_MODEL_ID)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.input or not args.out_dir:
        ap.error("--input and --out-dir are required unless --self-test")
    info = export_lora(args.input, args.out_dir, fmt=args.format, scale_override=args.scale,
                       base_model=args.base_model, peft_arch=args.peft_arch)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
