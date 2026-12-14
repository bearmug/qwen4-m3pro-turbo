#!/usr/bin/env python3
"""Train N1 on CUDA. Use --delta-only for the launcher, or --base-override to merge here."""
from __future__ import annotations

import argparse
import json
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from safetensors import safe_open

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.attn_comp_qat import BASENAMES, DELTA_FILE, default_config
from tools.attn_comp_qat.quant_attn_core import (
    MIB, SPECS, THRESHOLD, candidate_summary, checked_export, export_delta, fit_projection,
    merge_candidates, rank_targets, read_targets, require_n1_inventory,
)
from tools.gdn_gate_qat import TEACHER_REPO, TEACHER_REV
from tools.gdn_gate_qat.colab_gdn_gate_qat import (
    TEACHER_URL, Teacher as RangeReader, atomic_json, require_a100 as require_cuda, sha256_file,
)
from tools.gdn_gate_qat.quant_gdn_core import validate_override as validate_gdn

ROWS, TRAIN, STEPS, BATCH, SEED = 4096, 3072, 150, 512, 4
ATTN_BLOCK = {spec[1]: spec[0] for spec in SPECS.values()}


def log(text):
    print(f"[attn-qat] {text}", flush=True)


def teacher_key(layer, proj):
    return f"model.language_model.layers.{layer}.{ATTN_BLOCK[proj]}.{proj}.weight"


class Teacher(RangeReader):
    """Use the GDN reader's strict 206/range checks, but only allow N1 BF16 payloads."""

    def __init__(self, http, targets):
        self.http = http
        resp = http.get(f"{TEACHER_URL}/model.safetensors.index.json", timeout=(10, 45))
        resp.raise_for_status()
        self.wmap = resp.json()["weight_map"]
        self.allowed = {teacher_key(t.layer, SPECS[t.kind][1]): t.shape for t in targets}
        if missing := self.allowed.keys() - self.wmap.keys():
            raise ValueError(f"pinned teacher is missing weights: {sorted(missing)}")
        self.headers = {}
        self.payload_bytes = 0

    def fetch(self, target):
        key = teacher_key(target.layer, SPECS[target.kind][1])
        if key not in self.allowed or target.shape != self.allowed[key]:
            raise ValueError(f"not an N1 teacher projection: {key}")
        shape = self.allowed[key]
        shard = self.wmap[key]
        if shard not in self.headers:
            prefix, size = self.read_range(shard, 0, 8)
            n, = struct.unpack("<Q", prefix)
            if not 0 < n <= min(size - 8, 32 << 20):
                raise ValueError(f"invalid safetensors header length: {shard}")
            raw, total = self.read_range(shard, 8, n)
            if total != size:
                raise ValueError(f"inconsistent shard size: {shard}")
            self.headers[shard] = (8 + n, size, json.loads(raw))
        base, size, header = self.headers[shard]
        info = header[key]
        lo, hi = info["data_offsets"]
        if (info["dtype"] != "BF16" or tuple(info["shape"]) != shape or
                hi - lo != 2 * shape[0] * shape[1] or not 0 <= lo < hi <= size - base):
            raise ValueError(f"invalid teacher tensor: {key}, {info}")
        raw, total = self.read_range(shard, base + lo, hi - lo)
        if total != size:
            raise ValueError(f"inconsistent shard size: {shard}")
        self.payload_bytes += len(raw)
        return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape)


def check_calib(sf, targets):
    meta = sf.metadata() or {}
    required = {"schema": "attn_calib_v1", "train_rows": str(TRAIN), "val_rows": str(ROWS - TRAIN)}
    if any(meta.get(k) != v for k, v in required.items()):
        raise ValueError(f"calibration must declare {required}")
    layout = {t.activation_key: (ROWS, t.shape[1]) for t in targets}
    if missing := (layout.keys() | {"prompt_ids"}) - set(sf.keys()):
        raise ValueError(f"missing production calibration tensors: {sorted(missing)}")
    for key, shape in layout.items():
        sl = sf.get_slice(key)
        if sl.get_dtype() not in ("F16", "BF16", "F32") or tuple(sl.get_shape()) != shape:
            raise ValueError(f"calibration shape/dtype mismatch: {key}")
    sl = sf.get_slice("prompt_ids")
    if sl.get_dtype() not in ("I32", "I64") or tuple(sl.get_shape()) != (ROWS,):
        raise ValueError("invalid prompt_ids shape/dtype")
    ids = sf.get_tensor("prompt_ids").tolist()
    if min(ids) < 0 or set(ids[:TRAIN]) & set(ids[TRAIN:]):
        raise ValueError("negative prompt IDs or prompt leakage across train/val")
    return meta


def artifact_record(path):
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def record_merged(results, out_dir, base_path, delta_path, targets):
    with safe_open(str(delta_path), framework="pt", device="cpu") as sf:
        meta = sf.metadata() or {}
        for field in ("teacher_repo", "teacher_revision", "calib_sha256", "config_sha256"):
            if meta.get(field) != results[field]:
                raise ValueError(f"delta metadata disagrees with metrics: {field}")
    base_digest = sha256_file(base_path)
    paths = merge_candidates(out_dir, base_path, delta_path, targets, results["projections"],
                             metadata={"base_sha256": base_digest, "delta_sha256": results["delta"]["sha256"]})
    results["base_sha256"] = base_digest
    for candidate, path in paths.items():
        results["candidates"][candidate].update(artifact_record(path))
        log(f"validated {path.name} ({results['candidates'][candidate]['tensor_count']} tensors)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=default_config())
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--calib-sha256", help="expected activation SHA-256 from the launcher")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base-override", type=Path, help="merge the three candidates with this local z5_o5")
    mode.add_argument("--delta-only", action="store_true", help="leave all merging to the launcher")
    args = ap.parse_args()
    inputs = {args.calib.resolve(), args.config.resolve()}
    if args.base_override is not None:
        inputs.add(args.base_override.resolve())
    names = (DELTA_FILE, "metrics.json", *BASENAMES.values())
    if inputs & {(args.out_dir / name).resolve() for name in names}:
        ap.error("an output aliases an input")

    if args.device == "cuda":
        gpu, vram = require_cuda()  # The shared helper accepts any native BF16 CUDA device >=20 GiB.
        device = torch.device("cuda")
        log(f"GPU: {gpu} ({vram / 2**30:.1f} GiB) native CUDA BF16; torch={torch.__version__}")
    elif args.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS device requested but not available")
        gpu, vram = "Apple Silicon MPS", 0
        device = torch.device("mps")
        log(f"Device: {gpu}; torch={torch.__version__}")
    else:
        gpu, vram = "CPU", 0
        device = torch.device("cpu")
        log(f"Device: {gpu}; torch={torch.__version__}")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    targets = read_targets(args.config)
    require_n1_inventory(targets)
    if args.base_override is not None:
        validate_gdn(args.base_override, "z5_o5")
    digest = sha256_file(args.calib)
    if args.calib_sha256 is not None and digest != args.calib_sha256:
        raise ValueError("calibration SHA-256 mismatch")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"teacher_repo": TEACHER_REPO, "teacher_revision": TEACHER_REV, "calib_sha256": digest,
                "config_sha256": sha256_file(args.config)}
    results = {**metadata, "gpu": gpu, "vram_bytes": vram, "torch_version": str(torch.__version__),
               "settings": {"steps": STEPS, "eval_every": 1, "batch_size": BATCH, "seed": SEED,
                            "train_rows": TRAIN, "val_rows": ROWS - TRAIN, "wls_rounds": 5,
                            "weight_lr": 1e-4, "affine_lr": 2.5e-5, "weight_decay": 0,
                            "matmul_precision": "highest", "rcq_threshold": THRESHOLD},
               "projections": {}, "complete": False}
    tensors = {}
    metrics_path = args.out_dir / "metrics.json"
    with safe_open(str(args.calib), framework="pt", device="cpu") as sf, \
            requests.Session() as http, ThreadPoolExecutor(max_workers=1) as pool:
        results["calib_metadata"] = check_calib(sf, targets)
        atomic_json(metrics_path, results)
        teacher = Teacher(http, targets)
        pending = pool.submit(teacher.fetch, targets[0])
        for i, t in enumerate(targets):
            weight = pending.result().to(device)
            if i + 1 < len(targets):
                pending = pool.submit(teacher.fetch, targets[i + 1])
            x = sf.get_tensor(t.activation_key).to(device)
            prefix = f"layer {t.layer:02} {t.kind} Q{t.source_bits}->Q5"
            seed = SEED + t.layer
            model, rec = fit_projection(x, weight, train_rows=TRAIN, steps=STEPS, batch_size=BATCH, seed=seed)
            packed, error = checked_export(model)
            tensors.update({f"{t.prefix}.{field}": value for field, value in packed.items()})
            rec.update(t.record(), seed=seed, teacher_key=teacher_key(t.layer, SPECS[t.kind][1]),
                       exported_vs_fake_max_abs_err=error,
                       delta_err_per_mib=rec["best"]["val_rel_err"] / (t.bytes_saved / MIB))
            log(f"{prefix}: RTN={rec['rtn']} WLS={rec['wls_step0']} best={rec['best']} "
                f"err/MiB={rec['delta_err_per_mib']:.6g} export_max_abs={error}")
            results["projections"][t.prefix] = rec
            atomic_json(metrics_path, results)
            del weight, x, model
        results["teacher_payload_bytes"] = teacher.payload_bytes
        if teacher.payload_bytes != sum(2 * t.shape[0] * t.shape[1] for t in targets):
            raise ValueError("unexpected teacher payload byte count")
    results["rate_control_ranking"] = rank_targets(targets, results["projections"])
    results["candidates"] = candidate_summary(targets, results["projections"])
    delta_path = args.out_dir / DELTA_FILE
    export_delta(delta_path, tensors, targets, metadata=metadata)
    results["delta"] = artifact_record(delta_path)
    del tensors
    if args.base_override is not None:
        record_merged(results, args.out_dir, args.base_override, delta_path, targets)
    results["complete"] = True
    atomic_json(metrics_path, results)
    log(f"validated {delta_path.name} and wrote metrics.json")


if __name__ == "__main__":
    main()
