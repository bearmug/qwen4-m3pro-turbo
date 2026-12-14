"""Config-driven N1 inventory, projection reconstruction and g64 override export."""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import linear

from tools.gdn_gate_qat.quant_gdn_core import (
    GROUP, QuantProjection, atomic_safetensors, dequant_exported, fake_quant,
    override_layout, relative_error, rtn_init, validate_override as validate_gdn, wls_init,
)

from . import BASENAMES

MIB = 2**20
BITS = 5
THRESHOLD = 0.0020
BASE_SAVED_BYTES = 180 * MIB
# kind: (block, projection, shape of BF16 weight, production input)
SPECS = {
    "qsa_q": ("self_attn", "q_proj", (8192, 2048), "mixed"),
    "qsa_o": ("self_attn", "o_proj", (2048, 4096), "qgated"),
    "gdn_qkv": ("linear_attn", "in_proj_qkv", (8192, 2048), "mixed"),
}


@dataclass(frozen=True)
class Target:
    layer: int
    kind: str
    source_bits: int

    @property
    def prefix(self):
        block, proj, _, _ = SPECS[self.kind]
        return f"language_model.model.layers.{self.layer}.{block}.{proj}"

    @property
    def shape(self):
        return SPECS[self.kind][2]

    @property
    def activation_key(self):
        return f"layers.{self.layer}.{SPECS[self.kind][3]}"

    def payload_bytes(self, bits):
        n, k = self.shape
        return n * (k * bits // 8 + (k // GROUP) * 4)  # packed codes + 2 BF16 affine fields

    @property
    def bytes_saved(self):
        return self.payload_bytes(self.source_bits) - self.payload_bytes(BITS)

    def record(self):
        return {"layer": self.layer, "kind": self.kind, "projection": SPECS[self.kind][1],
                "source_bits": self.source_bits, "shape": list(self.shape), "group_size": GROUP,
                "bytes_saved": self.bytes_saved, "mib_saved": self.bytes_saved / MIB}


def read_targets(config_path):
    """Use each on-disk MLX quantization override (or its global default)."""
    cfg = json.loads(Path(config_path).read_bytes())
    quant = cfg.get("quantization", cfg.get("quantization_config"))
    if not isinstance(quant, dict):
        raise ValueError("missing MLX quantization config")
    text = cfg.get("text_config", cfg)
    layer_types = text["layer_types"]
    if len(layer_types) != text["num_hidden_layers"]:
        raise ValueError("inconsistent layer inventory")
    targets = []
    for layer, layer_type in enumerate(layer_types):
        if layer_type not in ("full_attention", "linear_attention"):
            raise ValueError(f"unsupported layer type: {layer_type}")
        kinds = ("qsa_q", "qsa_o") if layer_type == "full_attention" else ("gdn_qkv",)
        for kind in kinds:
            prefix = Target(layer, kind, BITS).prefix
            spec = quant.get(prefix, {})
            if spec is False:  # an explicitly unquantized projection is not a >5-bit quantized target
                continue
            if not isinstance(spec, dict):
                raise ValueError(f"invalid quantization entry: {prefix}")
            bits = spec.get("bits", quant.get("bits"))
            if type(bits) is not int or bits < 1:
                raise ValueError(f"invalid source bits: {prefix}")
            if bits <= BITS:
                continue
            group = spec.get("group_size", quant.get("group_size"))
            mode = spec.get("mode", quant.get("mode", "affine"))
            if bits not in (6, 8) or group != GROUP or mode != "affine":
                raise ValueError(f"expected affine Q6/Q8 g64: {prefix}")
            targets.append(Target(layer, kind, bits))
    return targets


def require_n1_inventory(targets):
    """Fail before fetch/allocation if this is not the expected deployed model."""
    expected = {("qsa_q", 6): 2, ("qsa_q", 8): 3, ("qsa_o", 6): 5,
                ("gdn_qkv", 6): 10, ("gdn_qkv", 8): 7}
    if (Counter((t.kind, t.source_bits) for t in targets) != expected or
            sum(t.bytes_saved for t in targets) != 89 * MIB):
        raise ValueError("config does not match the N1 inventory (27 projections, 89 MiB)")


def fit_projection(x, teacher, *, train_rows=3072, steps=150, batch_size=512,
                   eval_every=1, seed=4, report=None):
    """Fit against the BF16 teacher's values with FP32 shadow weights/reconstruction."""
    if not (x.ndim == teacher.ndim == 2 and x.shape[1] == teacher.shape[1] > 0 and
            x.shape[1] % GROUP == 0 and teacher.shape[0] and x.device == teacher.device and
            0 < train_rows < len(x) and steps >= 0 and batch_size > 0 and eval_every > 0):
        raise ValueError("invalid projection, train/val split or optimizer settings")
    x, teacher = x.detach().float(), teacher.detach().float()
    xt, xv = x[:train_rows], x[train_rows:]
    with torch.no_grad():
        if not (x.isfinite().all() and teacher.isfinite().all()):
            raise ValueError("nonfinite calibration inputs or teacher weights")
        yt, yv = linear(xt, teacher), linear(xv, teacher)
        val_energy = yv.square().sum() + 1e-12

    @torch.no_grad()
    def evaluate(weight):
        err = ((linear(xv, weight) - yv).square().sum() / val_energy).item()
        if not math.isfinite(err):
            raise FloatingPointError("nonfinite projection validation error")
        return err

    with torch.no_grad():
        rtn = evaluate(fake_quant(teacher, *rtn_init(teacher, BITS), BITS))
        affine = wls_init(teacher, xt.square().mean(0), BITS)
    model = QuantProjection(teacher, affine, BITS)
    params = list(model.parameters())
    opt = torch.optim.AdamW([{"params": [model.weight], "lr": 1e-4},
                             {"params": [model.scale, model.bias], "lr": 2.5e-5}],
                            weight_decay=0, fused=x.is_cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    rng = torch.Generator(device=x.device).manual_seed(seed)
    history, best, best_params = [], None, None

    @torch.no_grad()
    def checkpoint(step):
        nonlocal best, best_params
        rec = {"step": step, "val_rel_err": evaluate(model())}
        history.append(rec)
        if best is None or rec["val_rel_err"] < best["val_rel_err"]:
            best = rec
            best_params = [p.detach().clone() for p in params]
        if report:
            report(rec)

    checkpoint(0)
    batch = min(batch_size, train_rows)
    order = torch.randperm(train_rows, generator=rng, device=x.device)
    for step in range(1, steps + 1):
        offset = ((step - 1) % (train_rows // batch)) * batch
        if offset == 0 and step > 1:
            order = torch.randperm(train_rows, generator=rng, device=x.device)
        idx = order[offset:offset + batch]
        opt.zero_grad(set_to_none=True)
        relative_error(linear(xt[idx], model()), yt[idx]).backward()
        opt.step()
        schedule.step()
        if step % eval_every == 0 or step == steps:
            checkpoint(step)

    with torch.no_grad():
        for p, winner in zip(params, best_params):
            p.copy_(winner)
    return model, {"rtn": {"val_rel_err": rtn}, "wls_step0": history[0],
                   "best": best, "history": history}


@torch.no_grad()
def checked_export(model):
    """Compare dequantized exported weights exactly, before any GEMM rounding."""
    packed = model.export()
    error = (dequant_exported(packed, BITS) - model().cpu()).abs().max().item()
    if error != 0.0:
        raise ValueError(f"exported-vs-fake max absolute error = {error}, expected 0.0")
    return packed, error


def rank_targets(targets, records):
    """Rank on best held-out Q5 error per MiB, with deterministic tie breaking."""
    if set(records) != {t.prefix for t in targets}:
        raise ValueError("metrics do not cover the exact target inventory")
    ranked = []
    for t in targets:
        err = records[t.prefix]["best"]["val_rel_err"]
        if isinstance(err, bool) or not math.isfinite(err) or err < 0:
            raise ValueError(f"invalid validation error for {t.prefix}")
        ranked.append({"key": t.prefix, **t.record(), "val_rel_err": err,
                       "delta_err_per_mib": err / (t.bytes_saved / MIB), "selected": err <= THRESHOLD})
    return sorted(ranked, key=lambda row: (row["delta_err_per_mib"], row["key"]))


def candidate_targets(targets, records):
    keep = {r["key"] for r in rank_targets(targets, records) if r["selected"]}
    return {"qsa": [t for t in targets if t.kind.startswith("qsa_")],
            "rcq": [t for t in targets if t.prefix in keep], "all": list(targets)}


def candidate_summary(targets, records):
    return {c: {"file": BASENAMES[c], "target_keys": [t.prefix for t in selected],
                "tensor_count": len(override_layout("z5_o5")) + 3 * len(selected),
                "added_bytes_saved": sum(t.bytes_saved for t in selected),
                "total_mib_saved": (BASE_SAVED_BYTES + sum(t.bytes_saved for t in selected)) / MIB}
            for c, selected in candidate_targets(targets, records).items()}


def delta_layout(targets):
    expected = {}
    for t in targets:
        n, k = t.shape
        expected[t.prefix + ".weight"] = ("U32", (n, k * BITS // 32))
        for field in ("scales", "biases"):
            expected[t.prefix + "." + field] = ("BF16", (n, k // GROUP))
    return expected


def validate_override(path, targets, *, merged=True):
    expected = delta_layout(targets)
    if merged:
        base = override_layout("z5_o5")
        if base.keys() & expected.keys():
            raise ValueError("attention target overlaps the base override")
        expected.update(base)
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        if (sf.metadata() or {}).get("group_size") != str(GROUP):
            raise ValueError("expected group_size=64 override metadata")
        keys = set(sf.keys())
        if keys != expected.keys():
            raise ValueError(f"override key mismatch: missing={sorted(expected.keys() - keys)}, "
                             f"extra={sorted(keys - expected.keys())}")
        for key, (dtype, shape) in expected.items():
            sl = sf.get_slice(key)
            if sl.get_dtype() != dtype or tuple(sl.get_shape()) != shape:
                raise ValueError(f"invalid override layout for {key}")
            if dtype == "BF16":
                value = sf.get_tensor(key).float()
                if not value.isfinite().all() or (key.endswith(".scales") and value.eq(0).any()):
                    raise ValueError(f"invalid affine metadata for {key}")
    return len(expected)


def export_delta(path, tensors, targets, *, metadata):
    atomic_safetensors(path, tensors, metadata={**metadata, "group_size": str(GROUP)},
                       validate=lambda p: validate_override(p, targets, merged=False))


def merge_candidates(out_dir, base_path, delta_path, targets, records, *, metadata=None):
    """Merge the same trained delta with the proven z5_o5; never rewrite either input."""
    out_dir = Path(out_dir)
    if {Path(p).resolve() for p in (base_path, delta_path)} & {
            (out_dir / name).resolve() for name in BASENAMES.values()}:
        raise ValueError("merged output aliases an input")
    selections = candidate_targets(targets, records)
    validate_gdn(base_path, "z5_o5")
    validate_override(delta_path, targets, merged=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    with safe_open(str(base_path), framework="pt", device="cpu") as base, \
            safe_open(str(delta_path), framework="pt", device="cpu") as delta:
        manifest = {**(delta.metadata() or {}), **(metadata or {}), "group_size": str(GROUP), "base": "z5_o5"}
        base_tensors = {key: base.get_tensor(key) for key in base.keys()}
        delta_tensors = {key: delta.get_tensor(key) for key in delta.keys()}
        for candidate, selected in selections.items():
            path = out_dir / BASENAMES[candidate]
            tensors = {**base_tensors, **{key: delta_tensors[key] for key in delta_layout(selected)}}
            atomic_safetensors(path, tensors, metadata={**manifest, "candidate": candidate},
                               validate=lambda p: validate_override(p, selected))
            paths[candidate] = path
    return paths
