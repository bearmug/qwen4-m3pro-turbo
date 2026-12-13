"""Q4/Q5 g64 affine quantization and paired GDN gate/output reconstruction."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn.functional import linear

if __package__:
    from . import CANDIDATES, GDN_LAYERS, PROJECTIONS, projection_key
else:
    from __init__ import CANDIDATES, GDN_LAYERS, PROJECTIONS, projection_key

GROUP = 64
SCALE_FLOOR = 1.0011717677116394e-7  # float32(bfloat16(1e-7))


def levels(bits):
    if bits not in (4, 5):
        raise ValueError(f"expected Q4 or Q5, got {bits}")
    return (1 << bits) - 1


def pack_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Row-major little-endian uint32 stream; 64 codes occupy 2*bits words."""
    limit = levels(bits)
    if (codes.ndim != 2 or not codes.size or codes.shape[1] % GROUP or
            codes.dtype.kind not in "ui" or codes.min() < 0 or codes.max() > limit):
        raise ValueError("invalid g64 code matrix")
    n, k = codes.shape
    q = codes.astype(np.uint32, copy=False).reshape(n, k // GROUP, GROUP)
    words = np.zeros((n, k // GROUP, 2 * bits), dtype="<u4")
    for j in range(GROUP):
        i, shift = divmod(j * bits, 32)
        words[..., i] |= q[..., j] << shift
        if shift + bits > 32:
            words[..., i + 1] |= q[..., j] >> (32 - shift)
    return words.reshape(n, -1)


def unpack_codes(words: np.ndarray, bits: int) -> np.ndarray:
    limit = levels(bits)
    if words.ndim != 2 or not words.size or words.shape[1] % (2 * bits) or words.dtype != np.dtype("<u4"):
        raise ValueError("invalid g64 packed matrix")
    n = words.shape[0]
    w = words.reshape(n, -1, 2 * bits)
    q = np.empty((*w.shape[:2], GROUP), dtype=np.uint8)
    for j in range(GROUP):
        i, shift = divmod(j * bits, 32)
        value = w[..., i] >> shift
        if shift + bits > 32:
            value |= w[..., i + 1] << (32 - shift)
        q[..., j] = value & limit
    return q.reshape(n, -1)


def _groups(weight):
    return weight.reshape(weight.shape[0], -1, GROUP)


def bf16_affine(scale, bias):
    s = scale.to(torch.bfloat16).float().abs().clamp_min(SCALE_FLOOR).copysign(scale)
    return s, bias.to(torch.bfloat16).float()


def _codes(w, s, b, limit):
    return ((w - b[..., None]) / s[..., None]).round().clamp_(0, limit)


def _dequant(q, s, b):
    return q * s[..., None] + b[..., None]


def rtn_init(weight, bits):
    g = _groups(weight.float())
    lo, hi = g.amin(-1), g.amax(-1)
    return ((hi - lo) / levels(bits)).clamp_min(SCALE_FLOOR), lo


@torch.no_grad()
def wls_init(weight, second_moment, bits):
    """Five alternating weighted least-squares rounds with a diagonal activation proxy."""
    w = _groups(weight.float())
    d = second_moment.float().reshape(1, -1, GROUP).clamp_min(0)
    d = d + 1e-6 * d.mean().clamp_min(1e-12)
    d = d / d.sum(-1, keepdim=True)
    wm = (w * d).sum(-1)
    sw = w - wm[..., None]
    s, b = rtn_init(weight, bits)
    limit = levels(bits)
    for _ in range(5):
        q = _codes(w, s, b, limit)
        qm = (q * d).sum(-1)
        sq = q - qm[..., None]
        var = (d * sq.square()).sum(-1)
        ns = (d * sq * sw).sum(-1) / var.clamp_min(1e-12)
        use = (var > 1e-8) & (ns.abs() >= SCALE_FLOOR)
        s, b = torch.where(use, ns, s), torch.where(use, wm - ns * qm, b)
    return bf16_affine(s, b)


class _AffineSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, scale, bias, limit):
        s, b = bf16_affine(scale, bias)
        q = _codes(_groups(weight), s, b, limit)
        ctx.save_for_backward(q)
        return _dequant(q, s, b).reshape_as(weight)

    @staticmethod
    def backward(ctx, grad):
        (q,) = ctx.saved_tensors
        g = _groups(grad)
        # STE for the shadow weights and BF16 casts; hold integer assignments fixed for the affine gradient.
        return grad, (g * q).sum(-1), g.sum(-1), None


def fake_quant(weight, scale, bias, bits):
    return _AffineSTE.apply(weight, scale, bias, levels(bits))


@torch.no_grad()
def export_projection(weight, scale, bias, bits):
    s, b = bf16_affine(scale, bias)
    q = _codes(_groups(weight), s, b, levels(bits)).reshape_as(weight).to(torch.uint8).cpu().numpy()
    return {"weight": torch.from_numpy(pack_codes(q, bits)),
            "scales": s.to(device="cpu", dtype=torch.bfloat16),
            "biases": b.to(device="cpu", dtype=torch.bfloat16)}


def dequant_exported(tensors, bits):
    q = torch.from_numpy(unpack_codes(tensors["weight"].numpy(), bits)).float()
    return _dequant(_groups(q), tensors["scales"].float(), tensors["biases"].float()).reshape_as(q)


def rmsnorm_bare(y, norm_w):
    y = y.float()
    return (y * (y.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt() * norm_w.float()).flatten(1)


def paired_forward(x, normalized_y, z, out):
    return linear(normalized_y * linear(x, z).sigmoid(), out)


def relative_error(y, reference):
    return (y - reference).square().sum() / (reference.square().sum() + 1e-12)


class QuantProjection(nn.Module):
    def __init__(self, weight, affine, bits):
        super().__init__()
        self.bits = bits
        self.weight = nn.Parameter(weight.detach().float().clone())
        self.scale, self.bias = (nn.Parameter(a.detach().clone()) for a in affine)

    def forward(self):
        return fake_quant(self.weight, self.scale, self.bias, self.bits)

    def export(self):
        return export_projection(self.weight, self.scale, self.bias, self.bits)


def fit_pair(x, y, norm_w, z_teacher, out_teacher, bits, *, train_rows=3072,
             steps=150, batch_size=512, eval_every=25, seed=4, report=None):
    """Joint FP32-shadow AdamW; baseline/selection metrics use held-out prompts only."""
    if not (0 < train_rows < len(x) == len(y) and steps >= 0 and batch_size > 0 and eval_every > 0):
        raise ValueError("invalid train/val split or optimizer settings")
    x, normalized_y = x.float(), rmsnorm_bare(y, norm_w)
    z_teacher, out_teacher = z_teacher.detach().float(), out_teacher.detach().float()
    with torch.no_grad():
        z_fp = linear(x, z_teacher)
        g_fp = normalized_y * z_fp.sigmoid()
        target = linear(g_fp, out_teacher)
        teacher_sat = (z_fp.abs() > 5).float().mean().item()
        teacher_val_sat = (z_fp[train_rows:].abs() > 5).float().mean().item()
        dx, dg = (a[:train_rows].square().mean(0) for a in (x, g_fp))
    xv, rv, gv, tv = (t[train_rows:] for t in (x, normalized_y, g_fp, target))

    @torch.no_grad()
    def metrics(z, o):
        zv = linear(xv, z)
        gz = rv * zv.sigmoid()
        m = {"saturation_abs_z_gt_5": (zv.abs() > 5).float().mean().item()}
        for name, actual in (("gate_only", linear(gz, out_teacher)), ("output_only", linear(gv, o)),
                             ("paired", linear(gz, o))):
            m[name] = relative_error(actual, tv).item()
        if not all(np.isfinite(v) for v in m.values()):
            raise FloatingPointError("nonfinite paired QAT metrics")
        return m

    bz, bo = bits
    rtn = metrics(fake_quant(z_teacher, *rtn_init(z_teacher, bz), bz),
                  fake_quant(out_teacher, *rtn_init(out_teacher, bo), bo))
    z = QuantProjection(z_teacher, wls_init(z_teacher, dx, bz), bz)
    o = QuantProjection(out_teacher, wls_init(out_teacher, dg, bo), bo)
    params = [z.weight, o.weight, z.scale, z.bias, o.scale, o.bias]
    opt = torch.optim.AdamW([{"params": params[:2], "lr": 1e-4}, {"params": params[2:], "lr": 2.5e-5}],
                            weight_decay=0, fused=x.is_cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    rng = torch.Generator(device=x.device).manual_seed(seed)
    history = []
    best_error = float("inf")
    best_params = None
    best = None

    @torch.no_grad()
    def evaluate(step):
        nonlocal best_error, best_params, best
        m = {"step": step, **metrics(z(), o())}
        history.append(m)
        if m["paired"] < best_error:
            best_error, best = m["paired"], m
            best_params = [p.detach().clone() for p in params]
        if report:
            report(m)

    evaluate(0)
    batch = min(batch_size, train_rows)
    order = torch.randperm(train_rows, generator=rng, device=x.device)
    cursor = 0
    for step in range(1, steps + 1):
        if cursor + batch > train_rows:
            order = torch.randperm(train_rows, generator=rng, device=x.device)
            cursor = 0
        idx = order[cursor:cursor + batch]
        cursor += batch
        opt.zero_grad(set_to_none=True)
        loss = relative_error(paired_forward(x[idx], normalized_y[idx], z(), o()), target[idx])
        loss.backward()
        opt.step()
        schedule.step()
        if step % eval_every == 0 or step == steps:
            evaluate(step)

    with torch.no_grad():
        for p, winner in zip(params, best_params):
            p.copy_(winner)
    return z, o, {"teacher_saturation_abs_z_gt_5": teacher_sat,
                  "teacher_val_saturation_abs_z_gt_5": teacher_val_sat, "rtn": rtn,
                  "wls_step0": history[0], "best": best, "history": history}


def projection_tensors(layer, name, packed):
    return {f"{projection_key(layer, name)}.{suffix}": t for suffix, t in packed.items()}


def override_layout(candidate):
    bits = CANDIDATES[candidate]
    expected = {}
    for layer in GDN_LAYERS:
        for (proj, (n, k)), b in zip(PROJECTIONS.items(), bits):
            prefix = projection_key(layer, proj)
            expected[prefix + ".weight"] = ("U32", (n, k * b // 32))
            for field in ("scales", "biases"):
                expected[prefix + f".{field}"] = ("BF16", (n, k // GROUP))
    return expected


def validate_override(path, candidate):
    """Reject wrong layer IDs, tensor sets, widths, affine group shapes and dtypes."""
    expected = override_layout(candidate)
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        if keys != set(expected):
            raise ValueError(f"override key mismatch: missing={sorted(expected.keys() - keys)}, extra={sorted(keys - expected.keys())}")
        for key, (dtype, shape) in expected.items():
            t = sf.get_slice(key)
            if t.get_dtype() != dtype or tuple(t.get_shape()) != shape:
                raise ValueError(f"invalid override layout for {key}")
            if dtype == "BF16":
                values = sf.get_tensor(key).float()
                if not values.isfinite().all() or (key.endswith(".scales") and (values.abs() < SCALE_FLOOR).any()):
                    raise ValueError(f"invalid affine metadata for {key}")
    return len(expected)


def atomic_safetensors(path, tensors, *, metadata, validate=None):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        save_file(tensors, tmp, metadata=metadata)
        if validate is not None:
            validate(tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def export_override(path, tensors, candidate, *, metadata=None):
    atomic_safetensors(path, tensors, metadata={**(metadata or {}), "candidate": candidate, "group_size": str(GROUP)},
                       validate=lambda p: validate_override(p, candidate))
