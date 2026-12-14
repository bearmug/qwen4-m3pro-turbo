#!/usr/bin/env python3
"""Offline MoDES (Stateless MoE Dynamic Top-k Expert Skipping) threshold calibrator.

Uses clean zero-overlap Q4MC activation+router dumps (tools/dump_moe_calib) and
computes exact per-token 8x8 expert Gram matrices per layer in one pass, then
solves the global distortion-minimal per-layer (tau, min_k, renorm) allocation
across all 40 MoE layers. Zero eval data is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "tools" / "pareto_2bit"))
sys.path.insert(0, str(REPO / "tools" / "mtp_distill"))

import quant_2bit_core as qc  # noqa: E402
from qwen4_mtp_torch import StModel  # noqa: E402

NUM_LAYERS = 40
NUM_EXPERTS = 256
TOP_K = 8
HID = 2048
INTER = 512


def _load_proj_f32(model: StModel, name_prefix: str, K: int, bits: int, gs: int, device: torch.device) -> torch.Tensor:
    _, _, w = model.get(f"{name_prefix}.weight")
    _, _, s = model.get(f"{name_prefix}.scales")
    _, _, b = model.get(f"{name_prefix}.biases")
    return qc.dequantize_mlx_affine_t(w, s, b, K, bits, gs, device=device)


def _eval_swiglu_experts(
    x: torch.Tensor,
    ids: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exact routed expert outputs U[N, K, HID] grouped by expert id."""
    N, K = ids.shape
    u_out = torch.empty((N, K, HID), dtype=torch.float32, device=x.device)
    flat_ids = ids.reshape(-1)
    flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    sorted_ids_cpu = flat_ids[order].cpu()
    counts = torch.bincount(sorted_ids_cpu, minlength=NUM_EXPERTS).tolist()
    sorted_tok = flat_tok[order]
    off = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tok_idx = sorted_tok[off : off + cnt]
        slot_pos = order[off : off + cnt]
        off += cnt
        xe = x[tok_idx]  # [cnt, HID]
        g = xe @ gate_w[e].t()  # [cnt, INTER]
        u = xe @ up_w[e].t()
        act = torch.nn.functional.silu(g) * u
        ye = act @ down_w[e].t()  # [cnt, HID]
        u_out.reshape(N * K, HID)[slot_pos] = ye
    return u_out


@torch.no_grad()
def collect_layer_gram(
    model: StModel,
    q4mc_path: Path,
    layer_idx: int,
    max_tokens: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (ids[N,8] u8, w_sorted[N,8] f32, G[N,8,8] f32, y_full_norm2[N] f32)."""
    x_np, ids_np, w_np = qc.read_q4mc_layer(q4mc_path, layer_idx)
    if max_tokens > 0 and x_np.shape[0] > max_tokens:
        x_np = x_np[:max_tokens]
        ids_np = ids_np[:max_tokens]
        w_np = w_np[:max_tokens]
    N = x_np.shape[0]

    # Sort each token's 8 slots descending by routing weight so min_k prefixes are trivial.
    perm = np.argsort(-w_np.astype(np.float32), axis=1, kind="stable")
    rows = np.arange(N)[:, None]
    ids_s = ids_np[rows, perm]
    w_s = w_np[rows, perm].astype(np.float32)
    w_s = w_s / np.maximum(w_s.sum(axis=1, keepdims=True), 1e-12)

    pre = f"language_model.model.layers.{layer_idx}.mlp"
    gate_w = _load_proj_f32(model, f"{pre}.switch_mlp.gate_proj", HID, 3, 64, device)
    up_w = _load_proj_f32(model, f"{pre}.switch_mlp.up_proj", HID, 3, 64, device)
    down_w = _load_proj_f32(model, f"{pre}.switch_mlp.down_proj", INTER, 3, 64, device)

    x_t = torch.from_numpy(x_np.astype(np.float32)).to(device)
    ids_t = torch.from_numpy(ids_s.astype(np.int64)).to(device)
    w_t = torch.from_numpy(w_s).to(device)

    # Chunk over tokens to bound MPS/CPU temporary memory cleanly.
    G_all = np.empty((N, TOP_K, TOP_K), dtype=np.float32)
    y_norm2 = np.empty(N, dtype=np.float32)
    sh_g = _load_proj_f32(model, f"{pre}.shared_expert.gate_proj", HID, 8, 128, device)
    sh_u = _load_proj_f32(model, f"{pre}.shared_expert.up_proj", HID, 8, 128, device)
    sh_d = _load_proj_f32(model, f"{pre}.shared_expert.down_proj", INTER, 8, 128, device)
    sh_eg = _load_proj_f32(model, f"{pre}.shared_expert_gate", HID, 8, 64, device)

    chunk = 1024
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        xc = x_t[s0:s1]
        U = _eval_swiglu_experts(xc, ids_t[s0:s1], gate_w, up_w, down_w)  # [c, 8, HID]
        G_c = torch.bmm(U, U.transpose(1, 2))  # [c, 8, 8]
        G_all[s0:s1] = G_c.cpu().numpy()

        y_routed = torch.bmm(w_t[s0:s1].unsqueeze(1), U).squeeze(1)
        sg = torch.nn.functional.silu(xc @ sh_g.t()) * (xc @ sh_u.t())
        se = torch.sigmoid(xc @ sh_eg.t())
        y_sh = (sg @ sh_d.t()) * se
        y_tot = y_routed + y_sh
        y_norm2[s0:s1] = (y_tot * y_tot).sum(dim=-1).cpu().numpy()

    return ids_s, w_s, G_all, y_norm2


def eval_policy(
    ids_s: np.ndarray,
    w_s: np.ndarray,
    G: np.ndarray,
    y_norm2: np.ndarray,
    tau: float,
    min_k: int,
    renorm: bool,
) -> Dict[str, float]:
    """Evaluate exact MoE relative L2 error, avg active experts/tok, and M=8 unique experts."""
    N = w_s.shape[0]
    keep = w_s >= tau
    keep[:, :min_k] = True
    w_p = np.where(keep, w_s, 0.0)
    if renorm:
        denom = np.maximum(w_p.sum(axis=1, keepdims=True), 1e-12)
        w_p = w_p / denom
    dw = (w_p - w_s).astype(np.float64)  # [N, 8]
    err2 = np.einsum("ni,nij,nj->n", dw, G.astype(np.float64), dw, optimize=True)
    err2 = np.maximum(err2, 0.0)
    rel_l2 = float(np.sqrt(err2.sum() / np.maximum(float(y_norm2.astype(np.float64).sum()), 1e-12)))
    avg_k = float(keep.sum() / N)

    # Measure unique experts across contiguous M=8 windows (matches decode verification batches).
    nw = N // 8
    ids_w = ids_s[: nw * 8].reshape(nw, 8, TOP_K)
    keep_w = keep[: nw * 8].reshape(nw, 8, TOP_K)
    uniq_counts = []
    for wi in range(nw):
        active = ids_w[wi][keep_w[wi]]
        uniq_counts.append(len(np.unique(active)))
    avg_u8 = float(np.mean(uniq_counts)) if uniq_counts else 0.0
    return {"tau": float(tau), "min_k": int(min_k), "rel_l2": rel_l2, "avg_k": avg_k, "avg_u8": avg_u8}


def solve_global_budget(
    per_layer_cands: List[List[Dict[str, float]]],
    target_u8_frac: float,
    protected_layers: Dict[int, int],
) -> List[Dict[str, float]]:
    """Greedy marginal-distortion knapsack across 40 layers from baseline (tau=0) down to target_u8_frac."""
    # Pick monotone Pareto frontier per layer ordered by decreasing avg_u8 (increasing savings).
    n_layers = len(per_layer_cands)
    frontiers: List[List[Dict[str, float]]] = []
    for l, cands in enumerate(per_layer_cands):
        base = dict(cands[0])  # tau=0.0 -> baseline
        # Enforce layer-specific min_k floor (e.g., layer 0 and layers 38..39 stay conservative).
        mk_floor = protected_layers.get(l, 1)
        filt = [c for c in cands if c["min_k"] >= mk_floor and c["tau"] > 0.0 and base["avg_u8"] - c["avg_u8"] > 0.02]
        # Walk in decreasing avg_u8 (increasing savings), keeping a non-dominated Pareto stack.
        filt.sort(key=lambda c: (-c["avg_u8"], c["rel_l2"]))
        pareto: List[Dict[str, float]] = []
        for c in filt:
            while pareto and c["rel_l2"] <= pareto[-1]["rel_l2"] + 1e-6:
                pareto.pop()
            pareto.append(c)
        pts = [(0.0, base["rel_l2"] ** 2, base)]
        for c in pareto:
            saved = base["avg_u8"] - c["avg_u8"]
            if saved - pts[-1][0] > 0.02:
                pts.append((saved, c["rel_l2"] ** 2, c))
        conv = [pts[0]]
        for pt in pts[1:]:
            while len(conv) >= 2:
                s0, d0, _ = conv[-2]
                s1, d1, _ = conv[-1]
                s2, d2, _ = pt
                if (d2 - d0) * (s1 - s0) <= (d1 - d0) * (s2 - s0):
                    conv.pop()
                else:
                    break
            conv.append(pt)
        frontiers.append([p[2] for p in conv])

    idx = [0] * n_layers
    base_u8 = sum(f[0]["avg_u8"] for f in frontiers) / n_layers
    target_u8 = base_u8 * target_u8_frac
    cur_u8 = base_u8

    while cur_u8 > target_u8:
        best_l = -1
        best_slope = float("inf")
        for l in range(n_layers):
            i = idx[l]
            f = frontiers[l]
            if i + 1 >= len(f):
                continue
            du = f[i]["avg_u8"] - f[i + 1]["avg_u8"]
            dd = max(0.0, f[i + 1]["rel_l2"] ** 2 - f[i]["rel_l2"] ** 2)
            # Layer-0 / 38-39 extra protection weight (2x penalty against early/late drift).
            pen = 2.0 if l in (0, n_layers - 2, n_layers - 1) else 1.0
            slope = pen * dd / max(du, 1e-6)
            if slope < best_slope:
                best_slope = slope
                best_l = l
        if best_l < 0:
            print(
                f"[modes] warning: protected_layers floor stopped at u8={cur_u8:.2f} > target={target_u8:.2f}",
                file=sys.stderr,
            )
            break
        cur_u8 -= (frontiers[best_l][idx[best_l]]["avg_u8"] - frontiers[best_l][idx[best_l] + 1]["avg_u8"]) / n_layers
        idx[best_l] += 1

    return [dict(frontiers[l][idx[l]], layer=l, base_u8=frontiers[l][0]["avg_u8"]) for l in range(n_layers)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--q4mc", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=REPO / "artifacts" / "modes")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = StModel(args.model)
    hdr = qc.read_q4mc_header(args.q4mc)
    if hdr["n_layers"] != NUM_LAYERS or hdr["hidden"] != HID or hdr["top_k"] != TOP_K:
        raise ValueError(f"unexpected Q4MC geometry: {hdr}")
    n_use = min(hdr["n_tokens"], args.max_tokens) if args.max_tokens > 0 else hdr["n_tokens"]
    if n_use < 8:
        raise ValueError(f"need at least 8 calibration tokens for M=8 union stats, got {n_use}")
    print(f"[modes] Q4MC header: {hdr}, device={device}, max_tokens={args.max_tokens}")

    taus = [0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.075, 0.09, 0.105, 0.12, 0.135, 0.15]
    min_ks = [1, 2, 3, 4, 5, 6]

    cands_renorm: List[List[Dict[str, float]]] = []
    cands_noren: List[List[Dict[str, float]]] = []
    t0 = time.time()
    for l in range(NUM_LAYERS):
        ids_s, w_s, G, y_norm2 = collect_layer_gram(model, args.q4mc, l, args.max_tokens, device)
        row_r = [eval_policy(ids_s, w_s, G, y_norm2, 0.0, TOP_K, True)]
        row_nr = [eval_policy(ids_s, w_s, G, y_norm2, 0.0, TOP_K, False)]
        for tau in taus[1:]:
            for mk in min_ks:
                row_r.append(eval_policy(ids_s, w_s, G, y_norm2, tau, mk, True))
                row_nr.append(eval_policy(ids_s, w_s, G, y_norm2, tau, mk, False))
        cands_renorm.append(row_r)
        cands_noren.append(row_nr)
        if l in (0, 10, 20, 30, 39):
            sample_r = [c for c in row_r if abs(c["tau"] - 0.09) < 1e-6 and c["min_k"] == 4][0]
            sample_nr = [c for c in row_nr if abs(c["tau"] - 0.09) < 1e-6 and c["min_k"] == 4][0]
            print(
                f"  [L{l:02d}] base_u8={row_r[0]['avg_u8']:.2f} | tau=0.09,mk=4: "
                f"renorm(u8={sample_r['avg_u8']:.2f}, rel={sample_r['rel_l2']:.4f}) vs "
                f"noren(u8={sample_nr['avg_u8']:.2f}, rel={sample_nr['rel_l2']:.4f}) ({time.time() - t0:.1f}s)"
            )

    protected = {0: 5, 1: 4, 37: 4, 38: 5, 39: 6}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for tag, frac in [("mild78", 0.78), ("med70", 0.70), ("agg62", 0.62)]:
        for rname, pool, rflag in [("renorm", cands_renorm, True), ("noren", cands_noren, False)]:
            sol = solve_global_budget(pool, frac, protected)
            mean_base_u8 = float(np.mean([x["base_u8"] for x in sol]))
            mean_u8 = float(np.mean([x["avg_u8"] for x in sol]))
            mean_k = float(np.mean([x["avg_k"] for x in sol]))
            rms_rel = float(np.sqrt(np.mean([x["rel_l2"] ** 2 for x in sol])))
            out_obj = {
                "renorm": rflag,
                "target_u8_frac": frac,
                "summary": {
                    "base_avg_u8": round(mean_base_u8, 3),
                    "pruned_avg_u8": round(mean_u8, 3),
                    "u8_ratio": round(mean_u8 / mean_base_u8, 4),
                    "avg_k": round(mean_k, 3),
                    "rms_layer_rel_l2": round(rms_rel, 5),
                },
                "layers": sol,
            }
            out_path = args.out_dir / f"modes_{tag}_{rname}.json"
            out_path.write_text(json.dumps(out_obj, indent=2))
            cut_pct = 100.0 * (1.0 - mean_u8 / mean_base_u8) if mean_base_u8 > 0 else 0.0
            print(
                f"[modes] {out_path.name}: u8 {mean_base_u8:.2f} -> {mean_u8:.2f} "
                f"({cut_pct:.1f}% cut), avg_k={mean_k:.2f}, rms_rel={rms_rel:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
