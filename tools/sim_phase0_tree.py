#!/usr/bin/env python3
"""Offline Kill Gate 0B simulator for DFlash2 marginal traces (Q4DF v1).

Simulates exact sequential round-by-round greedy speculative decoding trajectories:
  - baseline_linear_m8 (fixed k=7, T=8)
  - hybridspec_linear (dynamic linear k in 1..7)
  - ddtree_fixed (T in {4, 6, 8, 10, 12, 16})
  - bastion_dynamic (T_cap in {8, 12, 16}, raw + 2-fold CV calibrated tau)
  - ddtree_selector (fixed & BASTION dynamic using DFlash2 candidate_selector edge scores)
  - ecospec_sensitivity (-10% / 0% / +10% MoE unique-expert cost sensitivity)
"""
import argparse
import heapq
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

STEP_DTYPE = np.dtype([
    ("pos", "<u4"),
    ("anchor_tok", "<i4"),
    ("next_tok", "<i4"),
    ("df_linear", "<i4", (7,)),
    ("top32_ids", "<i4", (7, 32)),
    ("top32_logits", "<f4", (7, 32)),
    ("logsumexp", "<f4", (7,)),
    ("sel_h_f16", "<u2", (7, 256)),
    ("target_experts", "<u2", (40, 8)),
], align=False)
assert STEP_DTYPE.itemsize == 6084


def load_trace(path: Path):
    seqs = []
    with open(path, "rb") as f:
        magic, ver, nseq = struct.unpack("<4sII", f.read(12))
        if magic != b"Q4DF" or ver != 1:
            raise ValueError(f"unsupported trace header: {magic!r} v{ver}")
        for _ in range(nseq):
            (ilen,) = struct.unpack("<I", f.read(4))
            ident = f.read(ilen).decode("utf-8", errors="replace")
            (clen,) = struct.unpack("<I", f.read(4))
            cat = f.read(clen).decode("utf-8", errors="replace")
            plen, nsteps = struct.unpack("<II", f.read(8))
            raw = f.read(nsteps * STEP_DTYPE.itemsize)
            if len(raw) != nsteps * STEP_DTYPE.itemsize:
                raise ValueError("truncated Q4DF step payload")
            seqs.append({
                "id": ident,
                "cat": cat,
                "prompt_len": plen,
                "steps": np.frombuffer(raw, dtype=STEP_DTYPE).copy(),
            })
    return seqs


def load_selector(dflash_dir: Path):
    try:
        from safetensors import safe_open
        import torch  # handles bf16 cleanly
    except ImportError as exc:
        print(f"selector unavailable ({exc}); skipping selector-tree simulation", file=sys.stderr)
        return None
    sf_path = dflash_dir / "model.safetensors"
    if not sf_path.is_file():
        return None
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if "candidate_selector.predecessor_codebook" not in keys:
            return None
        pred = f.get_tensor("candidate_selector.predecessor_codebook").to(torch.float32).numpy()
        succ = f.get_tensor("candidate_selector.successor_codebook").to(torch.float32).numpy()
    return pred, succ


def ver_ms(cost: dict, T: int) -> float:
    return float(cost["ver_ms"][str(T)])


def draft_ms(cost: dict, k: int = 7) -> float:
    byk = cost.get("draft_ms_by_k")
    if byk and str(k) in byk:
        return float(byk[str(k)])
    return float(cost["draft_ms"])


def marginal_probs(row, d: int, top_m: int = 32, tau: float = 1.0):
    logits = row["top32_logits"][d][:top_m].astype(np.float64)
    lse = float(row["logsumexp"][d])
    ids = row["top32_ids"][d][:top_m]
    valid = (ids >= 0) & np.isfinite(logits)
    probs = np.zeros_like(logits)
    if not np.any(valid):
        return ids, probs, logits
    base_p = np.exp(logits[valid] - lse)
    mass = float(np.clip(np.sum(base_p), 0.0, 1.0))
    if abs(tau - 1.0) < 1e-6:
        probs[valid] = base_p
    else:
        # Calibrate over top_m preserving tail mass boundary
        scaled = np.exp((logits[valid] - float(np.max(logits[valid]))) / tau)
        probs[valid] = mass * (scaled / np.sum(scaled))
    return ids, probs, logits


def selector_probs(row, d: int, parent_tok: int, selector, sel_h_cache, tau: float = 1.0):
    pred, succ = selector
    ids, base_p, logits = marginal_probs(row, d, top_m=16, tau=1.0)
    mass = float(np.clip(np.sum(base_p), 0.0, 1.0))
    valid = (ids >= 0) & np.isfinite(logits)
    if not np.any(valid):
        return ids, base_p
    h = sel_h_cache[d]
    pctx = pred[min(parent_tok, len(pred) - 1)] * h
    cands = np.clip(ids[valid], 0, len(succ) - 1)
    edges = succ[cands] @ pctx
    adj = (logits[valid] + edges) / tau
    adj -= np.max(adj)
    w = np.exp(adj)
    out = np.zeros_like(base_p)
    out[valid] = mass * (w / np.sum(w))
    return ids, out


def build_tree_marginal(row, budget: int, tau: float = 1.0):
    """Best-first heap DDTree construction over per-position marginals."""
    per_depth = [marginal_probs(row, d, top_m=32, tau=tau) for d in range(7)]
    # Sort each depth descending by probability
    sorted_d = []
    for ids, probs, _ in per_depth:
        order = np.argsort(probs)[::-1]
        sorted_d.append([(int(ids[r]), float(probs[r])) for r in order if ids[r] >= 0 and probs[r] > 0.0])

    nodes = []
    if not sorted_d[0]:
        return nodes
    # Heap items: (-path_prob, serial, prefix_tuple, depth_idx)
    serial = 0
    heap = [(-sorted_d[0][0][1], serial, (sorted_d[0][0][0],), (0,))]
    # Rank-indexed expansion (DDTree Alg 1): track pushed rank tuples to avoid duplicates
    seen = {(0,)}
    while heap and len(nodes) < budget:
        neg_p, _, prefix, ranks = heapq.heappop(heap)
        p = -neg_p
        nodes.append((prefix, p))
        d = len(prefix) - 1
        # Sibling in same depth
        r_last = ranks[-1]
        if r_last + 1 < len(sorted_d[d]):
            nr = ranks[:-1] + (r_last + 1,)
            if nr not in seen:
                seen.add(nr)
                prev_p = p / max(sorted_d[d][r_last][1], 1e-12)
                np_p = prev_p * sorted_d[d][r_last + 1][1]
                np_pref = prefix[:-1] + (sorted_d[d][r_last + 1][0],)
                serial += 1
                heapq.heappush(heap, (-np_p, serial, np_pref, nr))
        # First child at depth d + 1
        if d + 1 < 7 and sorted_d[d + 1]:
            nr = ranks + (0,)
            if nr not in seen:
                seen.add(nr)
                nc_p = p * sorted_d[d + 1][0][1]
                serial += 1
                heapq.heappush(heap, (-nc_p, serial, prefix + (sorted_d[d + 1][0][0],), nr))
    return nodes


def build_tree_selector(row, budget: int, selector, tau: float = 1.0):
    """Best-first heap tree with DFlash2 candidate_selector parent-conditioned edge probs."""
    sel_h = row["sel_h_f16"].astype(np.float32)  # numpy uint16 bit-view -> float16
    sel_h = row["sel_h_f16"].view(np.float16).astype(np.float32)
    nodes = []
    serial = 0
    ids0, p0 = selector_probs(row, 0, int(row["anchor_tok"]), selector, sel_h, tau=tau)
    heap = []
    for tok, prob in zip(ids0, p0):
        if tok >= 0 and prob > 0.0:
            serial += 1
            heapq.heappush(heap, (-float(prob), serial, (int(tok),), float(prob)))
    while heap and len(nodes) < budget:
        _, _, prefix, prob = heapq.heappop(heap)
        nodes.append((prefix, prob))
        d = len(prefix)
        if d >= 7:
            continue
        ids_c, pc = selector_probs(row, d, prefix[-1], selector, sel_h, tau=tau)
        for tok, cprob in zip(ids_c, pc):
            if tok >= 0 and cprob > 0.0:
                serial += 1
                heapq.heappush(heap, (-(prob * float(cprob)), serial, prefix + (int(tok),), prob * float(cprob)))
    return nodes


def eval_tree_match(truth, nodes) -> int:
    best = 0
    for prefix, _ in nodes:
        n = len(prefix)
        if n <= 7 and prefix == truth[:n]:
            if n > best:
                best = n
    return 1 + best


def fit_temperature(seqs) -> float:
    """Fit temperature tau minimizing binary cross-entropy of top-1 linear acceptance."""
    grid = [round(0.4 + 0.05 * i, 2) for i in range(33)]
    best_tau, best_loss = 1.0, float("inf")
    samples = []
    for s in seqs:
        steps = s["steps"]
        for idx in range(0, max(0, len(steps) - 7), 4):
            row = steps[idx]
            truth = [int(steps[idx + d]["next_tok"]) for d in range(7)]
            for d in range(7):
                ids = row["top32_ids"][d]
                logits = row["top32_logits"][d].astype(np.float64)
                lse = float(row["logsumexp"][d])
                tok = int(row["df_linear"][d])
                hit = np.flatnonzero(ids == tok)
                if not len(hit):
                    continue
                valid = (ids >= 0) & np.isfinite(logits)
                mass = float(np.clip(np.sum(np.exp(logits[valid] - lse)), 0.0, 1.0))
                samples.append((logits[valid], float(logits[hit[0]]), mass, 1.0 if tok == truth[d] else 0.0))
    if not samples:
        return 1.0
    for tau in grid:
        loss = 0.0
        for lvec, lhit, mass, y in samples:
            mx = float(np.max(lvec))
            p = mass * math.exp((lhit - mx) / tau) / float(np.sum(np.exp((lvec - mx) / tau)))
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            loss -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
        if loss < best_loss:
            best_loss, best_tau = loss, tau
    return best_tau


def run_policy(seqs, policy_fn):
    tot_emitted, tot_T, tot_C, rounds = 0, 0, 0.0, 0
    for si, s in enumerate(seqs):
        steps = s["steps"]
        idx = 0
        while idx + 7 < len(steps):
            row = steps[idx]
            truth = tuple(int(steps[idx + d]["next_tok"]) for d in range(7))
            emitted, T, C = policy_fn(si, row, truth)
            tot_emitted += emitted
            tot_T += T
            tot_C += C
            rounds += 1
            idx += emitted
    return {
        "rounds": rounds,
        "emitted": tot_emitted,
        "avg_T": tot_T / rounds if rounds else 0.0,
        "R": tot_emitted / rounds if rounds else 0.0,
        "avg_C_ms": tot_C / rounds if rounds else 0.0,
        "tok_s": (1000.0 * tot_emitted / tot_C) if tot_C > 0 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--cost-json", type=Path, required=True)
    ap.add_argument("--dflash-dir", type=Path, default=None)
    ap.add_argument("--max-t", type=int, default=16)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    seqs = load_trace(args.trace)
    cost = json.loads(args.cost_json.read_text(encoding="utf-8"))
    selector = load_selector(args.dflash_dir) if args.dflash_dir else None
    df_c = draft_ms(cost, 7)

    # 2-fold CV temperatures (fit on odd -> eval on even, fit on even -> eval on odd)
    tau_even_train = fit_temperature(seqs[0::2]) if len(seqs) > 1 else 1.0
    tau_odd_train = fit_temperature(seqs[1::2]) if len(seqs) > 1 else 1.0
    tau_for_seq = [tau_odd_train if (i % 2 == 0) else tau_even_train for i in range(len(seqs))]

    # Verify selector linear agreement if selector loaded
    if selector is not None:
        pred, succ = selector
        same, tot = 0, 0
        for s in seqs[:5]:
            for row in s["steps"][:50]:
                sel_h = row["sel_h_f16"].view(np.float16).astype(np.float32)
                prev = int(row["anchor_tok"])
                for d in range(7):
                    ids, probs = selector_probs(row, d, prev, selector, sel_h)
                    best_tok = int(ids[int(np.argmax(probs))])
                    if best_tok == int(row["df_linear"][d]):
                        same += 1
                    tot += 1
                    prev = best_tok
        print(f"[selector check] top-1 match vs C++ df_linear: {same}/{tot} ({100.0*same/max(1,tot):.1f}%)")

    policies = []

    def p_baseline(si, row, truth):
        m = 0
        for x, y in zip(row["df_linear"], truth):
            if int(x) != y:
                break
            m += 1
        return 1 + m, 8, ver_ms(cost, 8) + df_c

    policies.append(("baseline_linear_m8", p_baseline))

    def p_hybridspec_linear(si, row, truth):
        qs = []
        for d in range(7):
            ids, probs, _ = marginal_probs(row, d, top_m=32, tau=1.0)
            tok = int(row["df_linear"][d])
            hit = np.flatnonzero(ids == tok)
            qs.append(float(probs[hit[0]]) if len(hit) else 0.0)
        best_r, best_k, best_c = -1.0, 1, ver_ms(cost, 2) + df_c
        ea, prod = 1.0, 1.0
        for k in range(1, 8):
            prod *= qs[k - 1]
            ea += prod
            c = ver_ms(cost, k + 1) + df_c
            if ea / c > best_r:
                best_r, best_k, best_c = ea / c, k, c
        m = 0
        for x, y in zip(row["df_linear"][:best_k], truth[:best_k]):
            if int(x) != y:
                break
            m += 1
        return 1 + m, best_k + 1, best_c

    policies.append(("hybridspec_linear", p_hybridspec_linear))

    def p_hybridspec_linear_cvtau(si, row, truth):
        tau = tau_for_seq[si]
        qs = []
        for d in range(7):
            ids, probs, _ = marginal_probs(row, d, top_m=32, tau=tau)
            tok = int(row["df_linear"][d])
            hit = np.flatnonzero(ids == tok)
            qs.append(float(probs[hit[0]]) if len(hit) else 0.0)
        best_r, best_k, best_c = -1.0, 1, ver_ms(cost, 2) + df_c
        ea, prod = 1.0, 1.0
        for k in range(1, 8):
            prod *= qs[k - 1]
            ea += prod
            c = ver_ms(cost, k + 1) + df_c
            if ea / c > best_r:
                best_r, best_k, best_c = ea / c, k, c
        m = 0
        for x, y in zip(row["df_linear"][:best_k], truth[:best_k]):
            if int(x) != y:
                break
            m += 1
        return 1 + m, best_k + 1, best_c

    policies.append(("hybridspec_linear_cvtau", p_hybridspec_linear_cvtau))

    for T in [4, 6, 8, 10, 12, 16]:
        if T > args.max_t:
            continue
        cT = ver_ms(cost, T) + df_c
        policies.append((f"ddtree_fixed_T{T}", lambda si, row, truth, T=T, cT=cT: (
            eval_tree_match(truth, build_tree_marginal(row, T - 1, 1.0)), T, cT
        )))
        if selector is not None and T <= 8:
            policies.append((f"ddtree_sel_fixed_T{T}", lambda si, row, truth, T=T, cT=cT: (
                eval_tree_match(truth, build_tree_selector(row, T - 1, selector, 1.0)), T, cT
            )))

    for cap in [8, 12, 16]:
        if cap > args.max_t:
            continue

        def make_bastion(cap_val, use_cv_tau, use_sel):
            def _fn(si, row, truth):
                tau = tau_for_seq[si] if use_cv_tau else 1.0
                nodes = build_tree_selector(row, cap_val - 1, selector, tau) if use_sel else build_tree_marginal(row, cap_val - 1, tau)
                best_s, best_t, best_c = -1.0, 2, ver_ms(cost, 2) + df_c
                ea = 1.0
                for idx_n in range(1, min(cap_val, len(nodes) + 1) + 1):
                    if idx_n >= 2:
                        ea += nodes[idx_n - 2][1]
                    c = ver_ms(cost, idx_n) + df_c
                    if ea / c > best_s:
                        best_s, best_t, best_c = ea / c, idx_n, c
                return eval_tree_match(truth, nodes[:best_t - 1]), best_t, best_c
            return _fn

        policies.append((f"bastion_dyn_cap{cap}", make_bastion(cap, False, False)))
        policies.append((f"bastion_cvtau_cap{cap}", make_bastion(cap, True, False)))
        if selector is not None:
            policies.append((f"bastion_sel_cap{cap}", make_bastion(cap, False, True)))
            policies.append((f"bastion_sel_cvtau_cap{cap}", make_bastion(cap, True, True)))

    results = []
    base_tps = None
    print(f"{'method':28} {'avg_T':>6} {'R(tok/rnd)':>11} {'avg_C_ms':>9} {'tok/s':>8} {'vs_base':>8}")
    for name, fn in policies:
        res = run_policy(seqs, fn)
        if base_tps is None:
            base_tps = res["tok_s"]
        res["method"] = name
        res["vs_baseline"] = res["tok_s"] / base_tps if base_tps else 0.0
        results.append(res)
        print(f"{name:28} {res['avg_T']:6.2f} {res['R']:11.3f} {res['avg_C_ms']:9.2f} {res['tok_s']:8.2f} {res['vs_baseline']:7.3f}x")

    # EcoSpec + 2610.38981 sensitivity on best policy at avg_T <= 8
    eligible_t8 = [r for r in results if r["avg_T"] <= 8.05]
    best_t8 = max(eligible_t8, key=lambda r: r["tok_s"])
    avg_u = cost.get("avg_unique") or {}
    eco_report = {}
    if "4" in avg_u and "8" in avg_u and float(avg_u["8"]) > float(avg_u["4"]):
        eta_layer = (ver_ms(cost, 8) - ver_ms(cost, 4)) / (float(avg_u["8"]) - float(avg_u["4"]))
        # Approximate unique expert cost share at best_t8['avg_T']
        t_lo = max(1, int(math.floor(best_t8["avg_T"])))
        t_hi = min(16, int(math.ceil(best_t8["avg_T"])))
        u_interp = 0.5 * (float(avg_u.get(str(t_lo), avg_u["8"])) + float(avg_u.get(str(t_hi), avg_u["8"])))
        print(f"\n[EcoSpec / 2610.38981 sensitivity on {best_t8['method']}] eta={eta_layer:.3f} ms/avg_uniq_expert, U(T={best_t8['avg_T']:.2f})~={u_interp:.1f}")
        for label, frac in [("ecospec_-10pct_experts", -0.10), ("nominal_0pct", 0.0), ("branch_scatter_+10pct", +0.10)]:
            dc = frac * u_interp * eta_layer
            c_adj = max(10.0, best_t8["avg_C_ms"] + dc)
            tps_adj = 1000.0 * best_t8["R"] / c_adj
            eco_report[label] = {"avg_C_ms": round(c_adj, 2), "tok_s": round(tps_adj, 2)}
            print(f"  {label:24}: C={c_adj:5.2f} ms -> {tps_adj:6.2f} tok/s")

    print(f"\nCV taus: even->odd={tau_even_train:.2f}, odd->even={tau_odd_train:.2f}")
    gate_pass = any(r["avg_T"] <= 8.0 and r["R"] >= 4.5 and r["tok_s"] >= 105.0 for r in results)
    print(f"Kill Gate 0B (R >= 4.5 at T <= 8 AND tok/s >= 105): {'PASS' if gate_pass else 'FAIL (see numbers)'}")
    if args.out_json:
        args.out_json.write_text(
            json.dumps({
                "n_seqs": len(seqs),
                "total_steps": sum(len(s["steps"]) for s in seqs),
                "cv_taus": [tau_even_train, tau_odd_train],
                "results": results,
                "ecospec_sensitivity": eco_report,
                "kill_gate_0b": gate_pass,
            }, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
