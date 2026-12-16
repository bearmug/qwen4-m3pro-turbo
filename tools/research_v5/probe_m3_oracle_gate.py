#!/usr/bin/env python3
"""0-CU Trajectory-Oracle Kill Gate for v5 Probe M3 (Mid-Pass Suffix Eviction M=8 -> M_sub at Layer L_cut).

Evaluates exact conditional acceptance P(a <= M_sub | ADAPT=2 chose M=8) and
whole-trajectory oracle throughput gain under both measured phase0 C(T) and v3 FAST C(T).
Zero GPU calls; uses archived Q4DF marginals (26 sequences, 4,394 greedy steps).
"""
import json
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FAST_V3 = {1: 24.95, 2: 32.66, 3: 38.77, 4: 40.76, 5: 44.24, 6: 44.57, 7: 48.93, 8: 51.04}


def prepare_seq(s):
    rows = s["steps"]
    truth = rows["next_tok"]
    ids = rows["top32_ids"]
    lg = rows["top32_logits"].astype(np.float64)
    hit = ids == rows["df_linear"][..., None]
    logp = lg - rows["logsumexp"][..., None]
    p = np.exp(logp)
    q = np.clip(np.sum(p * hit, axis=-1), 0.0, 1.0)
    base_fast = np.array([FAST_V3[t] for t in range(1, 9)])
    ea = 1.0 + np.cumsum(np.cumprod(q.astype(np.float32).astype(np.float64), axis=1), axis=1)
    adapt2_T = 2 + np.argmax(ea / np.maximum(1.0, base_fast[1:] + 5.0), axis=1)
    sites = np.arange(len(truth))[:, None] + np.arange(7)
    correct = np.zeros_like(sites, dtype=bool)
    valid = sites < len(truth)
    correct[valid] = rows["df_linear"][valid] == truth[sites[valid]]
    # accepted_full in [1..8] = number of emitted tokens if we run M=8 (k=7 drafts + 1 bonus)
    accepted_drafts = np.cumprod(correct, axis=1).sum(axis=1)  # 0..7
    return {"id": s["id"], "n": len(truth), "adapt2_T": adapt2_T, "accepted_drafts": accepted_drafts}


def replay(seqs, c_ms: dict[int, float], draft_ms: float, base_policy: str, l_cut: int | None, m_sub: int, overhead_ms: float = 0.0):
    """Replay trajectory under base_policy ('adapt2' or 'fixed_m8'), with optional oracle mid-pass eviction.

    When l_cut is not None and chosen T > m_sub:
      - If true emitted tokens a = min(T, accepted_drafts + 1) <= m_sub:
        oracle evicts suffix at layer l_cut -> saves (1 - l_cut/40) * (C(T) - C(m_sub)) ms,
        emits the exact same a tokens (zero false positives, exact same trajectory!).
      - Overhead h ms is charged on every round where T > m_sub (even if not evicted).
    """
    frac_rem = 0.0 if l_cut is None else (40 - l_cut) / 40.0
    total_toks = 0
    total_ms = 0.0
    rounds = 0
    eligible_m_gt_sub = 0
    evicted = 0
    m8_rounds = 0
    m8_a_le_sub = 0
    hist_a_given_m8 = {i: 0 for i in range(1, 9)}

    for s in seqs:
        pos = 0
        n = s["n"]
        while pos < n:
            rem = n - pos
            T_raw = 8 if base_policy == "fixed_m8" else int(s["adapt2_T"][pos])
            T = min(T_raw, rem)
            a_full = min(T, int(s["accepted_drafts"][pos]) + 1)
            step_ms = c_ms[T] + (draft_ms if T > 1 else 0.0)
            if T == 8:
                m8_rounds += 1
                hist_a_given_m8[a_full] += 1
                if a_full <= m_sub:
                    m8_a_le_sub += 1
            if l_cut is not None and T > m_sub:
                eligible_m_gt_sub += 1
                step_ms += overhead_ms
                if a_full <= m_sub:
                    evicted += 1
                    step_ms -= frac_rem * max(0.0, c_ms[T] - c_ms[m_sub])
            total_toks += a_full
            total_ms += step_ms
            rounds += 1
            pos += a_full

    return {
        "tok_s": round(1000.0 * total_toks / total_ms, 3),
        "tokens": total_toks,
        "rounds": rounds,
        "total_ms": round(total_ms, 2),
        "m8_rounds": m8_rounds,
        "m8_a_le_sub": m8_a_le_sub,
        "p_a_le_sub_given_m8": round(m8_a_le_sub / m8_rounds, 4) if m8_rounds else 0.0,
        "eligible_rounds_T_gt_sub": eligible_m_gt_sub,
        "evicted_rounds": evicted,
        "p_evicted_given_eligible": round(evicted / eligible_m_gt_sub, 4) if eligible_m_gt_sub else 0.0,
        "hist_a_given_m8": hist_a_given_m8,
    }


def main():
    util = runpy.run_path(str(ROOT / "tools/sim_phase0_tree.py"))
    raw_seqs = util["load_trace"](ROOT / "results/phase0_dflash_marginals.bin")
    seqs = [prepare_seq(s) for s in raw_seqs]
    raw_c = json.loads((ROOT / "results/phase0_c_curve_m1_8.json").read_text())
    c_phase0 = {t: util["ver_ms"](raw_c, t) for t in range(1, 9)}
    draft_ms = float(raw_c["draft_ms"])

    out = {"draft_ms": draft_ms, "cost_models": {"phase0_measured": c_phase0, "v3_fast_table": FAST_V3}, "scenarios": {}}

    for cname, cmap in [("phase0_measured", c_phase0), ("v3_fast_table", FAST_V3)]:
        sc = {}
        for pol in ("adapt2", "fixed_m8"):
            base = replay(seqs, cmap, draft_ms, pol, l_cut=None, m_sub=4)
            runs = {"baseline": base}
            for l_cut in (8, 4):
                for m_sub in (4, 2):
                    r = replay(seqs, cmap, draft_ms, pol, l_cut=l_cut, m_sub=m_sub, overhead_ms=0.0)
                    r["oracle_gain_pct"] = round(100.0 * (r["tok_s"] / base["tok_s"] - 1.0), 2)
                    runs[f"oracle_L{l_cut}_to_M{m_sub}_h0"] = r
            sc[pol] = runs
        out["scenarios"][cname] = sc

    # Gate: on adapt2 (production policy), even a 100% PERFECT ZERO-OVERHEAD ORACLE at L=8 -> M=4 must beat +4.0%
    p0_l8 = out["scenarios"]["phase0_measured"]["adapt2"]["oracle_L8_to_M4_h0"]["oracle_gain_pct"]
    p0_l4 = out["scenarios"]["phase0_measured"]["adapt2"]["oracle_L4_to_M4_h0"]["oracle_gain_pct"]
    v3_l8 = out["scenarios"]["v3_fast_table"]["adapt2"]["oracle_L8_to_M4_h0"]["oracle_gain_pct"]
    v3_l4 = out["scenarios"]["v3_fast_table"]["adapt2"]["oracle_L4_to_M4_h0"]["oracle_gain_pct"]

    out["summary"] = {
        "adapt2_phase0_oracle_L8_M4_gain_pct": p0_l8,
        "adapt2_phase0_oracle_L4_M4_gain_pct": p0_l4,
        "adapt2_v3fast_oracle_L8_M4_gain_pct": v3_l8,
        "adapt2_v3fast_oracle_L4_M4_gain_pct": v3_l4,
        "gate_min_oracle_gain_pct": 4.0,
        "verdict_L8_M4": "GO_FOR_PREDICTOR_PROBE" if max(p0_l8, v3_l8) >= 4.0 else "KILL_BY_ORACLE_BOUND",
        "verdict_L4_M4": "GO_FOR_PREDICTOR_PROBE" if max(p0_l4, v3_l4) >= 4.0 else "KILL_BY_ORACLE_BOUND",
    }

    dest = ROOT / "results/v5_probe_m3_oracle_gate.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["summary"], indent=2))
    for cname in ("phase0_measured", "v3_fast_table"):
        print(f"\n=== {cname} ===")
        for pol in ("adapt2", "fixed_m8"):
            b = out["scenarios"][cname][pol]["baseline"]
            print(f"  {pol:8s} base={b['tok_s']} tok/s | m8_rounds={b['m8_rounds']} P(a<=4|M8)={100*b['p_a_le_sub_given_m8']:.1f}% hist={b['hist_a_given_m8']}")
            for k in ("oracle_L8_to_M4_h0", "oracle_L4_to_M4_h0", "oracle_L8_to_M2_h0"):
                r = out["scenarios"][cname][pol][k]
                print(f"    {k:20s}: {r['tok_s']} tok/s (+{r['oracle_gain_pct']:.2f}%) evicted={r['evicted_rounds']}/{r['eligible_rounds_T_gt_sub']} ({100*r['p_evicted_given_eligible']:.1f}%)")


if __name__ == "__main__":
    main()
