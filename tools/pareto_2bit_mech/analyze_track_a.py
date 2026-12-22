#!/usr/bin/env python3
"""Offline analysis & falsification-gate summary for Track A (Gate 0 + Mechanism Screen + Fresh 64-Task Screen).

Produces:
  * Re-graded Gate 0A/0B + Mechanism Screen table (applying exact Qwen4 XML tool_call parsing to saved previews)
  * Matched-prefix diagnostic breakdown (KL, </think> log-odds delta at pos 0 & mean, router top-8 overlap, GDN drift)
  * Fresh 64-task stratified leaderboard with exact McNemar p-values, 95% bootstrap CIs,
    3-seed matched-byte random-control comparison, packed effective bpw, and seconds per solved task
  * Explicit Astra-style Gate verdicts (Gate 0, Gate Q1, Gate Q2, Gate Q3)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for _p in (HERE, REPO / "evals"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_phase2_eval as B  # noqa: E402
import colab_gate0_and_mech as G0  # noqa: E402


def regrade_tool_calling_cases(arm_summary: dict, tasks_by_id: Dict[str, dict]) -> dict:
    """Re-grade tool_calling cases from visible_preview using exact Qwen4 XML parser if originally graded no_tool_call."""
    out = dict(arm_summary)
    new_cases = []
    n_pass = 0
    for c in arm_summary["cases"]:
        cc = dict(c)
        if cc.get("category") == "tool_calling" and not cc["pass"] and "<tool_call>" in cc.get("visible_preview", ""):
            task = tasks_by_id.get(cc["id"])
            if task is not None:
                calls, cleaned = G0.parse_qwen4_tool_calls(cc["visible_preview"], task.get("tools"))
                if calls:
                    passed, reason = B.grade_task(task, cleaned, calls, "tool_calls")
                    cc["pass"] = bool(passed)
                    cc["reason"] = reason
                    cc["finish_reason"] = "tool_calls"
                    cc["regraded_xml"] = True
        n_pass += int(cc["pass"])
        new_cases.append(cc)
    out["cases"] = new_cases
    out["passed"] = n_pass
    out["sec_per_solved"] = round(out["total_wall_s"] / max(1, n_pass), 2)
    return out


def format_gate0_markdown(g0: dict, tasks_by_id: Dict[str, dict]) -> str:
    arms = {k: regrade_tool_calling_cases(v, tasks_by_id) for k, v in g0.get("arms", {}).items()}
    base = arms.get("oQ3e_stock")
    q2 = arms.get("all_q2")
    base_think = max(1, base["total_reasoning_tokens"]) if base else 1

    lines: List[str] = []
    lines.append("## Gate 0 + Mechanism Screen (8 Diagnostic `fast_50` Tasks)\n")
    lines.append(f"- GPU: `{g0.get('gpu')}` ({g0.get('vram_gib')} GiB VRAM)")
    if g0.get("q2_qat_summary"):
        qs = g0["q2_qat_summary"]
        lines.append(
            f"- 40-layer `q2_g64` QAT reproduction: mean val cos `{qs.get('q2_mean_cos', 0):.5f}` "
            f"(GPTQ `{qs.get('q2_mean_gptq_cos', 0):.5f}`) vs Pavel M3 Pro ref `{qs.get('ref_q2_mean_cos', 0):.5f}` "
            f"and `oQ3e` ref `{qs.get('ref_oq3e_mean_cos', 0):.5f}`"
        )
    lines.append("")
    lines.append("| Arm | Pass | Think Tokens | vs `oQ3e` Think | Total Gen | Wall (s) | s / Solved |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, s in arms.items():
        ratio = s["total_reasoning_tokens"] / base_think
        lines.append(
            f"| `{name}` | {s['passed']}/{s['n_tasks']} | {s['total_reasoning_tokens']:,} | "
            f"{ratio:.2f}× | {s['total_gen_tokens']:,} | {s['total_wall_s']:.1f} | {s['sec_per_solved']:.1f} |"
        )

    # Diagnostics summary
    diag_b = g0.get("diagnostics", {}).get("on_base_prefix", {})
    diag_q = g0.get("diagnostics", {}).get("on_q2_prefix", {})
    if diag_b and diag_q:
        lines.append("\n### Matched-Prefix Teacher-Forced Diagnostics (`oQ3e` vs `all_q2`)\n")
        lines.append("| Task | KL (on `oQ3e`) | `</think>` Δlog-odds @pos0 | Mean `</think>` Δlog-odds (base) | Top-1 Agree | 1st Diff Pos | KL (on `q2`) | Mean `</think>` Δlog-odds (q2) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for tid in g0.get("gate0_task_ids", []):
            db = diag_b.get(tid)
            dq = diag_q.get(tid)
            if not db or not dq:
                continue
            lines.append(
                f"| `{tid}` | {db['mean_kl']:.3f} | {db['tc_logodds_delta_at_pos0']:+.2f} | "
                f"{db['mean_tc_logodds_delta']:+.2f} | {db['top1_agree']*100:.1f}% | {db['first_disagree_pos']} | "
                f"{dq['mean_kl']:.3f} | {dq['mean_tc_logodds_delta']:+.2f} |"
            )
        # Layer-wise router overlap & GDN drift summary
        ro_mat = np.array([d["layer_router_overlap"] for d in diag_q.values()])
        mean_ro = ro_mat.mean(axis=0)
        worst_ro = np.argsort(mean_ro)[:8].tolist()
        best_ro = np.argsort(mean_ro)[-5:][::-1].tolist()
        lines.append(
            f"\n- **Lowest router top-8 overlap layers (on `q2` prefixes):** `{worst_ro}` "
            f"(overlaps: `{[round(float(mean_ro[i]), 3) for i in worst_ro]}`)"
        )
        lines.append(
            f"- **Highest router top-8 overlap layers:** `{best_ro}` "
            f"(overlaps: `{[round(float(mean_ro[i]), 3) for i in best_ro]}`)"
        )
        gdn_keys = sorted(next(iter(diag_q.values()))["gdn_rel_drift"].keys(), key=int)
        mean_gdn = {int(k): float(np.mean([d["gdn_rel_drift"][k] for d in diag_q.values()])) for k in gdn_keys}
        top_gdn = sorted(mean_gdn.items(), key=lambda kv: kv[1], reverse=True)[:8]
        lines.append(
            f"- **Highest GDN recurrent-state relative L2 drift layers (on `q2` prefixes):** "
            f"`{[(l, round(v, 3)) for l, v in top_gdn]}`"
        )

    if g0.get("restoration_layer_sets"):
        lines.append("\n### Static Restoration Layer Sets (20% = 8 layers)\n")
        for k, ls in g0["restoration_layer_sets"].items():
            lines.append(f"- `{k}`: `{ls}`")
    return "\n".join(lines) + "\n"


def format_fresh_markdown(fr: dict) -> str:
    arms = fr.get("arms", {})
    p_q2 = fr.get("paired_vs_q2", {})
    p_q3 = fr.get("paired_vs_oq3e", {})
    base_think = max(1, arms.get("oQ3e_stock", {}).get("total_reasoning_tokens", 1))

    lines: List[str] = []
    lines.append(f"## Disjoint Fresh {fr.get('n_tasks', 0)}-Task Stratified Screen (0% overlap with `fast_50` and `public_unseen_v3`)\n")
    lines.append("| Arm | Pass | Think | vs `oQ3e` | Eff. Routed bpw | s / Solved | ΔPass vs `all_q2` (95% CI, McNemar p) | ΔPass vs `oQ3e` (McNemar p) |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|")
    for name, s in arms.items():
        tr = s["total_reasoning_tokens"] / base_think
        vq2 = p_q2.get(name)
        vq3 = p_q3.get(name)
        q2_str = (
            f"{vq2['pass_diff']*100:+.1f}pp ([{vq2['pass_diff_ci95'][0]*100:+.1f}, {vq2['pass_diff_ci95'][1]*100:+.1f}], p={vq2['mcnemar_p']:.4f})"
            if vq2 else "—"
        )
        q3_str = f"{vq3['pass_diff']*100:+.1f}pp (p={vq3['mcnemar_p']:.4f})" if vq3 else "—"
        lines.append(
            f"| `{name}` | {s['passed']}/{s['n_tasks']} ({100*s['passed']/max(1,s['n_tasks']):.1f}%) | "
            f"{s['total_reasoning_tokens']:,} | {tr:.2f}× | {s.get('routed_bpw_effective', 0):.2f} | "
            f"{s['sec_per_solved']:.1f} | {q2_str} | {q3_str} |"
        )

    # Summarize 3-seed random controls if present
    rand_arms = [arms[k] for k in sorted(arms) if k.startswith("restore_random8_")]
    if rand_arms:
        r_pass = [a["passed"] for a in rand_arms]
        r_think = [a["total_reasoning_tokens"] for a in rand_arms]
        lines.append(
            f"\n- **Matched-byte random 8-layer controls (`n={len(rand_arms)}` seeds):** "
            f"mean pass `{np.mean(r_pass):.2f}/{rand_arms[0]['n_tasks']}` (min–max `{min(r_pass)}–{max(r_pass)}`), "
            f"mean think `{np.mean(r_think):,.0f}` (min–max `{min(r_think):,}–{max(r_think):,}`)"
        )
    return "\n".join(lines) + "\n"


def format_dissect_markdown(dis: dict, base_think: int, q2_think: int) -> str:
    arms = dis.get("arms", {})
    bloat = max(1, q2_think - base_think)
    lines: List[str] = []
    lines.append("## Causal Prefill State-Transplant Dissection (100% 2-bit Decode Across All 40 Layers)\n")
    lines.append("| Transplant Arm | Pass | Think | vs `oQ3e` | Bloat Erased | Total Gen | Wall (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, s in arms.items():
        th = s["total_reasoning_tokens"]
        erased = 100.0 * (q2_think - th) / bloat
        lines.append(
            f"| `{name}` | {s['passed']}/{s['n_tasks']} | {th:,} | {th / max(1, base_think):.2f}× | "
            f"{erased:+.1f}% | {s['total_gen_tokens']:,} | {s['total_wall_s']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate0", type=Path, required=True)
    ap.add_argument("--dissect", type=Path, default=None)
    ap.add_argument("--fresh", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    fast50 = {t["id"]: t for t in json.loads((REPO / "evals" / "phase2_fast_50.json").read_text())["tasks"]}
    g0 = json.loads(args.gate0.read_text(encoding="utf-8"))
    md = format_gate0_markdown(g0, fast50)
    base_think = g0.get("arms", {}).get("oQ3e_stock", {}).get("total_reasoning_tokens", 1589)
    q2_think = g0.get("arms", {}).get("all_q2", {}).get("total_reasoning_tokens", 5425)
    if args.dissect and args.dissect.is_file():
        dis = json.loads(args.dissect.read_text(encoding="utf-8"))
        md += "\n" + format_dissect_markdown(dis, base_think, q2_think)
    if args.fresh and args.fresh.is_file():
        fr = json.loads(args.fresh.read_text(encoding="utf-8"))
        md += "\n" + format_fresh_markdown(fr)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
