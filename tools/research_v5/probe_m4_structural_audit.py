#!/usr/bin/env python3
"""Exact Qwen4 BPE structural-output elimination audit on real release_240 completions.

Separates prefill wall_s from decode wall_s (using logged completion_tokens / decode_tok_s)
and counts exact Qwen4 248,320-vocab BPE tokens for visible boilerplate vs semantic values
across tool_calling, longctx_extract, structured_reasoning, and code_trace.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from qwen4_chat_helper import load_encoding  # noqa: E402

CATS = ("tool_calling", "longctx_extract", "structured_reasoning", "code_trace")
DEFAULT_COMPLETIONS = ROOT / "results/v4_grad_release_240.jsonl"
DEFAULT_OUT = ROOT / "results/v5_probe_m4_structural_audit.json"


def split_think(text: str) -> tuple[str, str]:
    text = text or ""
    if "</think>" in text:
        think_part, visible = text.rsplit("</think>", 1)
        return think_part + "</think>", visible
    return "", text


def extract_json_values(obj, out: list[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            extract_json_values(v, out)
    elif isinstance(obj, list):
        for item in obj:
            extract_json_values(item, out)
    elif isinstance(obj, str):
        out.append(obj)
    elif obj is None:
        out.append("null")
    elif isinstance(obj, bool):
        out.append("true" if obj else "false")
    else:
        out.append(str(obj))


def reconstruct_qwen4_tool_xml(tool_calls: list[dict]) -> tuple[str, list[str]]:
    """Reconstruct native Qwen4 tool-call XML emitted by the model and extract semantic values."""
    chunks = []
    sem_vals: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name", ""))
        raw_args = fn.get("arguments", "{}")
        if name:
            sem_vals.append(name)
        try:
            args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            args_obj = {}
        lines = ["<tool_call>", f"<function={name}>"]
        if isinstance(args_obj, dict):
            for k, v in args_obj.items():
                val_s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                lines.append(f"<parameter={k}>\n{val_s}\n</parameter>")
                extract_json_values(v, sem_vals)
        lines.append("</function>")
        lines.append("</tool_call>")
        chunks.append("\n".join(lines))
    return "\n".join(chunks), sem_vals


def audit_visible(category: str, visible: str, tok_fn) -> dict:
    v_str = visible.strip()
    total_vis = len(tok_fn(visible))
    if not v_str:
        return {"parsed": False, "visible_bpe": total_vis, "semantic_bpe": total_vis, "boilerplate_bpe": 0}

    # Case 0: release_240 logged OpenAI tool_calls format: "TOOL_CALLS: [...]"
    if v_str.startswith("TOOL_CALLS:"):
        raw = v_str[len("TOOL_CALLS:"):].strip()
        try:
            calls = json.loads(raw)
            if isinstance(calls, list) and calls:
                native_xml, sem_vals = reconstruct_qwen4_tool_xml(calls)
                vis_bpe = len(tok_fn(native_xml))
                sem_bpe = min(vis_bpe, sum(len(tok_fn(x)) for x in sem_vals if x))
                return {
                    "parsed": True,
                    "kind": "qwen4_tool_xml_reconstructed",
                    "visible_bpe": vis_bpe,
                    "semantic_bpe": sem_bpe,
                    "boilerplate_bpe": max(0, vis_bpe - sem_bpe),
                }
        except Exception:
            pass

    # Case 1: raw <tool_call>{...}</tool_call>
    tc_matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", v_str, flags=re.S)
    if tc_matches:
        vals: list[str] = []
        ok = True
        for m in tc_matches:
            try:
                extract_json_values(json.loads(m), vals)
            except Exception:
                ok = False
                break
        if ok:
            rem = re.sub(r"<tool_call>\s*\{.*?\}\s*</tool_call>", "", v_str, flags=re.S).strip()
            sem_bpe = min(total_vis, sum(len(tok_fn(x)) for x in vals if x) + (len(tok_fn(rem)) if rem else 0))
            return {
                "parsed": True,
                "kind": "tool_call_xml_json",
                "visible_bpe": total_vis,
                "semantic_bpe": sem_bpe,
                "boilerplate_bpe": max(0, total_vis - sem_bpe),
            }

    # Case 2: JSON (raw or fenced)
    json_candidate = v_str
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", v_str, flags=re.S | re.I)
    prefix_suffix = ""
    if fenced:
        json_candidate = fenced[-1].strip()
        prefix_suffix = re.sub(r"```(?:json)?\s*\n.*?```", "", v_str, flags=re.S | re.I).strip()
    try:
        obj = json.loads(json_candidate)
        if isinstance(obj, (dict, list)):
            vals = []
            extract_json_values(obj, vals)
            sem_bpe = min(total_vis, sum(len(tok_fn(x)) for x in vals if x) + (len(tok_fn(prefix_suffix)) if prefix_suffix else 0))
            return {
                "parsed": True,
                "kind": "json_fenced" if fenced else "json_raw",
                "visible_bpe": total_vis,
                "semantic_bpe": sem_bpe,
                "boilerplate_bpe": max(0, total_vis - sem_bpe),
            }
    except Exception:
        pass

    return {"parsed": False, "kind": "unparsed", "visible_bpe": total_vis, "semantic_bpe": total_vis, "boilerplate_bpe": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact Qwen4 BPE structural output audit")
    ap.add_argument("--completions", type=Path, default=DEFAULT_COMPLETIONS)
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("QWEN4_MODEL_DIR", "")))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    if not args.model_dir or not (args.model_dir / "tiktoken.model").is_file():
        raise SystemExit("Pass --model-dir (or set QWEN4_MODEL_DIR) containing tiktoken.model")

    fast_tok, _ = load_encoding(args.model_dir)
    tok_fn = lambda s: fast_tok.tokenize_segment(s, allow_special=True)

    rows = []
    for line in args.completions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("event") == "case" and o.get("category") in CATS:
            rows.append(o)

    by_cat = {
        c: {
            "n": 0,
            "parsed_structured": 0,
            "visible_bpe": 0,
            "semantic_bpe": 0,
            "boilerplate_bpe": 0,
            "logged_reasoning_tokens": 0,
            "logged_completion_tokens": 0,
            "total_wall_s": 0.0,
            "est_decode_wall_s": 0.0,
            "est_prefill_wall_s": 0.0,
            "upper_bound_decode_wall_s_saved": 0.0,
            "mtp_accept_sum": 0.0,
            "mtp_accept_n": 0,
        }
        for c in CATS
    }

    for r in rows:
        c = r["category"]
        d = by_cat[c]
        d["n"] += 1
        _, visible = split_think(r.get("response", ""))
        res = audit_visible(c, visible, tok_fn)
        if res["parsed"]:
            d["parsed_structured"] += 1
        d["visible_bpe"] += res["visible_bpe"]
        d["semantic_bpe"] += res["semantic_bpe"]
        d["boilerplate_bpe"] += res["boilerplate_bpe"]
        comp = int(r.get("completion_tokens", 0) or 0)
        reas = int(r.get("reasoning_tokens", 0) or 0)
        wall = float(r.get("wall_s", 0.0) or 0.0)
        dec_tps = float(r.get("decode_tok_s", 0.0) or 0.0)
        d["logged_reasoning_tokens"] += reas
        d["logged_completion_tokens"] += comp
        d["total_wall_s"] += wall
        if dec_tps > 0 and comp > 0:
            dec_w = min(wall, comp / dec_tps)
            d["est_decode_wall_s"] += dec_w
            d["est_prefill_wall_s"] += max(0.0, wall - dec_w)
            # Upper bound: assumes boilerplate tokens cost average decode_tok_s (in reality
            # boilerplate has higher DFlash2 acceptance, so true wall savings is even smaller!)
            saved_toks = min(res["boilerplate_bpe"], comp)
            d["upper_bound_decode_wall_s_saved"] += saved_toks / dec_tps
        if r.get("mtp_accept") is not None:
            d["mtp_accept_sum"] += float(r["mtp_accept"])
            d["mtp_accept_n"] += 1

    for d in by_cat.values():
        v = d["visible_bpe"]
        b = d["boilerplate_bpe"]
        t = d["logged_completion_tokens"] or (v + d["logged_reasoning_tokens"])
        w = d["total_wall_s"]
        dw = d["est_decode_wall_s"]
        sw = d["upper_bound_decode_wall_s_saved"]
        d["total_wall_s"] = round(w, 3)
        d["est_decode_wall_s"] = round(dw, 3)
        d["est_prefill_wall_s"] = round(d["est_prefill_wall_s"], 3)
        d["upper_bound_decode_wall_s_saved"] = round(sw, 3)
        d["visible_removable_pct"] = round(100.0 * b / v, 2) if v else 0.0
        d["total_toks_removable_pct"] = round(100.0 * b / t, 2) if t else 0.0
        d["upper_bound_decode_wall_savings_pct"] = round(100.0 * sw / dw, 2) if dw else 0.0
        d["upper_bound_e2e_wall_savings_pct"] = round(100.0 * sw / w, 2) if w else 0.0
        d["mean_mtp_accept"] = round(d["mtp_accept_sum"] / d["mtp_accept_n"], 4) if d["mtp_accept_n"] else None
        del d["mtp_accept_sum"], d["mtp_accept_n"]

    all_v = sum(d["visible_bpe"] for d in by_cat.values())
    all_b = sum(d["boilerplate_bpe"] for d in by_cat.values())
    all_t = sum(d["logged_completion_tokens"] for d in by_cat.values())
    all_w = sum(d["total_wall_s"] for d in by_cat.values())
    all_dw = sum(d["est_decode_wall_s"] for d in by_cat.values())
    all_sw = sum(d["upper_bound_decode_wall_s_saved"] for d in by_cat.values())

    vis_pct = 100.0 * all_b / all_v if all_v else 0.0
    tot_pct = 100.0 * all_b / all_t if all_t else 0.0
    dec_wall_pct = 100.0 * all_sw / all_dw if all_dw else 0.0
    e2e_wall_pct = 100.0 * all_sw / all_w if all_w else 0.0

    # Strict kill gate: >=10% E2E wall savings across structured slice OR >=15% on tool_calling/structured_reasoning
    tc_e2e = by_cat["tool_calling"]["upper_bound_e2e_wall_savings_pct"]
    sr_e2e = by_cat["structured_reasoning"]["upper_bound_e2e_wall_savings_pct"]
    verdict = "GO" if (e2e_wall_pct >= 10.0 or tc_e2e >= 15.0 or sr_e2e >= 15.0) else "KILL"

    out = {
        "methodology": "Exact Qwen4 248,320-vocab BPE tokenization (tiktoken.model) on actual v4_grad_release_240 completions. Separates prefill vs decode wall_s via completion_tokens / decode_tok_s. Upper-bound decode wall savings divides boilerplate BPE tokens by per-task decode_tok_s (strictly an upper bound because DFlash2 already accepts boilerplate at >90% rate).",
        "source_file": str(args.completions.relative_to(ROOT)),
        "categories": by_cat,
        "summary": {
            "n_cases": len(rows),
            "parsed_structured": sum(d["parsed_structured"] for d in by_cat.values()),
            "visible_bpe": all_v,
            "boilerplate_bpe": all_b,
            "logged_completion_tokens": all_t,
            "visible_removable_pct": round(vis_pct, 2),
            "total_toks_removable_pct": round(tot_pct, 2),
            "total_wall_s": round(all_w, 3),
            "est_decode_wall_s": round(all_dw, 3),
            "upper_bound_decode_wall_s_saved": round(all_sw, 3),
            "upper_bound_decode_wall_savings_pct": round(dec_wall_pct, 2),
            "upper_bound_e2e_wall_savings_pct": round(e2e_wall_pct, 2),
        },
        "verdict": verdict,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], indent=2))
    print("verdict:", verdict)
    for c in CATS:
        d = by_cat[c]
        print(
            f"  {c:22s}: parsed={d['parsed_structured']}/{d['n']} "
            f"vis={d['visible_removable_pct']:5.1f}% tot={d['total_toks_removable_pct']:5.1f}% "
            f"dec_saved={d['upper_bound_decode_wall_s_saved']:5.1f}s/{d['est_decode_wall_s']:5.1f}s ({d['upper_bound_decode_wall_savings_pct']:4.1f}%) "
            f"e2e={d['upper_bound_e2e_wall_savings_pct']:4.1f}% mtp_acc={d['mean_mtp_accept']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
