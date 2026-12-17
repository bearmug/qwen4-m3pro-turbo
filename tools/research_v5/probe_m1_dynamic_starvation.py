#!/usr/bin/env python3
"""0-CU Online Dynamic <think> Starvation / Loop-Collapse Detector Probe (Refined M1).

Fits strictly on disjoint train rollouts (artifacts/v41_onpolicy_rollouts/raw_rollouts.jsonl,
n=280, 101 long traces >=1000 think toks) and evaluates zero-tuning out-of-sample on
disjoint val60 (results/v4_exp1_cvot/phase_a_res1024_val60.jsonl, n=60).

Zero contact with evals/public_unseen_v3.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from qwen4_chat_helper import load_encoding  # noqa: E402

BACKTRACK_RE = re.compile(
    r"\b(wait|actually|hold on|hmm|oops|let me re-?check|let me double[- ]?check|no,\s*wait|that's wrong|doesn't work|stuck)\b",
    re.I,
)
CHECKPOINTS = (512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584)


def token_features_at(toks: list[int], text_prefix: str) -> dict:
    n = len(toks)
    tail = toks[max(0, n - 512):n]
    m = len(tail)

    # 1. Exact repeated 8-grams and 16-grams across prefix
    def rep_rate(seq: list[int], k: int) -> float:
        if len(seq) < k + 1:
            return 0.0
        seen = set()
        reps = 0
        total = len(seq) - k + 1
        for i in range(total):
            g = tuple(seq[i:i + k])
            if g in seen:
                reps += 1
            else:
                seen.add(g)
        return reps / total

    # 2. Tail 8-grams already seen earlier in prefix (excluding immediate 32-tok overlap)
    earlier = set()
    end_early = max(0, n - 512)
    for i in range(max(0, end_early - 7)):
        earlier.add(tuple(toks[i:i + 8]))
    tail_seen_earlier = 0
    tail_total_8 = max(0, m - 7)
    for i in range(tail_total_8):
        if tuple(tail[i:i + 8]) in earlier:
            tail_seen_earlier += 1
    tail_prior_rep8 = (tail_seen_earlier / tail_total_8) if tail_total_8 else 0.0

    # 3. Unique 4-gram ratio in last 512 tokens (low = repetitive loop)
    if m >= 4:
        g4 = [tuple(tail[i:i + 4]) for i in range(m - 3)]
        uniq4_tail = len(set(g4)) / len(g4)
    else:
        uniq4_tail = 1.0

    # 4. Tail zlib compressibility (low = repetitive/collapsed entropy)
    tail_txt = text_prefix[-2400:]
    raw_b = tail_txt.encode("utf-8", errors="ignore")
    zlib_ratio = (len(zlib.compress(raw_b, level=6)) / len(raw_b)) if len(raw_b) >= 64 else 1.0

    # 5. Backtrack phrase rate per 1000 chars in tail
    bt_tail = len(BACKTRACK_RE.findall(tail_txt)) / max(0.5, len(tail_txt) / 1000.0)
    bt_all = len(BACKTRACK_RE.findall(text_prefix)) / max(0.5, len(text_prefix) / 1000.0)

    # 6. Longest repeated 12-gram frequency (max occurrence count of any 12-gram)
    max_g12 = 1
    if n >= 12:
        counts = {}
        for i in range(n - 11):
            g = tuple(toks[i:i + 12])
            c = counts.get(g, 0) + 1
            counts[g] = c
            if c > max_g12:
                max_g12 = c

    return {
        "rep8_all": rep_rate(toks, 8),
        "rep16_all": rep_rate(toks, 16),
        "tail_prior_rep8": tail_prior_rep8,
        "uniq4_tail": uniq4_tail,
        "zlib_ratio_tail": zlib_ratio,
        "bt_tail_per_1kch": bt_tail,
        "bt_all_per_1kch": bt_all,
        "max_g12_count": float(max_g12),
    }


def auroc(scores: list[float], labels: list[int]) -> float:
    """AUROC where label=1 means FAIL (target to stop), higher score = more likely FAIL."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def load_train(path: Path, tok_fn) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        msg = (r.get("choices") or [{}])[0].get("message") or {}
        fr = (r.get("choices") or [{}])[0].get("finish_reason")
        rc = msg.get("reasoning_content") or ""
        usage = r.get("usage") or {}
        rt = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
        comp = int(usage.get("completion_tokens", 0) or 0)
        dec_tps = float(usage.get("generation_tokens_per_second", 70.0) or 70.0)
        ttft = float(usage.get("time_to_first_token", 0.0) or 0.0)
        per_task_wall = ttft + (comp / dec_tps if comp > 0 and dec_tps > 0 else 0.0)
        toks = tok_fn(rc) if rc else []
        out.append({
            "id": f"{r.get('task_id')}_s{r.get('sample', 0)}",
            "task_id": r.get("task_id"),
            "category": r.get("category", "unknown"),
            "passed": bool(r.get("passed")),
            "finish_reason": fr,
            "reasoning_tokens": int(rt or len(toks)),
            "elapsed_s": per_task_wall,
            "dec_tps": dec_tps,
            "reasoning_text": rc,
            "think_toks": toks,
        })
    return out


def load_val60(path: Path, tok_fn) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rc = r.get("reasoning_content") or ""
        rt = int(r.get("reasoning_tokens", 0) or 0)
        toks = tok_fn(rc) if rc else []
        wall = float(r.get("wall_s", 0.0) or 0.0)
        comp = int(r.get("completion_tokens", 0) or 0)
        out.append({
            "id": r["id"],
            "task_id": r["id"],
            "category": r.get("category", "unknown"),
            "passed": bool(r.get("pass", r.get("pass_status", False))),
            "finish_reason": r.get("finish_reason"),
            "reasoning_tokens": rt or len(toks),
            "elapsed_s": wall,
            "dec_tps": (comp / wall) if wall > 0 and comp > 0 else 70.0,
            "reasoning_text": rc,
            "think_toks": toks,
        })
    return out


def build_feature_table(records: list[dict], dec_fn) -> list[dict]:
    enriched = []
    for r in records:
        toks = r["think_toks"]
        feats = {}
        for cp in CHECKPOINTS:
            if len(toks) >= cp:
                # Approximate character prefix proportionally or decode exact prefix
                prefix_txt = dec_fn(toks[:cp])
                feats[cp] = token_features_at(toks[:cp], prefix_txt)
        enriched.append({**r, "feats": feats})
    return enriched


def simulate_rule(records: list[dict], rule_fn, min_cp: int, cats: set[str] | None = None):
    """Evaluate online stopping rule: stops at earliest checkpoint >= min_cp where rule_fn(f) is True.

    Conservative accounting:
      - If a PASSING trace triggers early stop -> counted as FALSE POSITIVE (potential loss!).
      - If a FAILING trace triggers early stop at checkpoint cp -> saves (reasoning_tokens - cp) tokens
        and (reasoning_tokens - cp) / dec_tps seconds (note: actual answer might even rescue it!).
    """
    fp_pass = 0
    tp_fail = 0
    long_pass_exposed = 0
    long_fail_exposed = 0
    saved_toks = 0
    saved_s = 0.0
    total_wall = sum(r["elapsed_s"] for r in records)
    total_think = sum(r["reasoning_tokens"] for r in records)
    fp_ids = []
    tp_ids = []

    for r in records:
        if cats is not None and r["category"] not in cats:
            continue
        if len(r["think_toks"]) < min_cp:
            continue
        if r["passed"]:
            long_pass_exposed += 1
        else:
            long_fail_exposed += 1
        trigger_cp = None
        for cp in CHECKPOINTS:
            if cp < min_cp or cp not in r["feats"]:
                continue
            if rule_fn(r["feats"][cp], cp):
                trigger_cp = cp
                break
        if trigger_cp is not None:
            if r["passed"]:
                fp_pass += 1
                fp_ids.append((r["id"], r["category"], trigger_cp, r["reasoning_tokens"]))
            else:
                tp_fail += 1
                tp_ids.append((r["id"], r["category"], trigger_cp, r["reasoning_tokens"]))
                st = max(0, r["reasoning_tokens"] - trigger_cp)
                saved_toks += st
                saved_s += st / max(10.0, r["dec_tps"])

    return {
        "min_cp": min_cp,
        "long_pass_exposed": long_pass_exposed,
        "long_fail_exposed": long_fail_exposed,
        "tp_fail_stopped": tp_fail,
        "fp_pass_hit": fp_pass,
        "fail_recall_pct": round(100.0 * tp_fail / long_fail_exposed, 1) if long_fail_exposed else 0.0,
        "pass_fpr_pct": round(100.0 * fp_pass / long_pass_exposed, 1) if long_pass_exposed else 0.0,
        "saved_think_toks": int(saved_toks),
        "saved_think_pct": round(100.0 * saved_toks / total_think, 2) if total_think else 0.0,
        "est_saved_s": round(saved_s, 1),
        "est_wall_savings_pct": round(100.0 * saved_s / total_wall, 2) if total_wall else 0.0,
        "fp_ids": fp_ids[:10],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("QWEN4_MODEL_DIR", "")))
    ap.add_argument("--out", type=Path, default=ROOT / "results/v5_probe_m1_dynamic_starvation.json")
    args = ap.parse_args()
    if not args.model_dir or not (args.model_dir / "tiktoken.model").is_file():
        raise SystemExit("Set QWEN4_MODEL_DIR or pass --model-dir")

    fast_tok, _ = load_encoding(args.model_dir)
    tok_fn = lambda s: fast_tok.tokenize_segment(s, allow_special=False)
    dec_fn = lambda ids: fast_tok._enc.decode(ids)

    train_raw = load_train(ROOT / "artifacts/v41_onpolicy_rollouts/raw_rollouts.jsonl", tok_fn)
    val_raw = load_val60(ROOT / "results/v4_exp1_cvot/phase_a_res1024_val60.jsonl", tok_fn)
    train = build_feature_table(train_raw, dec_fn)
    val = build_feature_table(val_raw, dec_fn)

    # 1. Per-feature AUROC on train at checkpoint cp=1024 and cp=1536
    feature_names = [
        ("rep8_all", 1),
        ("rep16_all", 1),
        ("tail_prior_rep8", 1),
        ("uniq4_tail", -1),       # lower unique 4-gram ratio -> more repetitive -> FAIL
        ("zlib_ratio_tail", -1),  # lower zlib ratio -> collapsed entropy -> FAIL
        ("bt_tail_per_1kch", 1),
        ("bt_all_per_1kch", 1),
        ("max_g12_count", 1),
    ]
    auroc_table = {}
    for cp in (1024, 1536, 2048):
        sub = [r for r in train if cp in r["feats"]]
        labels = [0 if r["passed"] else 1 for r in sub]
        if sum(labels) == 0 or sum(labels) == len(labels):
            continue
        auroc_table[str(cp)] = {
            "n_fail": sum(labels),
            "n_pass": len(labels) - sum(labels),
            "features": {},
        }
        for fname, sign in feature_names:
            sc = [sign * r["feats"][cp][fname] for r in sub]
            pf = [r["feats"][cp][fname] for r in sub if not r["passed"]]
            pp = [r["feats"][cp][fname] for r in sub if r["passed"]]
            auroc_table[str(cp)]["features"][fname] = {
                "auroc": round(auroc(sc, labels), 4),
                "fail_med": round(float(np.median(pf)), 4),
                "pass_med": round(float(np.median(pp)), 4),
                "pass_worst": round(float(max(pp) if sign > 0 else min(pp)), 4),
            }

    # 2. Sweep clean, zero-parameter / interpretable online rules on TRAIN, then evaluate on VAL60
    candidate_rules = [
        ("loop_rep16_ge_0.08", 1024, None, lambda f, cp: f["rep16_all"] >= 0.08),
        ("loop_rep16_ge_0.05", 1024, None, lambda f, cp: f["rep16_all"] >= 0.05),
        ("loop_rep8_ge_0.15", 1024, None, lambda f, cp: f["rep8_all"] >= 0.15),
        ("loop_rep8_ge_0.12", 1024, None, lambda f, cp: f["rep8_all"] >= 0.12),
        ("loop_tail_rep8_ge_0.10", 1024, None, lambda f, cp: f["tail_prior_rep8"] >= 0.10),
        ("loop_uniq4_le_0.65", 1024, None, lambda f, cp: f["uniq4_tail"] <= 0.65),
        ("loop_uniq4_le_0.75", 1024, None, lambda f, cp: f["uniq4_tail"] <= 0.75),
        ("loop_zlib_le_0.30", 1024, None, lambda f, cp: f["zlib_ratio_tail"] <= 0.30),
        ("loop_zlib_le_0.35", 1024, None, lambda f, cp: f["zlib_ratio_tail"] <= 0.35),
        ("loop_maxg12_ge_4", 1024, None, lambda f, cp: f["max_g12_count"] >= 4),
        ("loop_maxg12_ge_3", 1024, None, lambda f, cp: f["max_g12_count"] >= 3),
        ("combo_loop_strict", 1024, None, lambda f, cp: (f["rep16_all"] >= 0.04 or f["uniq4_tail"] <= 0.68 or f["max_g12_count"] >= 4)),
        ("combo_loop_med", 1024, None, lambda f, cp: (f["rep16_all"] >= 0.025 or f["uniq4_tail"] <= 0.75 or f["zlib_ratio_tail"] <= 0.33 or f["max_g12_count"] >= 3)),
        ("combo_loop_1536", 1536, None, lambda f, cp: (f["rep16_all"] >= 0.025 or f["uniq4_tail"] <= 0.75 or f["zlib_ratio_tail"] <= 0.33 or f["max_g12_count"] >= 3)),
        ("code_only_loop_tok_only", 1024, {"humaneval_plus", "livecodebench", "code_trace"}, lambda f, cp: (f["rep16_all"] >= 0.02 or f["uniq4_tail"] <= 0.78 or f["max_g12_count"] >= 3)),
        ("code_only_g12_ge_3", 1024, {"humaneval_plus", "livecodebench", "code_trace"}, lambda f, cp: f["max_g12_count"] >= 3),
        ("code_only_static_1536", 1536, {"humaneval_plus", "livecodebench", "code_trace"}, lambda f, cp: True),
        ("code_only_static_2048", 2048, {"humaneval_plus", "livecodebench", "code_trace"}, lambda f, cp: True),
    ]

    rule_results = []
    for name, min_cp, cats, fn in candidate_rules:
        tr = simulate_rule(train, fn, min_cp, cats)
        va = simulate_rule(val, fn, min_cp, cats)
        rule_results.append({"name": name, "cats": sorted(cats) if cats else "all", "train": tr, "val60": va})

    out = {
        "train_source": "artifacts/v41_onpolicy_rollouts/raw_rollouts.jsonl",
        "val_source": "results/v4_exp1_cvot/phase_a_res1024_val60.jsonl",
        "train_n": len(train),
        "val_n": len(val),
        "auroc_by_checkpoint": auroc_table,
        "rules": rule_results,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("=== TRAIN AUROC AT CHECKPOINTS ===")
    for cp, block in auroc_table.items():
        print(f"\nCheckpoint t={cp} (fail={block['n_fail']}, pass={block['n_pass']}):")
        for fn, m in sorted(block["features"].items(), key=lambda kv: -kv[1]["auroc"]):
            print(f"  {fn:18s} AUROC={m['auroc']:.3f}  fail_med={m['fail_med']:.4f}  pass_med={m['pass_med']:.4f}  pass_worst={m['pass_worst']:.4f}")

    print("\n=== ONLINE RULE COMPARISON (TRAIN -> HELD-OUT VAL60) ===")
    for rr in rule_results:
        tr, va = rr["train"], rr["val60"]
        print(
            f"{rr['name']:24s} | TR: TP={tr['tp_fail_stopped']:2d}/{tr['long_fail_exposed']:2d} FP={tr['fp_pass_hit']:2d}/{tr['long_pass_exposed']:2d} wall=-{tr['est_wall_savings_pct']:5.2f}% "
            f"| VAL: TP={va['tp_fail_stopped']:2d}/{va['long_fail_exposed']:2d} FP={va['fp_pass_hit']:2d}/{va['long_pass_exposed']:2d} wall=-{va['est_wall_savings_pct']:5.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
