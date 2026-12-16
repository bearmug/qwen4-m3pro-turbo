#!/usr/bin/env python3
"""Collect counterfactual reasoning traces and evaluate cross-fitted stopping policies."""
import argparse
import collections
import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))
from run_public_unseen_v3 import grade_task, stream_chat  # noqa: E402

KS = [256, 512, 1024, 1536, 2048, 3072]

def load_jsonl(p):
    if not p.exists(): return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def collect(a):
    suite = json.loads(a.suite.read_text())
    tasks = [t for t in suite["tasks"] if t.get("split") == a.split]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    pa = a.out_dir / "phase_a_res1024_val60.jsonl"
    pb = a.out_dir / "phase_b_forks_val60.jsonl"
    done = {r["id"] for r in load_jsonl(pa)} if a.resume else set()
    for i, t in enumerate(tasks, 1):
        if t["id"] in done: continue
        payload = dict(model=a.model, messages=t["messages"], max_tokens=t["max_tokens"], temperature=0.0,
                       reasoning_effort="high", think_budget_reserve=1024, stream=True,
                       stream_options={"include_usage": True})
        r = stream_chat(a.url, payload, timeout=360)
        passed, reason = grade_task(t, r["content"], r["finish_reason"] or "unknown") if not r["error"] else (False, r["error"])
        usage = r["usage"] or {}; details = usage.get("completion_tokens_details") or {}
        row = dict(id=t["id"], category=t["category"], pass_=passed, pass_status=passed, reason=reason,
                   finish_reason=r["finish_reason"], reasoning_content=r["reasoning"], content=r["content"],
                   reasoning_tokens=details.get("reasoning_tokens", 0) or 0,
                   completion_tokens=usage.get("completion_tokens", 0), think_budget_forced=usage.get("think_budget_forced"), wall_s=r["wall_s"])
        row["pass"] = passed
        append(pa, row)
        print(f"[A {i}/{len(tasks)}] {t['id']} pass={passed}", flush=True)
    baselines = {r["id"]: r for r in load_jsonl(pa)}
    forks_done = {(x["id"], x["k"]) for x in load_jsonl(pb)} if a.resume else set()
    for i, t in enumerate(tasks, 1):
        base = baselines.get(t["id"])
        if not base or base["reasoning_tokens"] <= 384: continue
        for k in KS:
            if k >= base["reasoning_tokens"] or (t["id"], k) in forks_done: continue
            payload = dict(model=a.model, messages=t["messages"], max_tokens=t["max_tokens"], temperature=0.0,
                           reasoning_effort="high", think_budget_reserve=1024, max_thinking_tokens=k,
                           stream=True, stream_options={"include_usage": True})
            r = stream_chat(a.url, payload, timeout=360)
            passed, reason = grade_task(t, r["content"], r["finish_reason"] or "unknown") if not r["error"] else (False, r["error"])
            usage = r["usage"] or {}; d = usage.get("completion_tokens_details") or {}
            append(pb, dict(id=t["id"], k=k, pass_=passed, **{"pass": passed}, reason=reason,
                            finish_reason=r["finish_reason"], reasoning_tokens=d.get("reasoning_tokens", 0) or 0,
                            completion_tokens=usage.get("completion_tokens", 0), content=r["content"], wall_s=r["wall_s"]))
            print(f"[task/{len(tasks)} k={k}] {i}/{len(tasks)} {t['id']} pass={passed}", flush=True)

def feats(text, tokens, k):
    s = text[:int(len(text)*min(1, k/max(tokens, 1)))]
    tail = s[-512:]; words = re.findall(r"\w+", tail.lower()); grams = [tuple(words[i:i+6]) for i in range(max(0,len(words)-5))]
    counts = collections.Counter(grams)
    cycle = sum(v-1 for v in counts.values()) / max(1,len(grams))
    markers = sum(len(re.findall(x, tail, re.I)) for x in [r"\bWait\b",r"\bActually\b",r"\bHold on\b",r"Let me re-check",r"\bHmm\b"])
    candidates = len(re.findall(r"\\boxed\{|final answer|\breturn\s|\bdef\s", s, re.I))
    return [k, len(text)/max(1,tokens), cycle, markers/max(1,len(tail)), candidates, min(5,int(math.log2(max(1,k)//256+1)))]

def analyze(a):
    pa=load_jsonl(a.out_dir/"phase_a_res1024_val60.jsonl"); pb=load_jsonl(a.out_dir/"phase_b_forks_val60.jsonl")
    forks={(r["id"],r["k"]):r for r in pb}; base={r["id"]:r for r in pa}; ks=KS+["reserve_1024"]
    curves={}
    for k in ks:
        rows=[(r, (r if (k=="reserve_1024" or r.get("reasoning_tokens",0)<=k) else forks.get((r["id"],k)))) for r in pa]
        rows=[x for x in rows if x[1] is not None]
        curves[str(k)]={"n":len(rows),"passed":sum(int((v or {}).get("pass",False)) for _,v in rows),
                        "accuracy":sum(int((v or {}).get("pass",False)) for _,v in rows)/max(1,len(rows)),
                        "thinking_tokens":sum((v or {}).get("reasoning_tokens",0) for _,v in rows)}
    y=[]; X=[]
    for r in pa:
        n=r.get("reasoning_tokens",0)
        for k in KS:
            v=forks.get((r["id"],k))
            if v and n>k:
                X.append(feats(r.get("reasoning_content",""),n,k)); y.append(int(r["pass"] and not v["pass"]))
    cv=[]
    try:
        import numpy as np
        from sklearn.model_selection import StratifiedKFold
        from sklearn.linear_model import LogisticRegression
        Xn=np.asarray(X); yn=np.asarray(y); pred=np.zeros(len(y))
        splitter=StratifiedKFold(5,shuffle=True,random_state=42)
        for tr,te in splitter.split(Xn,yn):
            model=LogisticRegression(class_weight="balanced",max_iter=1000).fit(Xn[tr],yn[tr]); pred[te]=model.predict_proba(Xn[te])[:,1]
        cv=[{"threshold":float(t),"accuracy":float(np.mean((pred<t)==yn)),"n":len(yn)} for t in np.linspace(0,1,21)]
    except (ImportError, ValueError): pass
    result={"curves":curves,"negative_value_cases":{str(k):sum(1 for r in pa if (v:=forks.get((r["id"],k))) and v["pass"] and not r["pass"]) for k in KS},
            "zero_value_redundant_tokens":sum(max(0,r.get("reasoning_tokens",0)-min((k for k in KS if (v:=forks.get((r["id"],k))) and v["pass"]),default=r.get("reasoning_tokens",0))) for r in pa if r["pass"]),
            "cross_fitted_threshold_sweep":cv,"feature_rows":len(X)}
    (a.out_dir/"cvot_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print("| K | Accuracy | Thinking tokens |\n|---|---:|---:|")
    for k,v in curves.items(): print(f"| {k} | {v['accuracy']:.3f} | {v['thinking_tokens']} |")
    print("\nSummary:", a.out_dir/"cvot_summary.json")

def main():
    p=argparse.ArgumentParser(); mode=p.add_mutually_exclusive_group(required=True); mode.add_argument("--collect",action="store_true"); mode.add_argument("--analyze",action="store_true")
    p.add_argument("--url",default="http://127.0.0.1:8000"); p.add_argument("--suite",type=Path,default=Path("evals/dev_hard_200.json")); p.add_argument("--split",default="val"); p.add_argument("--out-dir",type=Path,default=Path("results/v4_exp1_cvot")); p.add_argument("--resume",action="store_true"); p.add_argument("--model",default="qwen4-35b-a3b-turbo")
    a=p.parse_args(); collect(a) if a.collect else analyze(a)
if __name__=="__main__": main()
