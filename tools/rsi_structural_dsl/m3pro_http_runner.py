#!/usr/bin/env python3
"""Native Apple M3 Pro (OpenAI-compatible HTTP) runner for Campaign #5 continuation.

Implements the peer-reviewed (gpt-6.3-astra + grok-4.7, 2026-12-29) native M3 Pro protocols
against any local OpenAI-compatible server (`qwen4_engine`, `llama-server`, `oMLX`):
  1. `m3pro-grill`:  24-task non-LCB ISO+OOD Overfit Grill (paired greedy, matched runtime)
  2. `m3pro-ladder`: Stratified Medium (8 fresh) + Hard (8 untouched) gated budget ladder
                     `2048/4096 -> 4096/6144 -> 8192/10240` with automatic Astra+Grok gates,
                     0 MiB macOS swap abort guard, and cached candidate pools for 5B replay
  3. `m3pro-5b`:     Candidate-blind Double-Oracle replenishment (`retries=0` vs `retries=2`)
                     using schema-constrained, boundary-directed differential fuzzing
                     (`functional_fuzzer.py`) on functional tasks and adversarial probes on stdin.
"""
from __future__ import annotations

import json
from pathlib import Path
import platform
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import functional_fuzzer as FF


def stream_chat_completion(
    url: str,
    model_id: str,
    user_prompt: str,
    *,
    system_prompt: Optional[str] = None,
    max_tokens: int = 4096,
    think_cap: Optional[int] = None,
    think_budget_reserve: Optional[int] = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 101,
    timeout_s: float = 900.0,
) -> Dict[str, Any]:
    """Call OpenAI-compatible /v1/chat/completions with streaming for exact TTFT + reasoning telemetry."""
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": msgs,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "seed": int(seed),
        "stream": True,
    }
    if think_cap is not None and int(think_cap) > 0:
        payload["max_thinking_tokens"] = int(think_cap)
        reserve = (
            int(think_budget_reserve)
            if think_budget_reserve is not None
            else max(256, int(max_tokens) - int(think_cap))
        )
        payload["think_budget_reserve"] = reserve
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    finish_reason = "unknown"
    usage: Dict[str, Any] = {}
    n_content_chunks = 0
    n_reasoning_chunks = 0

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if "usage" in ev and isinstance(ev["usage"], dict):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                cc = delta.get("content") or ""
                if rc:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    reasoning_parts.append(rc)
                    n_reasoning_chunks += 1
                if cc:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    content_parts.append(cc)
                    n_content_chunks += 1

    t1 = time.perf_counter()
    wall_s = max(1e-6, t1 - t0)
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
    content_text = "".join(content_parts)
    reasoning_text = "".join(reasoning_parts)

    # Support both separate `reasoning_content` (llama-server/oMLX) and inline `<think>...</think>`
    if reasoning_text:
        full_text = f"<think>\n{reasoning_text}\n</think>\n{content_text}"
        closed_think = bool(content_text.strip())
    else:
        full_text = content_text
        if "<think>" in content_text and "</think>" in content_text:
            a = content_text.find("<think>") + len("<think>")
            b = content_text.find("</think>", a)
            reasoning_text = content_text[a:b]
            closed_think = True
        elif "<think>" in content_text:
            reasoning_text = content_text.split("<think>", 1)[1]
            closed_think = False
        else:
            closed_think = True

    comp_toks = int(usage.get("completion_tokens") or 0)
    if comp_toks <= 0:
        comp_toks = max(1, n_content_chunks + n_reasoning_chunks)
    if usage.get("completion_tokens_details", {}).get("reasoning_tokens") is not None:
        think_toks = int(usage["completion_tokens_details"]["reasoning_tokens"])
    elif n_reasoning_chunks > 0:
        think_toks = n_reasoning_chunks
    elif reasoning_text:
        think_toks = max(1, int(round(len(reasoning_text) / 3.8)))
    else:
        think_toks = 0

    return {
        "text": full_text,
        "content": content_text,
        "reasoning": reasoning_text,
        "n_gen": comp_toks,
        "reasoning_tokens": think_toks,
        "closed_think": closed_think,
        "think_forced": bool(usage.get("think_budget_forced", False)),
        "finish_reason": finish_reason,
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s, 3),
    }


def _check_swap_abort(
    read_swap_fn,
    ignore_swap_abort: bool,
    baseline_swap_mib: Optional[float] = 0.0,
) -> Tuple[Optional[float], Optional[float], bool]:
    """Strict 0 MiB incremental macOS swap guard (measures delta above pre-run baseline)."""
    sw = read_swap_fn()
    if sw is None:
        return None, None, False
    base = 0.0 if baseline_swap_mib is None else float(baseline_swap_mib)
    delta = round(max(0.0, float(sw) - base), 2)
    aborted = bool((delta > 0.0) and (not ignore_swap_abort))
    return sw, delta, aborted


def run_http_grill(
    *,
    c5_mod: Any,
    url: str,
    model_id: str,
    out_dir: Path,
    max_tokens: int = 4096,
    think_cap_ref: int = 2048,
    ignore_swap_abort: bool = False,
) -> Dict[str, Any]:
    """Run the 24-task ISO+OOD Overfit Grill against a local M3 Pro HTTP server (paired greedy)."""
    import run_c4_overfit_grill as G

    all_grill_tasks = list(G.ISO_TASKS) + list(G.OOD_TASKS)
    t0 = time.perf_counter()
    iso_rows: List[Dict[str, Any]] = []
    ood_rows: List[Dict[str, Any]] = []
    total_gen = 0
    swap_aborted = False
    swap_baseline: Optional[float] = c5_mod.read_macos_swap_mb()
    swap_peak: Optional[float] = swap_baseline
    swap_delta_peak: Optional[float] = 0.0 if swap_baseline is not None else None

    for idx, task in enumerate(all_grill_tasks, 1):
        sw, sw_delta, abort = _check_swap_abort(
            c5_mod.read_macos_swap_mb, ignore_swap_abort, baseline_swap_mib=swap_baseline
        )
        if sw is not None:
            swap_peak = max(swap_peak or 0.0, sw)
            swap_delta_peak = max(swap_delta_peak or 0.0, sw_delta or 0.0)
        if abort:
            swap_aborted = True
            print(
                f"[M3PRO GRILL] ABORT at task {idx}: incremental macOS swap=+{sw_delta} MiB "
                f"(used={sw} MiB vs baseline={swap_baseline} MiB) > 0 MiB!",
                flush=True,
            )
            break
        gen = stream_chat_completion(
            url,
            model_id,
            task["prompt"],
            max_tokens=max_tokens,
            think_cap=think_cap_ref,
            temperature=0.0,
            seed=101,
        )
        total_gen += int(gen["n_gen"])
        passed = bool(G.grade_grill_task(task, gen["text"]))
        code = c5_mod.extract_py_block(gen["text"])
        tele = c5_mod.compute_rollout_telemetry(
            gen, gen["text"], code, think_cap=think_cap_ref, max_new=max_tokens
        )
        row = {
            "id": task["id"],
            "pair": task.get("pair"),
            "variant": task.get("variant"),
            "domain": task.get("domain"),
            "pass": bool(passed),
            "wall_s": gen["wall_s"],
            "ttft_s": gen["ttft_s"],
            **tele,
        }
        if task.get("pair"):
            iso_rows.append(row)
        else:
            ood_rows.append(row)
        print(
            f"[M3PRO GRILL {idx:2d}/24 {task['id']}] pass={passed} think={tele['think_tokens']} "
            f"n_gen={tele['n_gen']} wall={gen['wall_s']}s swap_delta=+{sw_delta}M (used={sw}M)",
            flush=True,
        )

    sw_end, sw_delta_end, _ = _check_swap_abort(
        c5_mod.read_macos_swap_mb, True, baseline_swap_mib=swap_baseline
    )
    if sw_end is not None:
        swap_peak = max(swap_peak or 0.0, sw_end)
        swap_delta_peak = max(swap_delta_peak or 0.0, sw_delta_end or 0.0)

    wall_s = max(1e-6, time.perf_counter() - t0)
    all_rows = iso_rows + ood_rows
    total_pass = sum(int(r["pass"]) for r in all_rows)
    iso_pass = sum(int(r["pass"]) for r in iso_rows)
    ood_pass = sum(int(r["pass"]) for r in ood_rows)
    by_pair: Dict[str, List[bool]] = {}
    for r in iso_rows:
        by_pair.setdefault(str(r["pair"]), []).append(bool(r["pass"]))
    both_ok = sum(1 for vs in by_pair.values() if len(vs) == 2 and all(vs))
    iso3_twin_pass = any(r["id"] == "iso3_twin_mountain_ridge_neg1" and r["pass"] for r in iso_rows)
    ood_by_domain: Dict[str, str] = {}
    for dom in ("math", "logic", "engineering"):
        sub = [r for r in ood_rows if r.get("domain") == dom]
        ood_by_domain[dom] = f"{sum(int(r['pass']) for r in sub)}/{len(sub)}"

    thinks = [r["think_tokens"] for r in all_rows] or [0]
    hit_caps = sum(int(r["hit_cap"]) for r in all_rows)
    summary = {
        "mode": "m3pro_grill",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "url": url,
        "model_id": model_id,
        "max_tokens": max_tokens,
        "think_cap": think_cap_ref,
        "swap_baseline_mib": swap_baseline,
        "swap_peak_mib": swap_peak,
        "swap_delta_peak_mib": swap_delta_peak,
        "swap_aborted": swap_aborted,
        "n_total": len(all_rows),
        "total_pass": total_pass,
        "iso_pass": iso_pass,
        "iso_n": len(iso_rows),
        "iso_both_consistent": f"{both_ok}/{len(by_pair)}",
        "iso3_twin_pass": iso3_twin_pass,
        "ood_pass": ood_pass,
        "ood_n": len(ood_rows),
        "ood_by_domain": ood_by_domain,
        "hit_cap_count": hit_caps,
        "hit_cap_rate": round(hit_caps / max(1, len(all_rows)), 4),
        "mean_think_tokens": round(sum(thinks) / len(thinks), 1),
        "median_think_tokens": round(float(statistics.median(thinks)), 1),
        "wall_s": round(wall_s, 1),
        "tok_per_s": round(total_gen / wall_s, 2),
        "verif_solves_per_hr": round(total_pass * 3600.0 / wall_s, 2),
        "iso_rows": iso_rows,
        "ood_rows": ood_rows,
    }
    out_file = out_dir / f"m3pro_grill_{model_id.replace('/', '_')}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def evaluate_ladder_stage_http(
    *,
    c5_mod: Any,
    tasks: Sequence[Any],
    stratum_name: str,
    stage_name: str,
    think_cap_ref: int,
    max_new: int,
    k_samples: int,
    url: str,
    model_id: str,
    ignore_swap_abort: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one (stratum, budget_stage) evaluation against local M3 Pro HTTP server."""
    seeds = [101, 202, 303, 404, 505, 606, 707, 808][: max(1, k_samples)]
    t0 = time.perf_counter()
    task_records: List[Dict[str, Any]] = []
    pool_records: List[Dict[str, Any]] = []
    all_thinks: List[int] = []
    all_codes: List[int] = []
    total_gen = 0
    hit_caps = 0
    exec_ok = 0
    total_rollouts = 0
    swap_baseline: Optional[float] = c5_mod.read_macos_swap_mb()
    swap_peak: Optional[float] = swap_baseline
    swap_delta_peak: Optional[float] = 0.0 if swap_baseline is not None else None
    swap_aborted = False

    for idx, task in enumerate(tasks, 1):
        sw, sw_delta, abort = _check_swap_abort(
            c5_mod.read_macos_swap_mb, ignore_swap_abort, baseline_swap_mib=swap_baseline
        )
        if sw is not None:
            swap_peak = max(swap_peak or 0.0, sw)
            swap_delta_peak = max(swap_delta_peak or 0.0, sw_delta or 0.0)
        if abort:
            swap_aborted = True
            print(
                f"[M3PRO LADDER {stratum_name} {stage_name}] ABORT at task {idx}: "
                f"incremental swap=+{sw_delta} MiB (used={sw}M vs base={swap_baseline}M)!",
                flush=True,
            )
            break

        prompt = c5_mod.format_lcb_prompt(task)
        cands: List[Dict[str, Any]] = []
        t_task = time.perf_counter()
        for si, sd in enumerate(seeds):
            temp = 0.0 if (k_samples == 1 and si == 0) else 0.6
            gen = stream_chat_completion(
                url,
                model_id,
                prompt,
                max_tokens=max_new,
                think_cap=think_cap_ref,
                temperature=temp,
                seed=sd,
            )
            total_gen += int(gen["n_gen"])
            code = c5_mod.extract_py_block(gen["text"])
            tele = c5_mod.compute_rollout_telemetry(
                gen, gen["text"], code, think_cap=think_cap_ref, max_new=max_new
            )
            pub_ok, pub_err = c5_mod.eval_lcb_public_only(task, code)
            hid_ok = False
            if pub_ok:
                _, hid_ok = c5_mod.eval_lcb_hidden_grade(task, code)
            all_thinks.append(tele["think_tokens"])
            all_codes.append(tele["code_tokens"])
            hit_caps += int(tele["hit_cap"])
            exec_ok += int(tele["executable_complete"])
            total_rollouts += 1
            cands.append({
                "seed": sd,
                "pub_ok": pub_ok,
                "hid_ok": hid_ok,
                "pub_err": pub_err[:200],
                "wall_s": gen["wall_s"],
                "ttft_s": gen["ttft_s"],
                "code": code,
                **tele,
            })

        pub_passers = [c for c in cands if c["pub_ok"]]
        G = any(c["hid_ok"] for c in cands)
        S = bool(pub_passers[0]["hid_ok"]) if pub_passers else False
        pass1 = bool(cands[0]["hid_ok"]) if cands else False
        rec = {
            "id": task.task_id,
            "qid": str(task.raw["question_id"]),
            "difficulty": task.raw.get("difficulty", stratum_name),
            "wall_s": round(time.perf_counter() - t_task, 2),
            "pass1_hid": pass1,
            "G_oracle_passK": G,
            "S_first_pub_passK": S,
            "n_pub_pass": len(pub_passers),
            "n_hid_pass": sum(int(c["hid_ok"]) for c in cands),
            "has_pub_fp": any(c["pub_ok"] and not c["hid_ok"] for c in cands),
            "candidates": [{k: v for k, v in c.items() if k != "code"} for c in cands],
        }
        task_records.append(rec)
        pool_records.append({
            "id": task.task_id,
            "qid": str(task.raw["question_id"]),
            "candidates": cands,
        })
        print(
            f"[M3PRO {stratum_name}/{stage_name} {idx}/{len(tasks)} {rec['qid']}] "
            f"pub={rec['n_pub_pass']}/{len(cands)} hid={rec['n_hid_pass']}/{len(cands)} "
            f"hit_cap={cands[0]['hit_cap']} exec={cands[0]['executable_complete']} "
            f"think={cands[0]['think_tokens']} wall={rec['wall_s']}s swap_delta=+{sw_delta}M (used={sw}M)",
            flush=True,
        )

    sw_end, sw_delta_end, _ = _check_swap_abort(
        c5_mod.read_macos_swap_mb, True, baseline_swap_mib=swap_baseline
    )
    if sw_end is not None:
        swap_peak = max(swap_peak or 0.0, sw_end)
        swap_delta_peak = max(swap_delta_peak or 0.0, sw_delta_end or 0.0)

    wall_s = max(1e-6, time.perf_counter() - t0)
    n_done = len(task_records)
    g_cnt = sum(int(r["G_oracle_passK"]) for r in task_records)
    s_cnt = sum(int(r["S_first_pub_passK"]) for r in task_records)
    p1_cnt = sum(int(r["pass1_hid"]) for r in task_records)
    summary = {
        "stratum": stratum_name,
        "stage": stage_name,
        "think_cap_ref": think_cap_ref,
        "max_new": max_new,
        "k_samples": k_samples,
        "n_tasks": n_done,
        "pass1_hid": p1_cnt,
        "G_oracle_passK": g_cnt,
        "S_first_pub_passK": s_cnt,
        "E_verifier_gap": g_cnt - s_cnt,
        "tasks_with_pub_pass": sum(1 for r in task_records if r["n_pub_pass"] > 0),
        "tasks_with_pub_fp": sum(1 for r in task_records if r["has_pub_fp"]),
        "hit_cap_rate": round(hit_caps / max(1, total_rollouts), 4),
        "exec_complete_rate": round(exec_ok / max(1, total_rollouts), 4),
        "mean_think_tokens": round(sum(all_thinks) / max(1, len(all_thinks)), 1),
        "median_think_tokens": round(float(statistics.median(all_thinks)) if all_thinks else 0.0, 1),
        "mean_code_tokens": round(sum(all_codes) / max(1, len(all_codes)), 1),
        "wall_s": round(wall_s, 1),
        "tok_per_s": round(total_gen / wall_s, 2),
        "hidden_solves_per_hr": round(s_cnt * 3600.0 / wall_s, 2),
        "swap_baseline_mib": swap_baseline,
        "swap_peak_mib": swap_peak,
        "swap_delta_peak_mib": swap_delta_peak,
        "swap_aborted": swap_aborted,
        "tasks": task_records,
    }
    pool = {
        "stratum": stratum_name,
        "stage": stage_name,
        "model_id": model_id,
        "tasks": pool_records,
    }
    return summary, pool


def decide_advance_to_8k(stage_2k: Dict[str, Any], stage_4k: Dict[str, Any]) -> Tuple[bool, str]:
    """Unified Astra + Grok gate: advance stratum to 8K iff net gain at 4K >= 1 OR (hit_cap >= 0.75 & exec >= 0.75)."""
    if stage_4k.get("swap_aborted"):
        return False, "aborted_by_swap_gate"
    net_gain = int(stage_4k["S_first_pub_passK"]) - int(stage_2k["S_first_pub_passK"])
    if net_gain >= 1:
        return True, f"net_gain_at_4k=+{net_gain}"
    if float(stage_4k["hit_cap_rate"]) >= 0.75 and float(stage_4k["exec_complete_rate"]) >= 0.75:
        return True, (
            f"cap_saturated_but_executable(hit_cap={stage_4k['hit_cap_rate']},"
            f"exec={stage_4k['exec_complete_rate']})"
        )
    return False, (
        f"stop_at_4k(net_gain={net_gain},hit_cap={stage_4k['hit_cap_rate']},"
        f"exec={stage_4k['exec_complete_rate']})"
    )


def run_http_ladder(
    *,
    c5_mod: Any,
    ladder_manifest: Dict[str, Any],
    url: str,
    model_id: str,
    out_dir: Path,
    k_samples: int = 1,
    n_per_stratum: int = 8,
    strata: Sequence[str] = ("medium", "hard"),
    confirm_sealed: bool = False,
    ignore_swap_abort: bool = False,
) -> Dict[str, Any]:
    """Execute the peer-reviewed M3 Pro gated 2K -> 4K -> 8K ladder independently by stratum."""
    stages = ladder_manifest["protocol"]["budget_ladder"]
    split_map = {
        "medium": "c5_m3pro_medium_8",
        "hard": "c5_m3pro_hard_8",
        "confirm_hard": "c5_m3pro_confirm_hard_8_sealed",
    }
    selected_strata = list(strata)
    if confirm_sealed and "confirm_hard" not in selected_strata:
        selected_strata.append("confirm_hard")

    results: Dict[str, Any] = {}
    pool_paths: List[str] = []

    for stratum in selected_strata:
        split_key = split_map[stratum]
        tasks = c5_mod.load_manifest_lcb_tasks(ladder_manifest, split_key)[:n_per_stratum]
        stratum_out: Dict[str, Any] = {"split": split_key, "n_tasks": len(tasks), "stages": {}, "gates": {}}

        s2, p2 = evaluate_ladder_stage_http(
            c5_mod=c5_mod,
            tasks=tasks,
            stratum_name=stratum,
            stage_name=stages[0]["stage"],
            think_cap_ref=stages[0]["think_cap"],
            max_new=stages[0]["max_new"],
            k_samples=k_samples,
            url=url,
            model_id=model_id,
            ignore_swap_abort=ignore_swap_abort,
        )
        stratum_out["stages"][stages[0]["stage"]] = s2
        pf2 = out_dir / f"m3pro_pool_{model_id.replace('/', '_')}_{stratum}_{stages[0]['stage']}.json"
        pf2.write_text(json.dumps(p2, indent=2) + "\n", encoding="utf-8")
        pool_paths.append(str(pf2))
        if s2["swap_aborted"]:
            stratum_out["gates"]["advance_to_4k"] = {"passed": False, "reason": "aborted_by_swap_gate"}
            results[stratum] = stratum_out
            continue

        s4, p4 = evaluate_ladder_stage_http(
            c5_mod=c5_mod,
            tasks=tasks,
            stratum_name=stratum,
            stage_name=stages[1]["stage"],
            think_cap_ref=stages[1]["think_cap"],
            max_new=stages[1]["max_new"],
            k_samples=k_samples,
            url=url,
            model_id=model_id,
            ignore_swap_abort=ignore_swap_abort,
        )
        stratum_out["stages"][stages[1]["stage"]] = s4
        pf4 = out_dir / f"m3pro_pool_{model_id.replace('/', '_')}_{stratum}_{stages[1]['stage']}.json"
        pf4.write_text(json.dumps(p4, indent=2) + "\n", encoding="utf-8")
        pool_paths.append(str(pf4))

        adv_8k, reason_8k = decide_advance_to_8k(s2, s4)
        stratum_out["gates"]["advance_to_8k"] = {"passed": adv_8k, "reason": reason_8k}
        print(f"[M3PRO GATE {stratum}] advance_to_8k={adv_8k} ({reason_8k})", flush=True)

        if adv_8k and len(stages) >= 3:
            s8, p8 = evaluate_ladder_stage_http(
                c5_mod=c5_mod,
                tasks=tasks,
                stratum_name=stratum,
                stage_name=stages[2]["stage"],
                think_cap_ref=stages[2]["think_cap"],
                max_new=stages[2]["max_new"],
                k_samples=k_samples,
                url=url,
                model_id=model_id,
                ignore_swap_abort=ignore_swap_abort,
            )
            stratum_out["stages"][stages[2]["stage"]] = s8
            pf8 = out_dir / f"m3pro_pool_{model_id.replace('/', '_')}_{stratum}_{stages[2]['stage']}.json"
            pf8.write_text(json.dumps(p8, indent=2) + "\n", encoding="utf-8")
            pool_paths.append(str(pf8))
            gain_8k = int(s8["S_first_pub_passK"]) - int(s2["S_first_pub_passK"])
            stratum_out["gates"]["post_8k_verdict"] = {
                "net_gain_vs_2k": gain_8k,
                "ready_for_confirm_sealed": bool(
                    int(s8["S_first_pub_passK"]) >= 1 and float(s8["hit_cap_rate"]) < 0.25
                ),
                "stop_escalation": bool(gain_8k <= 0),
            }

        results[stratum] = stratum_out

    summary = {
        "mode": "m3pro_ladder",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "url": url,
        "model_id": model_id,
        "splits_sha256": ladder_manifest["splits_sha256"],
        "k_samples": k_samples,
        "pool_files": pool_paths,
        "strata": results,
    }
    out_file = out_dir / f"m3pro_ladder_{model_id.replace('/', '_')}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_http_5b(
    *,
    c5_mod: Any,
    pool_files: Sequence[Path],
    url: str,
    model_id: str,
    out_dir: Path,
    max_probes: int = 16,
    max_tokens: int = 2048,
) -> Dict[str, Any]:
    """Candidate-blind Double-Oracle replenishment + schema-constrained boundary fuzzer via local HTTP."""
    all_lcb = c5_mod.load_all_lcb_by_qid()
    pools: List[Tuple[str, Dict[str, Any]]] = [
        (pf.stem, json.loads(pf.read_text(encoding="utf-8"))) for pf in pool_files
    ]
    pub_qids: List[str] = []
    for _, pdata in pools:
        for tr in pdata["tasks"]:
            if any(c.get("pub_ok") for c in tr.get("candidates", [])):
                if tr["qid"] not in pub_qids:
                    pub_qids.append(tr["qid"])

    oracle_cache: Dict[str, Dict[str, Any]] = {}
    for idx, qid in enumerate(pub_qids, 1):
        tk = all_lcb[qid]
        mode = c5_mod.task_io_mode(tk)
        t_base = time.perf_counter()

        # 1. Generate probes: deterministic schema-constrained boundary fuzzer for functional; LLM JSON for stdin
        if mode == "functional":
            _, probes = FF.generate_boundary_functional_probes(
                tk.raw.get("starter_file", ""),
                tk.raw.get("public_cases", []),
                max_probes=max_probes,
            )
            adv_probes: List[Any] = probes
        else:
            p_res = stream_chat_completion(
                url,
                model_id,
                f"Problem:\n{tk.raw['problem_md'][:3500]}\nReturn ONLY a JSON array of 6 tricky small valid stdin strings.",
                system_prompt=c5_mod.ADV_SYSTEM_PROMPT,
                max_tokens=1024,
                temperature=0.6,
                seed=7001 + idx,
            )
            adv_probes = c5_mod.parse_json_str_list(p_res["text"])[:6]

        # 2. Candidate-blind naive brute-force oracles (2 base seeds + 2 replenishment retries if valid_bfs == 1)
        def gen_bf(sd: int) -> Optional[str]:
            r = stream_chat_completion(
                url,
                model_id,
                c5_mod.format_lcb_prompt(tk),
                system_prompt=c5_mod.BF_SYSTEM_PROMPT,
                max_tokens=max_tokens,
                temperature=0.6,
                seed=sd,
            )
            code = c5_mod.extract_py_block(r["text"])
            if not code:
                return None
            ok, _ = c5_mod.eval_lcb_public_only(tk, code)
            return code if ok else None

        valid_bfs_r0: List[str] = []
        for sd in (8101 + idx * 10, 8102 + idx * 10):
            c = gen_bf(sd)
            if c is not None:
                valid_bfs_r0.append(c)
        base_wall = time.perf_counter() - t_base

        repl_wall = 0.0
        valid_bfs_r2 = list(valid_bfs_r0)
        if len(valid_bfs_r2) == 1:
            t_r = time.perf_counter()
            for sd in (8103 + idx * 10, 8104 + idx * 10):
                c = gen_bf(sd)
                if c is not None:
                    valid_bfs_r2.append(c)
                    if len(valid_bfs_r2) >= 2:
                        break
            repl_wall = time.perf_counter() - t_r

        def agreed_probes(bfs: List[str]) -> List[Tuple[Any, str]]:
            if len(bfs) < 2:
                return []
            out: List[Tuple[Any, str]] = []
            for inp in adv_probes:
                ok1, o1 = c5_mod.run_probe_for_task(tk, bfs[0], inp, timeout_s=1.5)
                ok2, o2 = c5_mod.run_probe_for_task(tk, bfs[1], inp, timeout_s=1.5)
                if ok1 and ok2 and o1 == o2:
                    out.append((inp, o1))
            return out

        ag_r0 = agreed_probes(valid_bfs_r0)
        ag_r2 = agreed_probes(valid_bfs_r2)
        oracle_cache[qid] = {
            "mode": mode,
            "n_adv_probes": len(adv_probes),
            "valid_bfs_r0": len(valid_bfs_r0),
            "valid_bfs_r2": len(valid_bfs_r2),
            "agreed_probes_r0": len(ag_r0),
            "agreed_probes_r2": len(ag_r2),
            "base_wall_s": round(base_wall, 2),
            "repl_wall_s": round(repl_wall, 2),
            "_agreed_r0": ag_r0,
            "_agreed_r2": ag_r2,
        }
        print(
            f"[M3PRO 5B {idx}/{len(pub_qids)} {qid} ({mode})] valid_bfs: r0={len(valid_bfs_r0)}->r2={len(valid_bfs_r2)} | "
            f"agreed_probes: r0={len(ag_r0)}->r2={len(ag_r2)}/{len(adv_probes)}",
            flush=True,
        )

    pool_audits: Dict[str, Any] = {}
    for pname, pdata in pools:
        def score_policy(use_repl: bool) -> Dict[str, Any]:
            n_pub_tasks = n_valid2 = fp_total = fp_caught = tp_total = tp_false_rej = 0
            s_before = s_after = wins = losses = 0
            oracle_wall = 0.0
            for tr in pdata["tasks"]:
                pub_cands = [c for c in tr.get("candidates", []) if c.get("pub_ok")]
                if not pub_cands:
                    continue
                n_pub_tasks += 1
                tk = all_lcb[tr["qid"]]
                oc = oracle_cache[tr["qid"]]
                oracle_wall += oc["base_wall_s"] + (oc["repl_wall_s"] if use_repl else 0.0)
                vbfs = oc["valid_bfs_r2"] if use_repl else oc["valid_bfs_r0"]
                agreed = oc["_agreed_r2"] if use_repl else oc["_agreed_r0"]
                if vbfs >= 2:
                    n_valid2 += 1
                base_pick = pub_cands[0]
                s_before += int(base_pick["hid_ok"])
                survivors = []
                for c in pub_cands:
                    rejected = False
                    for inp, exp_out in agreed:
                        ok_c, out_c = c5_mod.run_probe_for_task(tk, c["code"], inp, timeout_s=1.5)
                        if (not ok_c) or (out_c != exp_out):
                            rejected = True
                            break
                    if c["hid_ok"]:
                        tp_total += 1
                        if rejected:
                            tp_false_rej += 1
                    else:
                        fp_total += 1
                        if rejected:
                            fp_caught += 1
                    if not rejected:
                        survivors.append(c)
                new_pick = survivors[0] if survivors else pub_cands[0]
                s_after += int(new_pick["hid_ok"])
                if (not base_pick["hid_ok"]) and new_pick["hid_ok"]:
                    wins += 1
                elif base_pick["hid_ok"] and (not new_pick["hid_ok"]):
                    losses += 1
            return {
                "retries": 2 if use_repl else 0,
                "n_pub_tasks": n_pub_tasks,
                "valid_bfs_2_count": n_valid2,
                "valid_bfs_2_rate": round(n_valid2 / max(1, n_pub_tasks), 4),
                "fp_caught": fp_caught,
                "fp_total": fp_total,
                "fp_catch_rate": round(fp_caught / max(1, fp_total), 4),
                "tp_false_rej": tp_false_rej,
                "tp_total": tp_total,
                "tp_false_rej_cp95_ub_onesided": c5_mod.clopper_pearson_upper(tp_false_rej, tp_total, 0.05),
                "S_before": s_before,
                "S_after": s_after,
                "wins": wins,
                "losses": losses,
                "mcnemar_p": c5_mod.exact_mcnemar_p(wins, losses),
                "oracle_wall_s": round(oracle_wall, 1),
            }

        pool_audits[pname] = {"retries_0": score_policy(False), "retries_2": score_policy(True)}

    clean_cache = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in oracle_cache.items()}
    summary = {
        "mode": "m3pro_5b",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "url": url,
        "model_id": model_id,
        "fuzzer": "schema_constrained_boundary_v1",
        "pools": pool_audits,
        "per_task_oracles": clean_cache,
    }
    out_file = out_dir / f"m3pro_5b_{model_id.replace('/', '_')}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
