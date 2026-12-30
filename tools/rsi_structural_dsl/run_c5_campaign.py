#!/usr/bin/env python3
"""Campaign #5 — Turnkey Uncapped Budget, Swift-Qwen4 / k=16 Eq.4, Double-Oracle, & M3 Pro Batching Harness.

Implements all four Campaign #5 tracks under blind dual-reviewed (gpt-6.3-astra + grok-4.7) guardrails:
  - 5A: Uncapped capability & search decomposition (768/1280, 768/2816, 2048/4096, 4096/6144)
        measuring think_tokens, code_tokens, hit_cap, executable_complete, G, S, E=G-S.
  - 5D: Apples-to-apples oQ3e-mtp head-to-head (Stock k=8 vs Swift-Qwen4 k=8 vs Stock k=16 Eq.4 alpha)
        on BOTH:
          (1) Primary contamination-free 24-task non-LCB ISO+OOD Overfit Grill (outranks LCB)
          (2) Secondary 100%-disjoint untouched sealed LCB v6 Hard slice (caching paired-seed K=4 pools)
        with router mass ratio (sum(top16)/sum(top8)), router entropy, exact McNemar, paired Wilcoxon,
        and primary endpoint: hidden-test verified solves per wall-clock hour with OOD floor.
  - 5B: Candidate-blind Double-Oracle replenishment audit (retries=0 vs retries=2 + equal-wall blind control)
        replayed over cached K=4 candidate pools (plus optional fresh confirm split), measuring
        valid_bfs=2 coverage, FP catch rate, hidden TP false-rejection rate + Clopper-Pearson 95% UB.
  - 5C: Apple9 M3 Pro (or any OpenAI-compatible server) concurrent sibling batching B=1,2,4,8
        measuring warm TTFT, aggregate tok/s, per-stream tok/s, RSS, and macOS vm.swapusage (0 MiB gate).

Never exposes hidden test data during generation, verification, or selection.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

REPO = Path("/content/repo")
if not REPO.exists():
    REPO = Path(__file__).resolve().parents[2]
for _p in (
    REPO / "tools",
    REPO / "tools" / "counterfactual_lora",
    REPO / "tools" / "pareto_2bit",
    REPO / "tools" / "pareto_2bit_mech",
    REPO / "tools" / "rsi_structural_dsl",
    REPO / "tools" / "exec_certified",
    Path("/content/local_frontier_lab"),
    Path("/home/antigravity/local-frontier-lab"),
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MANIFEST_DEFAULT = REPO / "tools" / "rsi_structural_dsl" / "c5_fresh_manifest_2026-12-29.json"

BF_SYSTEM_PROMPT = (
    "You are an independent naive reference solver. Given ONLY a coding problem, "
    "write a simple, obviously correct brute-force Python 3 solution optimized for "
    "small inputs (clarity and exactness over asymptotic speed). Return the complete "
    "solution in one ```python block."
)
ADV_SYSTEM_PROMPT = (
    "You are an adversarial test generator. Given a coding problem, output ONLY a JSON "
    "array of 6 small valid stdin strings (small N <= 10 so brute force finishes fast) "
    "targeting edge cases, ties, zero/negative values, and off-by-one boundaries."
)


# ---------------------------------------------------------------------------
# Exact statistics (zero external dependencies)
# ---------------------------------------------------------------------------
def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts (wins, losses)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) Clopper-Pearson upper confidence bound for k/n."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return round(1.0 - (alpha ** (1.0 / n)), 6)
    # Bisection on P(Bin(n, p) <= k) = alpha
    lo, hi = k / float(n), 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.0
        for i in range(k + 1):
            cdf += math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i))
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, 6)


def paired_wilcoxon_summary(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank summary comparing ys vs xs (delta = y - x)."""
    assert len(xs) == len(ys), "Paired sequences must have equal length"
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean_x": 0.0, "mean_y": 0.0, "median_delta": 0.0, "pct_change_mean": 0.0, "p_approx": 1.0}
    diffs = [float(y) - float(x) for x, y in zip(xs, ys)]
    nz = [d for d in diffs if abs(d) > 1e-12]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    med_d = statistics.median(diffs)
    pct = ((mean_y - mean_x) / mean_x * 100.0) if abs(mean_x) > 1e-9 else 0.0
    m = len(nz)
    if m == 0:
        p_val = 1.0
    else:
        ranked = sorted((abs(d), 1 if d > 0 else -1) for d in nz)
        # Average ranks for ties
        w_plus = 0.0
        i = 0
        while i < m:
            j = i
            while j + 1 < m and abs(ranked[j + 1][0] - ranked[i][0]) < 1e-12:
                j += 1
            avg_r = 0.5 * ((i + 1) + (j + 1))
            for idx in range(i, j + 1):
                if ranked[idx][1] > 0:
                    w_plus += avg_r
            i = j + 1
        mu = m * (m + 1) / 4.0
        sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
        if sigma <= 1e-12:
            p_val = 1.0
        else:
            z = (abs(w_plus - mu) - 0.5) / sigma
            p_val = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return {
        "n": n,
        "n_nonzero": m,
        "mean_x": round(mean_x, 2),
        "mean_y": round(mean_y, 2),
        "median_x": round(statistics.median(xs), 2),
        "median_y": round(statistics.median(ys), 2),
        "median_delta": round(med_d, 2),
        "pct_change_mean": round(pct, 2),
        "p_approx": round(min(1.0, max(0.0, p_val)), 6),
    }


def normalized_ast_hash(code: str) -> Optional[str]:
    """Return a whitespace/comment-invariant AST hash, or None if code does not parse."""
    if not code or not code.strip():
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()[:16]


def extract_py_block(text: str) -> str:
    """Extract Python code block after </think> if present, falling back to last fenced block."""
    body = text.split("</think>")[-1] if "</think>" in text else text
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", body, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    blocks_all = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    if blocks_all:
        return blocks_all[-1].strip()
    return ""


def parse_json_str_list(text: str) -> List[str]:
    body = text.split("</think>")[-1] if "</think>" in text else text
    m = re.search(r"```(?:json)?[ \t]*\r?\n(.*?)```", body, re.S | re.I)
    cand = m.group(1).strip() if m else body.strip()
    # Find outermost [ ... ]
    lo, hi = cand.find("["), cand.rfind("]")
    if lo != -1 and hi > lo:
        cand = cand[lo : hi + 1]
    try:
        arr = json.loads(cand)
        if isinstance(arr, list):
            return [str(x) for x in arr if isinstance(x, (str, int, float))][:8]
    except Exception:
        pass
    return []


def compute_rollout_telemetry(
    gen_res: Dict[str, Any],
    text: str,
    code: str,
    think_cap: int,
    max_new: int,
) -> Dict[str, Any]:
    """Compute mandatory Campaign #5 per-rollout telemetry."""
    n_gen = int(gen_res.get("n_gen", 0))
    think_toks = int(gen_res.get("reasoning_tokens", 0))
    closed_think = bool(gen_res.get("closed_think", False))
    think_forced = bool(gen_res.get("think_forced", False))
    finish_reason = str(gen_res.get("finish_reason", "unknown"))
    code_toks = max(0, n_gen - think_toks - (1 if closed_think else 0))
    hit_cap = bool(think_forced or finish_reason == "length" or (think_toks >= think_cap and think_cap > 0) or n_gen >= max_new)
    ast_h = normalized_ast_hash(code)
    exec_complete = bool(ast_h is not None)
    return {
        "n_gen": n_gen,
        "think_tokens": think_toks,
        "code_tokens": code_toks,
        "closed_think": closed_think,
        "think_forced": think_forced,
        "finish_reason": finish_reason,
        "hit_cap": hit_cap,
        "executable_complete": exec_complete,
        "ast_hash": ast_h,
    }


def sha256_file(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def verify_checkpoint_parity(model_dir: Path, expected_enc_sha: Optional[str] = None) -> Dict[str, Any]:
    """Hash checkpoint config/encoding/generation files to enforce Guardrail 1 parity."""
    info = {
        "model_dir": str(model_dir),
        "config_sha": sha256_file(model_dir / "config.json"),
        "encoding_sha": sha256_file(model_dir / "encoding_qwen4.py"),
        "generation_config_sha": sha256_file(model_dir / "generation_config.json"),
    }
    if (model_dir / "config.json").exists():
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        info["quantization"] = cfg.get("quantization")
        tc = cfg.get("text_config", cfg)
        info["num_experts"] = tc.get("num_experts")
        info["num_experts_per_tok"] = tc.get("num_experts_per_tok")
    if expected_enc_sha and info["encoding_sha"] != "MISSING" and info["encoding_sha"] != expected_enc_sha:
        raise RuntimeError(f"Parity failure: encoding_qwen4.py sha {info['encoding_sha']} != expected {expected_enc_sha}")
    return info


# ---------------------------------------------------------------------------
# Subprocess Python stdin runner for public / adversarial / brute-force checks
# ---------------------------------------------------------------------------
def run_stdin_code(code: str, stdin_str: str, timeout_s: float = 2.0) -> Tuple[bool, str, str]:
    """Run Python stdin program in isolated subprocess. Returns (ok, stdout_norm, err)."""
    if not code.strip():
        return False, "", "empty_code"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            input=stdin_str,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            return False, "", (proc.stderr or f"rc={proc.returncode}")[:200]
        norm = "\n".join(line.rstrip() for line in proc.stdout.strip().splitlines())
        return True, norm, ""
    except subprocess.TimeoutExpired:
        return False, "", "timeout"
    except Exception as e:
        return False, "", str(e)[:120]
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def eval_lcb_public_only(task: Any, code: str) -> Tuple[bool, str]:
    """Blind public-only evaluation using task.materialize + task.check_public (NEVER touches hidden tests)."""
    if not code or not code.strip():
        return False, "empty_code"
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    with tempfile.TemporaryDirectory(prefix=f"c5pub_{task.task_id}_") as td:
        ws = Path(td) / "ws"
        task.materialize(ws)
        (ws / "solution.py").write_text(code, encoding="utf-8")
        pub_ok, out = task.check_public(ws)
        return bool(pub_ok), out[:300]


def eval_lcb_hidden_grade(task: Any, code: str) -> Tuple[bool, bool]:
    """Post-selection final grader only (NEVER called during generation or verifier selection)."""
    if not code or not code.strip():
        return False, False
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError:
        return False, False
    with tempfile.TemporaryDirectory(prefix=f"c5hid_{task.task_id}_") as td:
        ws = Path(td) / "ws"
        task.materialize(ws)
        (ws / "solution.py").write_text(code, encoding="utf-8")
        pub_ok, hid_ok, _ = task.check_hidden(ws)
        return bool(pub_ok), bool(hid_ok)


# ---------------------------------------------------------------------------
# Mode 5C: Apple9 M3 Pro (or OpenAI HTTP) Concurrent Sibling Batching Bench
# ---------------------------------------------------------------------------
def read_macos_swap_mb() -> Optional[float]:
    """Read macOS swap used in MiB via sysctl vm.swapusage. Returns None on non-macOS."""
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5)
        m = re.search(r"used\s*=\s*([0-9.]+)\s*([MGT])", out)
        if not m:
            return 0.0
        val, unit = float(m.group(1)), m.group(2)
        if unit == "G":
            return round(val * 1024.0, 2)
        if unit == "T":
            return round(val * 1024.0 * 1024.0, 2)
        return round(val, 2)
    except Exception:
        return None


def _stream_one_chat(
    url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    seed: int,
    temperature: float = 0.6,
) -> Dict[str, Any]:
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "Return the complete solution in one Python code block."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "seed": seed,
        "stream": True,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_s: Optional[float] = None
    chunks = 0
    out_chars = 0
    usage_tokens: Optional[int] = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except Exception:
                continue
            if "usage" in ev and isinstance(ev["usage"], dict) and ev["usage"].get("completion_tokens"):
                usage_tokens = int(ev["usage"]["completion_tokens"])
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt:
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    chunks += 1
                    out_chars += len(txt)
    wall_s = time.monotonic() - t0
    est_toks = usage_tokens if usage_tokens is not None else max(chunks, int(round(out_chars / 3.8)))
    return {
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s if ttft_s is not None else wall_s, 3),
        "completion_tokens": est_toks,
        "tok_per_s": round(est_toks / max(wall_s, 1e-6), 2),
    }


def _batch_n_chat(
    url: str,
    model_id: str,
    prompt: str,
    n: int,
    max_tokens: int,
    seed: int,
    temperature: float = 0.6,
) -> Dict[str, Any]:
    """Single OpenAI /v1/chat/completions request with n=B (stream=False) for Metal 4 batched decode."""
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "Return the complete solution in one Python code block."},
            {"role": "user", "content": prompt},
        ],
        "n": int(n),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": 0.95,
        "seed": int(seed),
        "stream": False,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = max(1e-6, time.monotonic() - t0)
    usage = data.get("usage") or {}
    choices = data.get("choices") or []
    comp_toks = int(usage.get("completion_tokens") or 0)
    if comp_toks <= 0:
        comp_toks = sum(
            max(1, int(round((len((c.get("message") or {}).get("content") or "") +
                              len((c.get("message") or {}).get("reasoning_content") or "")) / 3.8)))
            for c in choices
        )
    ttft_s = float(usage["ttft_s"]) if usage.get("ttft_s") else None
    decode_tok_s = float(usage.get("decode_tok_s") or (comp_toks / wall_s))
    return {
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
        "completion_tokens": comp_toks,
        "n_choices": len(choices),
        "batched_n": int(usage.get("batched_n") or n),
        "server_decode_tok_s": round(decode_tok_s, 2),
        "server_prefill_tok_s": round(float(usage.get("prefill_tok_s") or 0.0), 2),
    }


def _supports_native_batch_n(url: str, model_id: str) -> bool:
    """Detect if the OpenAI server supports batched n>1 (e.g., qwen4_engine Metal 4 batching)."""
    try:
        r = _batch_n_chat(url, model_id, "Reply with 1.", n=2, max_tokens=8, seed=7, temperature=0.6)
        return r["n_choices"] == 2
    except Exception:
        return False


def run_mode_5c(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    """Benchmark sibling batching B=1,2,4,8 (native n=B or concurrent HTTP) with 0-MiB incremental swap gate."""
    widths = [int(x.strip()) for x in args.batch_widths.split(",") if x.strip()]
    prompt = (
        "Given N (1 <= N <= 200000) intervals [L_i, R_i] with weights W_i, find the maximum weight "
        "subset of pairwise non-overlapping intervals. Also explain the DP recurrence and binary search "
        "complexity clearly, then write a complete Python 3 solution reading stdin."
    )
    batch_api = getattr(args, "batch_api", "auto") or "auto"
    if batch_api == "auto":
        use_native_n = _supports_native_batch_n(args.url, args.model_id)
    else:
        use_native_n = batch_api == "n"

    # Warmup single request so prefix/kernels are hot
    print(
        f"[5C] Warmup against {args.url} (model={args.model_id}, batch_api={'n' if use_native_n else 'concurrent'})...",
        flush=True,
    )
    if use_native_n:
        _ = _batch_n_chat(args.url, args.model_id, prompt, n=1, max_tokens=64, seed=1, temperature=0.0)
    else:
        _ = _stream_one_chat(args.url, args.model_id, prompt, max_tokens=64, seed=1, temperature=0.0)

    swap_baseline = read_macos_swap_mb()
    results = []
    b1_agg_tps = None
    for b in widths:
        swap_before = read_macos_swap_mb()
        t0 = time.monotonic()
        if use_native_n:
            res_n = _batch_n_chat(args.url, args.model_id, prompt, n=b, max_tokens=args.c5c_max_tokens, seed=100 + b, temperature=0.6)
            wall_s = res_n["wall_s"]
            tot_toks = res_n["completion_tokens"]
            agg_tps = tot_toks / max(wall_s, 1e-6)
            per_stream_tps = agg_tps / max(1, b)
            mean_ttft = res_n["ttft_s"]
            lane_rows = [res_n]
        else:
            with ThreadPoolExecutor(max_workers=b) as ex:
                futs = [
                    ex.submit(_stream_one_chat, args.url, args.model_id, prompt, args.c5c_max_tokens, 100 + i, 0.6)
                    for i in range(b)
                ]
                lane_rows = [f.result() for f in futs]
            wall_s = time.monotonic() - t0
            tot_toks = sum(r["completion_tokens"] for r in lane_rows)
            agg_tps = tot_toks / max(wall_s, 1e-6)
            per_stream_tps = statistics.mean(r["tok_per_s"] for r in lane_rows)
            mean_ttft = statistics.mean(r["ttft_s"] for r in lane_rows)
        swap_after = read_macos_swap_mb()
        if b == 1:
            b1_agg_tps = agg_tps
        swap_delta = (
            round(max(0.0, swap_after - swap_before), 2)
            if (swap_before is not None and swap_after is not None)
            else None
        )
        swap_delta_baseline = (
            round(max(0.0, swap_after - swap_baseline), 2)
            if (swap_baseline is not None and swap_after is not None)
            else None
        )
        swap_abort = bool(
            (swap_delta is not None and swap_delta > 0.0)
            or (swap_delta_baseline is not None and swap_delta_baseline > 0.0)
        )
        rec = {
            "B": b,
            "batch_api": "n" if use_native_n else "concurrent",
            "wall_s": round(wall_s, 3),
            "total_tokens": tot_toks,
            "aggregate_tok_per_s": round(agg_tps, 2),
            "per_stream_tok_per_s": round(per_stream_tps, 2),
            "speedup_vs_b1": round(agg_tps / b1_agg_tps, 3) if b1_agg_tps else 1.0,
            "batch_wall_s": round(wall_s, 3),
            "mean_warm_ttft_s": round(mean_ttft, 3) if mean_ttft is not None else None,
            "swap_baseline_mib": swap_baseline,
            "swap_before_mib": swap_before,
            "swap_after_mib": swap_after,
            "swap_delta_mib": swap_delta,
            "swap_delta_from_baseline_mib": swap_delta_baseline,
            "swap_gate_ok": not swap_abort,
            "lanes": lane_rows,
        }
        results.append(rec)
        print(
            f"[5C B={b}] agg={rec['aggregate_tok_per_s']} tok/s ({rec['speedup_vs_b1']}x vs B=1) | "
            f"per_stream={rec['per_stream_tok_per_s']} tok/s | warm_ttft={rec['mean_warm_ttft_s']}s | "
            f"swap_delta=+{swap_delta} MiB (used={swap_after} MiB, ok={rec['swap_gate_ok']})",
            flush=True,
        )
        if swap_abort and not args.ignore_swap_abort:
            print(
                f"[5C] ABORTING wider B: incremental macOS swap=+{swap_delta} MiB "
                f"(+{swap_delta_baseline} MiB vs baseline) > 0 MiB!",
                flush=True,
            )
            break

    summary = {
        "mode": "5c",
        "batch_api": "n" if use_native_n else "concurrent",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "url": args.url,
        "model_id": args.model_id,
        "max_tokens": args.c5c_max_tokens,
        "swap_baseline_mib": swap_baseline,
        "results": results,
    }
    out_file = out_dir / "c5c_batching_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# CUDA oQ3e loader + Campaign #5A, #5D, #5B execution
# ---------------------------------------------------------------------------
def load_cuda_decoder(model_dir: Path, topk: int = 8, topk_norm_k: int = 0):
    import torch
    import qwen4_cuda_trunk as T
    from cached_decoder import CachedQwen4Decoder, DynamicPleTable, enable_dense_weight_cache
    from qwen4_chat_helper import load_encoding

    fast_tok, encoder_cls = load_encoding(model_dir)
    device = torch.device("cuda")
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(0)
    if total_gib < 18.0:
        T.LOW_VRAM_OFFLOAD_FROM = 10
        print(f"[CUDA] {gpu_name} ({total_gib:.1f} GiB) -> T.LOW_VRAM_OFFLOAD_FROM=10", flush=True)
    elif total_gib < 26.0:
        T.LOW_VRAM_OFFLOAD_FROM = 28
        print(f"[CUDA] {gpu_name} ({total_gib:.1f} GiB) -> T.LOW_VRAM_OFFLOAD_FROM=28", flush=True)
    else:
        T.LOW_VRAM_OFFLOAD_FROM = 999
        print(f"[CUDA] {gpu_name} ({total_gib:.1f} GiB) -> FULL GPU RESIDENT (no offload)", flush=True)

    cfg = T.TrunkConfig(topk=topk, topk_norm_k=topk_norm_k)
    src = T.ShardedSource(model_dir)
    model = T.build_trunk(src, cfg, device=device, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = DynamicPleTable(ple_table)
    eval_dt = torch.float16 if total_gib < 18.0 else torch.bfloat16
    model.set_compute_dtype(eval_dt)
    enable_dense_weight_cache(model, cd=eval_dt)
    model.eval()
    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)
    decoder.enable_router_stats(True)
    return decoder, model, fast_tok, encoder_cls, gpu_name, round(total_gib, 2)


def encode_prompt_text(
    fast_tok,
    encoder_cls,
    user_prompt: str,
    system_prompt: Optional[str] = None,
    reasoning_effort: str = "high",
) -> List[int]:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    enc = encoder_cls(fast_tok)
    segs = enc.encode(msgs, add_generation_prompt=True, reasoning_effort=reasoning_effort)
    p_ids: List[int] = []
    for seg in segs:
        if seg.text:
            p_ids.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
    return p_ids


def format_lcb_prompt(task: Any) -> str:
    return (
        task.raw["problem_md"]
        + "\n\nStarter file (`solution.py`):\n```python\n"
        + task.raw["starter_file"]
        + "\n```\nReturn the complete solution in one ```python block."
    )


def load_all_lcb_by_qid() -> Dict[str, Any]:
    try:
        import task_loader as TL
    except ImportError:
        import lcb_v6_standalone as TL
    all_lcb = TL.load_lcb_v6_tasks(
        difficulties=("hard", "medium", "easy"),
        limit=2000,
        seed="c5-immutable-2026-12-29",
    )
    return {str(t.raw.get("question_id", "")): t for t in all_lcb}


def load_manifest_lcb_tasks(manifest: Dict[str, Any], split_name: str) -> List[Any]:
    qids = manifest["splits"][split_name]
    by_qid = load_all_lcb_by_qid()
    tasks = [by_qid[q] for q in qids if q in by_qid]
    if len(tasks) != len(qids):
        missing = [q for q in qids if q not in by_qid]
        raise RuntimeError(f"Missing LCB tasks in split {split_name}: {missing[:5]}")
    return tasks


def run_mode_5a(args: argparse.Namespace, manifest: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Experiment 5A: Uncapped budget decomposition on c5a_pilot_hard_8 (or --lcb-split)."""
    from cached_decoder import ThinkGuard

    stock_dir = Path(args.stock_dir)
    parity = verify_checkpoint_parity(stock_dir, manifest["checkpoints"]["stock_oq3e"]["encoding_sha"])
    split_name = getattr(args, "lcb_split", "") or "c5a_pilot_hard_8"
    tasks = load_manifest_lcb_tasks(manifest, split_name)[: args.n_5a]
    budgets = []
    for tok in args.budgets.split(","):
        tc, mn = tok.strip().split(":")
        budgets.append((int(tc), int(mn)))

    decoder, model, fast_tok, encoder_cls, gpu_name, vram_gib = load_cuda_decoder(stock_dir, topk=8, topk_norm_k=0)
    bs = args.batch_size
    budget_summaries = []
    tag = getattr(args, "tag", "") or "c5a_budget"
    out_file = out_dir / f"{tag}_summary.json"

    for (think_cap, max_new) in budgets:
        t0 = time.monotonic()
        rows = []
        for start in range(0, len(tasks), bs):
            chunk = tasks[start : start + bs]
            pids = [encode_prompt_text(fast_tok, encoder_cls, format_lcb_prompt(tk)) for tk in chunk]
            guards = [ThinkGuard(in_think=True, cap=think_cap, reserve=max(256, max_new - think_cap)) for _ in chunk]
            gens = decoder.generate_greedy_batch(pids, max_new_tokens=max_new, guards=guards)
            for tk, g in zip(chunk, gens):
                txt = fast_tok._enc.decode(g["gen_ids"])
                code = extract_py_block(txt)
                pub_ok, hid_ok = eval_lcb_hidden_grade(tk, code)
                tel = compute_rollout_telemetry(g, txt, code, think_cap, max_new)
                rows.append({"id": tk.task_id, "qid": tk.raw["question_id"], "pub_ok": pub_ok, "hid_ok": hid_ok, **tel})
        wall_s = time.monotonic() - t0
        n = len(rows)
        hit_rate = sum(r["hit_cap"] for r in rows) / max(1, n)
        exec_rate = sum(r["executable_complete"] for r in rows) / max(1, n)
        pub_n = sum(r["pub_ok"] for r in rows)
        hid_n = sum(r["hid_ok"] for r in rows)
        tot_toks = sum(r["n_gen"] for r in rows)
        bsum = {
            "think_cap": think_cap,
            "max_new": max_new,
            "n": n,
            "pub_pass": pub_n,
            "hid_pass": hid_n,
            "hit_cap_count": sum(r["hit_cap"] for r in rows),
            "hit_cap_rate": round(hit_rate, 4),
            "budget_limited": hit_rate >= 0.10,
            "exec_complete_rate": round(exec_rate, 4),
            "mean_think_tokens": round(sum(r["think_tokens"] for r in rows) / max(1, n), 1),
            "median_think_tokens": round(statistics.median(r["think_tokens"] for r in rows), 1),
            "mean_code_tokens": round(sum(r["code_tokens"] for r in rows) / max(1, n), 1),
            "wall_s": round(wall_s, 1),
            "tok_per_s": round(tot_toks / max(wall_s, 1e-6), 2),
            "verif_solves_per_hr": round(hid_n / max(wall_s / 3600.0, 1e-6), 2),
            "rows": rows,
        }
        budget_summaries.append(bsum)
        print(
            f"[5A {think_cap}/{max_new}] hid={hid_n}/{n} pub={pub_n}/{n} | hit_cap={bsum['hit_cap_count']}/{n} ({bsum['hit_cap_rate']:.1%}) | "
            f"exec={bsum['exec_complete_rate']:.1%} | think_med={bsum['median_think_tokens']} code_mean={bsum['mean_code_tokens']} | "
            f"wall={bsum['wall_s']}s ({bsum['tok_per_s']} tok/s)",
            flush=True,
        )
        out = {
            "mode": "5a",
            "gpu": gpu_name,
            "vram_gib": vram_gib,
            "parity": parity,
            "splits_sha256": manifest["splits_sha256"],
            "budgets": budget_summaries,
        }
        out_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Recommend smallest uncapped budget (<10% hit_cap), else largest tested
    rec = next((b for b in budget_summaries if not b["budget_limited"]), budget_summaries[-1])
    out["recommended_budget"] = {"think_cap": rec["think_cap"], "max_new": rec["max_new"], "budget_limited": rec["budget_limited"]}
    out_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    del decoder, model
    import torch
    torch.cuda.empty_cache()
    return out


def _eval_grill_arm(
    decoder,
    fast_tok,
    encoder_cls,
    think_cap: int,
    max_new: int,
    bs: int,
    arm_name: str,
) -> Dict[str, Any]:
    from cached_decoder import ThinkGuard
    from run_c4_overfit_grill import ISO_TASKS, OOD_TASKS, grade_grill_task

    decoder.enable_router_stats(True)
    t0 = time.monotonic()

    def eval_list(tlist: List[Dict[str, Any]], check_collapse: bool = False) -> List[Dict[str, Any]]:
        rows = []
        for start in range(0, len(tlist), bs):
            chunk = tlist[start : start + bs]
            pids = [encode_prompt_text(fast_tok, encoder_cls, tk["prompt"]) for tk in chunk]
            guards = [ThinkGuard(in_think=True, cap=think_cap, reserve=max(512, max_new - think_cap)) for _ in chunk]
            gens = decoder.generate_greedy_batch(pids, max_new_tokens=max_new, guards=guards)
            for tk, g in zip(chunk, gens):
                txt = fast_tok._enc.decode(g["gen_ids"])
                code = extract_py_block(txt)
                ok = grade_grill_task(tk, txt)
                tel = compute_rollout_telemetry(g, txt, code, think_cap, max_new)
                rows.append({
                    "id": tk["id"],
                    "pair": tk.get("pair"),
                    "variant": tk.get("variant"),
                    "domain": tk.get("domain"),
                    "pass": bool(ok),
                    **tel,
                })
            if check_collapse and len(rows) >= 8:
                z = sum(1 for r in rows[:8] if r["think_tokens"] == 0)
                if z >= 4:
                    print(f"[5D {arm_name}] WARNING: <think> collapse detected in first 8 ({z}/8 zero-think)!", flush=True)
            print(
                f"  [5D GRILL {arm_name} chunk {len(rows)}/{len(tlist)}] "
                f"pass={sum(r['pass'] for r in rows)}/{len(rows)} "
                f"think_med={statistics.median(r['think_tokens'] for r in rows):.0f} "
                f"elapsed={time.monotonic()-t0:.0f}s",
                flush=True,
            )
        return rows

    iso_rows = eval_list(ISO_TASKS, check_collapse=True)
    ood_rows = eval_list(OOD_TASKS, check_collapse=False)
    wall_s = time.monotonic() - t0
    all_rows = iso_rows + ood_rows
    n = len(all_rows)
    tot_pass = sum(r["pass"] for r in all_rows)
    tot_toks = sum(r["n_gen"] for r in all_rows)

    pairs: Dict[str, Dict[str, bool]] = {}
    for r in iso_rows:
        pairs.setdefault(r["pair"], {})[r["variant"]] = r["pass"]
    both_pass = sum(1 for d in pairs.values() if d.get("orig") and d.get("twin"))
    either_pass = sum(1 for d in pairs.values() if d.get("orig") or d.get("twin"))
    ood_by_dom = {}
    for dom in ("math", "logic", "engineering"):
        sub = [r for r in ood_rows if r["domain"] == dom]
        ood_by_dom[dom] = f"{sum(r['pass'] for r in sub)}/{len(sub)}"
    iso3_twin = next((r["pass"] for r in iso_rows if r["id"].startswith("iso3_twin")), None)

    hit_rate = sum(r["hit_cap"] for r in all_rows) / max(1, n)
    res = {
        "arm": arm_name,
        "think_cap": think_cap,
        "max_new": max_new,
        "n_total": n,
        "total_pass": tot_pass,
        "iso_pass": sum(r["pass"] for r in iso_rows),
        "iso_n": len(iso_rows),
        "iso_both_consistent": f"{both_pass}/{either_pass}" if either_pass else "0/0",
        "iso3_twin_pass": iso3_twin,
        "ood_pass": sum(r["pass"] for r in ood_rows),
        "ood_n": len(ood_rows),
        "ood_by_domain": ood_by_dom,
        "hit_cap_count": sum(r["hit_cap"] for r in all_rows),
        "hit_cap_rate": round(hit_rate, 4),
        "budget_limited": hit_rate >= 0.10,
        "zero_think_count": sum(1 for r in all_rows if r["think_tokens"] == 0),
        "mean_think_tokens": round(sum(r["think_tokens"] for r in all_rows) / max(1, n), 1),
        "median_think_tokens": round(statistics.median(r["think_tokens"] for r in all_rows), 1),
        "mean_code_tokens": round(sum(r["code_tokens"] for r in all_rows) / max(1, n), 1),
        "wall_s": round(wall_s, 1),
        "tok_per_s": round(tot_toks / max(wall_s, 1e-6), 2),
        "verif_solves_per_hr": round(tot_pass / max(wall_s / 3600.0, 1e-6), 2),
        "router_stats": decoder.get_router_stats(),
        "iso_rows": iso_rows,
        "ood_rows": ood_rows,
    }
    print(
        f"[5D GRILL {arm_name}] total={tot_pass}/{n} (iso={res['iso_pass']}/12 cons={res['iso_both_consistent']} iso3_twin={iso3_twin} | "
        f"ood={res['ood_pass']}/12 {ood_by_dom}) | hit_cap={res['hit_cap_count']}/{n} | "
        f"think_mean={res['mean_think_tokens']} med={res['median_think_tokens']} | "
        f"wall={res['wall_s']}s ({res['tok_per_s']} tok/s, {res['verif_solves_per_hr']} solves/hr) | "
        f"router_ratio={res['router_stats']['mean_mass_ratio']}",
        flush=True,
    )
    return res


def _eval_lcb_cached_pool(
    decoder,
    fast_tok,
    encoder_cls,
    tasks: List[Any],
    k_samples: int,
    seeds: Sequence[int],
    think_cap: int,
    max_new: int,
    arm_name: str,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
) -> Dict[str, Any]:
    """Generate & cache paired-seed K-candidate pools on untouched LCB tasks (blind to hidden during gen)."""
    from cached_decoder import ThinkGuard

    decoder.enable_router_stats(True)
    t0 = time.monotonic()
    task_records = []
    tot_toks = 0

    for idx, tk in enumerate(tasks):
        p_txt = format_lcb_prompt(tk)
        pid = encode_prompt_text(fast_tok, encoder_cls, p_txt)
        t_task0 = time.monotonic()
        # Run all K siblings in one concurrent batch (sharing identical prefill!)
        pids = [pid for _ in range(k_samples)]
        guards = [ThinkGuard(in_think=True, cap=think_cap, reserve=max(512, max_new - think_cap)) for _ in range(k_samples)]
        use_seeds = [int(seeds[j % len(seeds)]) + idx * 1000 for j in range(k_samples)]
        gens = decoder.generate_sample_batch(
            pids,
            max_new_tokens=max_new,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seeds=use_seeds,
            guards=guards,
        )
        task_wall = time.monotonic() - t_task0
        cands = []
        for j, g in enumerate(gens):
            txt = fast_tok._enc.decode(g["gen_ids"])
            code = extract_py_block(txt)
            pub_ok, hid_ok = eval_lcb_hidden_grade(tk, code)
            tel = compute_rollout_telemetry(g, txt, code, think_cap, max_new)
            tot_toks += tel["n_gen"]
            cands.append({
                "seed": use_seeds[j],
                "code": code,
                "pub_ok": bool(pub_ok),
                "hid_ok": bool(hid_ok),
                **tel,
            })
        pub_passing = [c for c in cands if c["pub_ok"]]
        G = any(c["hid_ok"] for c in cands)
        S_pub = bool(pub_passing[0]["hid_ok"]) if pub_passing else False
        pass1 = bool(cands[0]["hid_ok"])
        distinct_asts = len({c["ast_hash"] for c in cands if c["ast_hash"]})
        task_records.append({
            "id": tk.task_id,
            "qid": tk.raw["question_id"],
            "wall_s": round(task_wall, 2),
            "pass1_hid": pass1,
            "G_oracle_passK": G,
            "S_first_pub_passK": S_pub,
            "n_pub_pass": len(pub_passing),
            "n_hid_pass": sum(c["hid_ok"] for c in cands),
            "has_pub_fp": any(c["pub_ok"] and not c["hid_ok"] for c in cands),
            "distinct_asts": distinct_asts,
            "candidates": cands,
        })
        print(
            f"  [5D LCB {arm_name} {idx+1}/{len(tasks)} {tk.raw['question_id']}] "
            f"pass1={int(pass1)} G={int(G)} S_pub={int(S_pub)} pub={len(pub_passing)}/{k_samples} "
            f"think_med={statistics.median(c['think_tokens'] for c in cands):.0f} wall={task_wall:.1f}s",
            flush=True,
        )

    wall_s = time.monotonic() - t0
    n = len(task_records)
    all_cands = [c for r in task_records for c in r["candidates"]]
    hit_rate = sum(c["hit_cap"] for c in all_cands) / max(1, len(all_cands))
    G_sum = sum(r["G_oracle_passK"] for r in task_records)
    S_sum = sum(r["S_first_pub_passK"] for r in task_records)
    p1_sum = sum(r["pass1_hid"] for r in task_records)
    res = {
        "arm": arm_name,
        "n_tasks": n,
        "k_samples": k_samples,
        "think_cap": think_cap,
        "max_new": max_new,
        "pass1_hid": p1_sum,
        "G_oracle_passK": G_sum,
        "S_first_pub_passK": S_sum,
        "E_verifier_gap": G_sum - S_sum,
        "tasks_with_pub_pass": sum(1 for r in task_records if r["n_pub_pass"] > 0),
        "tasks_with_pub_fp": sum(1 for r in task_records if r["has_pub_fp"]),
        "hit_cap_rate": round(hit_rate, 4),
        "budget_limited": hit_rate >= 0.10,
        "mean_think_tokens": round(sum(c["think_tokens"] for c in all_cands) / max(1, len(all_cands)), 1),
        "median_think_tokens": round(statistics.median(c["think_tokens"] for c in all_cands), 1),
        "mean_distinct_asts": round(sum(r["distinct_asts"] for r in task_records) / max(1, n), 2),
        "wall_s": round(wall_s, 1),
        "tok_per_s": round(tot_toks / max(wall_s, 1e-6), 2),
        "verif_solves_per_hr_S": round(S_sum / max(wall_s / 3600.0, 1e-6), 2),
        "router_stats": decoder.get_router_stats(),
        "tasks": task_records,
    }
    print(
        f"[5D LCB {arm_name} SUMMARY] pass@1={p1_sum}/{n} G={G_sum}/{n} S={S_sum}/{n} E={G_sum-S_sum} | "
        f"hit_cap={hit_rate:.1%} | think_med={res['median_think_tokens']} | "
        f"wall={res['wall_s']}s ({res['tok_per_s']} tok/s, {res['verif_solves_per_hr_S']} S-solves/hr)",
        flush=True,
    )
    return res


def compare_two_arms_grill(base_res: Dict[str, Any], cand_res: Dict[str, Any]) -> Dict[str, Any]:
    b_rows = base_res["iso_rows"] + base_res["ood_rows"]
    c_rows = cand_res["iso_rows"] + cand_res["ood_rows"]
    wins = sum(1 for b, c in zip(b_rows, c_rows) if (not b["pass"]) and c["pass"])
    losses = sum(1 for b, c in zip(b_rows, c_rows) if b["pass"] and (not c["pass"]))
    return {
        "cand_vs_base": f"{cand_res['arm']} vs {base_res['arm']}",
        "base_pass": base_res["total_pass"],
        "cand_pass": cand_res["total_pass"],
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "mcnemar_p": exact_mcnemar_p(wins, losses),
        "think_tokens_wilcoxon": paired_wilcoxon_summary(
            [r["think_tokens"] for r in b_rows], [r["think_tokens"] for r in c_rows]
        ),
        "speedup_wall_x": round(base_res["wall_s"] / max(cand_res["wall_s"], 1e-6), 3),
        "solves_per_hr_ratio": round(cand_res["verif_solves_per_hr"] / max(base_res["verif_solves_per_hr"], 1e-6), 3),
    }


def run_mode_5d(args: argparse.Namespace, manifest: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Experiment 5D: Apples-to-apples oQ3e-mtp head-to-head (Stock k=8, Swift k=8, Stock k=16 Eq.4)."""
    import torch

    arms_req = [a.strip() for a in args.arms.split(",") if a.strip()]
    lcb_split = getattr(args, "lcb_split", "") or "c5d_lcb_hard_16"
    lcb_tasks = load_manifest_lcb_tasks(manifest, lcb_split)[: args.n_5d_lcb]
    seeds = manifest["preregistered"]["paired_seeds_k4"]

    arm_specs = {
        "stock_k8": (Path(args.stock_dir), 8, 0, manifest["checkpoints"]["stock_oq3e"]["encoding_sha"]),
        "swift_k8": (Path(args.swift_dir), 8, 0, manifest["checkpoints"]["swift_oq3e"]["encoding_sha"]),
        "stock_k16_eq4": (Path(args.stock_dir), 16, 8, manifest["checkpoints"]["stock_oq3e"]["encoding_sha"]),
        "swift_k16_eq4": (Path(args.swift_dir), 16, 8, manifest["checkpoints"]["swift_oq3e"]["encoding_sha"]),
    }

    summary_path = out_dir / "c5d_head_to_head_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    else:
        summary = {
            "mode": "5d",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "splits_sha256": manifest["splits_sha256"],
            "think_cap": args.think_cap,
            "max_new": args.max_new,
            "k_lcb": args.k_lcb,
            "arms": {},
            "comparisons": {},
        }

    for arm in arms_req:
        if arm not in arm_specs:
            raise ValueError(f"Unknown arm {arm}")
        mdir, topk, norm_k, enc_sha = arm_specs[arm]
        parity = verify_checkpoint_parity(mdir, enc_sha)
        decoder, model, fast_tok, encoder_cls, gpu_name, vram_gib = load_cuda_decoder(mdir, topk=topk, topk_norm_k=norm_k)
        summary["gpu"] = gpu_name
        summary["vram_gib"] = vram_gib

        grill_res = None
        if not getattr(args, "skip_grill", False):
            grill_res = _eval_grill_arm(decoder, fast_tok, encoder_cls, args.think_cap, args.max_new, args.batch_size, arm)
        arm_entry: Dict[str, Any] = {"parity": parity, "topk": topk, "topk_norm_k": norm_k}
        if grill_res is not None:
            arm_entry["grill"] = grill_res

        # Check kill switch before running LCB for Swift or k=16
        run_lcb = args.n_5d_lcb > 0 and (arm in ("stock_k8", "swift_k8") or args.lcb_all_arms)
        if grill_res is not None and arm == "swift_k8" and "stock_k8" in summary["arms"] and "grill" in summary["arms"]["stock_k8"]:
            cmp = compare_two_arms_grill(summary["arms"]["stock_k8"]["grill"], grill_res)
            summary["comparisons"]["swift_vs_stock_grill"] = cmp
            if cmp["net"] <= -manifest["preregistered"]["swift_kill_net_grill_losses"]:
                print(f"[5D KILL SWITCH] Swift net Grill={cmp['net']} <= -3 -> skipping LCB!", flush=True)
                arm_entry["killed_on_grill"] = True
                run_lcb = False

        if run_lcb:
            lcb_res = _eval_lcb_cached_pool(
                decoder,
                fast_tok,
                encoder_cls,
                lcb_tasks,
                k_samples=args.k_lcb,
                seeds=seeds,
                think_cap=args.think_cap,
                max_new=args.max_new,
                arm_name=arm,
                temperature=manifest["preregistered"]["sampling"]["temperature"],
                top_p=manifest["preregistered"]["sampling"]["top_p"],
                top_k=manifest["preregistered"]["sampling"]["top_k"],
            )
            arm_entry["lcb"] = lcb_res
            # Save full candidate pool separately for 5B replay!
            (out_dir / f"c5d_pool_{arm}.json").write_text(json.dumps(lcb_res, indent=2) + "\n", encoding="utf-8")

        existing = summary["arms"].get(arm, {})
        existing.update(arm_entry)
        summary["arms"][arm] = existing
        if arm != "stock_k8" and "stock_k8" in summary["arms"]:
            if grill_res is not None and "grill" in summary["arms"]["stock_k8"]:
                summary["comparisons"][f"{arm}_vs_stock_grill"] = compare_two_arms_grill(
                    summary["arms"]["stock_k8"]["grill"], grill_res
                )
            if "lcb" in arm_entry and "lcb" in summary["arms"]["stock_k8"]:
                bt = summary["arms"]["stock_k8"]["lcb"]["tasks"]
                ct = arm_entry["lcb"]["tasks"]
                w_p1 = sum(1 for b, c in zip(bt, ct) if (not b["pass1_hid"]) and c["pass1_hid"])
                l_p1 = sum(1 for b, c in zip(bt, ct) if b["pass1_hid"] and (not c["pass1_hid"]))
                w_s = sum(1 for b, c in zip(bt, ct) if (not b["S_first_pub_passK"]) and c["S_first_pub_passK"])
                l_s = sum(1 for b, c in zip(bt, ct) if b["S_first_pub_passK"] and (not c["S_first_pub_passK"]))
                summary["comparisons"][f"{arm}_vs_stock_lcb"] = {
                    "pass1_wins": w_p1,
                    "pass1_losses": l_p1,
                    "pass1_mcnemar_p": exact_mcnemar_p(w_p1, l_p1),
                    "S_wins": w_s,
                    "S_losses": l_s,
                    "S_mcnemar_p": exact_mcnemar_p(w_s, l_s),
                    "think_tokens_wilcoxon": paired_wilcoxon_summary(
                        [c["think_tokens"] for r in bt for c in r["candidates"]],
                        [c["think_tokens"] for r in ct for c in r["candidates"]],
                    ),
                }

        # Strip verbose candidate source code from top-level summary (kept in c5d_pool_*.json)
        slim = json.loads(json.dumps(summary))
        for a_val in slim["arms"].values():
            if "lcb" in a_val:
                for tr in a_val["lcb"]["tasks"]:
                    for c in tr["candidates"]:
                        c.pop("code", None)
        (out_dir / "c5d_head_to_head_summary.json").write_text(json.dumps(slim, indent=2) + "\n", encoding="utf-8")

        del decoder, model
        torch.cuda.empty_cache()

    return summary


# ---------------------------------------------------------------------------
# Mode 5B: Candidate-Blind Double-Oracle Replenishment Audit on Cached Pools
# ---------------------------------------------------------------------------
def _validate_bf_on_public(task: Any, bf_code: str) -> bool:
    pub_ok, _ = eval_lcb_public_only(task, bf_code)
    return pub_ok


def _detect_lcb_mode(task: Any) -> Tuple[str, str]:
    pub_py = task.raw.get("public_test_py", "")
    if "MODE = 'functional'" in pub_py:
        m = re.search(r"FN_NAME\s*=\s*'([^']+)'", pub_py)
        return "functional", (m.group(1) if m else "")
    return "stdin", ""


def _parse_json_probes_any(text: str, mode: str) -> List[Any]:
    body = text.split("</think>")[-1] if "</think>" in text else text
    m = re.search(r"```(?:json)?[ \t]*\r?\n(.*?)```", body, re.S | re.I)
    cand = m.group(1).strip() if m else body.strip()
    lo, hi = cand.find("["), cand.rfind("]")
    if lo != -1 and hi > lo:
        cand = cand[lo : hi + 1]
    try:
        arr = json.loads(cand)
        if isinstance(arr, list):
            if mode == "stdin":
                return [str(x) for x in arr if isinstance(x, (str, int, float))][:8]
            return [x for x in arr if isinstance(x, list)][:8]
    except Exception:
        pass
    return []


def run_probe_for_task(task: Any, code: str, probe: Any, timeout_s: float = 2.0) -> Tuple[bool, str]:
    mode, fn_name = _detect_lcb_mode(task)
    if mode == "stdin":
        ok, out, _ = run_stdin_code(code, str(probe), timeout_s=timeout_s)
        return ok, out
    if not code or not code.strip() or not fn_name:
        return False, ""
    runner = (
        "import json, sys, typing, collections, math, heapq, bisect, itertools, functools\n"
        "from typing import *\n"
        "from collections import *\n"
        "code = open(sys.argv[1], encoding='utf-8').read()\n"
        "fn_name = sys.argv[2]\n"
        "args = json.loads(sys.argv[3])\n"
        "ns = {'List': List, 'Optional': Optional, 'Dict': Dict, 'Tuple': Tuple, 'Set': Set, 'Any': Any, "
        "'defaultdict': defaultdict, 'Counter': Counter, 'deque': deque, 'math': math, 'heapq': heapq, 'bisect': bisect, 'itertools': itertools, 'functools': functools}\n"
        "exec(compile(code, 'solution.py', 'exec'), ns)\n"
        "if 'Solution' in ns and hasattr(ns['Solution'](), fn_name):\n"
        "    res = getattr(ns['Solution'](), fn_name)(*args)\n"
        "elif fn_name in ns:\n"
        "    res = ns[fn_name](*args)\n"
        "else:\n"
        "    raise RuntimeError('missing_fn')\n"
        "print(json.dumps(res, sort_keys=True, default=repr))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner, tmp_path, fn_name, json.dumps(probe)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            return False, ""
        return True, proc.stdout.strip()
    except Exception:
        return False, ""
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def run_mode_5b(args: argparse.Namespace, manifest: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Audit candidate-blind Double-Oracle replenishment (retries=0 vs retries=2) on cached pools."""
    from cached_decoder import ThinkGuard
    import torch

    pool_paths = [Path(p.strip()) for p in args.pool_files.split(",") if p.strip()]
    by_qid: Dict[str, Any] = {}
    for sname in manifest["splits"]:
        for t in load_manifest_lcb_tasks(manifest, sname):
            by_qid[str(t.raw["question_id"])] = t

    oracle_dir = Path(args.oracle_dir)
    decoder, model, fast_tok, encoder_cls, gpu_name, vram_gib = load_cuda_decoder(oracle_dir, topk=8, topk_norm_k=0)

    pools_data = []
    target_qids = []
    for pp in pool_paths:
        d = json.loads(pp.read_text(encoding="utf-8"))
        pools_data.append((pp.stem, d))
        for tr in d["tasks"]:
            if tr["n_pub_pass"] > 0 and tr["qid"] not in target_qids:
                target_qids.append(tr["qid"])

    print(f"[5B] Synthesizing candidate-blind double-oracles for {len(target_qids)} public-passing tasks...", flush=True)
    oracle_cache: Dict[str, Dict[str, Any]] = {}
    for idx, qid in enumerate(target_qids):
        tk = by_qid[qid]
        mode, fn_name = _detect_lcb_mode(tk)
        p_txt = format_lcb_prompt(tk)
        bf_pid = encode_prompt_text(fast_tok, encoder_cls, p_txt, system_prompt=BF_SYSTEM_PROMPT)
        if mode == "functional":
            adv_sys = (
                f"You are an adversarial test generator for Python method `{fn_name}`. Output ONLY a JSON array "
                f"of 6 small argument lists (each element is a JSON list of positional args for `{fn_name}`) "
                f"targeting edge cases, ties, zeros, duplicates, and boundaries."
            )
        else:
            adv_sys = ADV_SYSTEM_PROMPT
        adv_pid = encode_prompt_text(fast_tok, encoder_cls, p_txt, system_prompt=adv_sys)

        t0 = time.monotonic()
        base_gens = decoder.generate_sample_batch(
            [bf_pid, bf_pid, adv_pid],
            max_new_tokens=1536,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seeds=[7001 + idx * 10, 7002 + idx * 10, 7009 + idx * 10],
            guards=[ThinkGuard(in_think=True, cap=768, reserve=768) for _ in range(3)],
        )
        base_wall = time.monotonic() - t0
        bf_codes_base = [extract_py_block(fast_tok._enc.decode(base_gens[i]["gen_ids"])) for i in (0, 1)]
        llm_probes = _parse_json_probes_any(fast_tok._enc.decode(base_gens[2]["gen_ids"]), mode)
        if mode == "functional":
            import functional_fuzzer as FF
            adv_probes = FF.filter_and_merge_functional_probes(
                tk.raw.get("starter_file", ""),
                tk.raw.get("public_cases", []),
                llm_probes=llm_probes,
                max_probes=16,
            )
        else:
            adv_probes = llm_probes
        valid_base = [c for c in bf_codes_base if _validate_bf_on_public(tk, c)]

        repl_wall = 0.0
        valid_repl = list(valid_base)
        if len(valid_base) == 1:
            t1 = time.monotonic()
            repl_gens = decoder.generate_sample_batch(
                [bf_pid, bf_pid],
                max_new_tokens=1536,
                temperature=0.75,
                top_p=0.95,
                top_k=20,
                seeds=[7003 + idx * 10, 7004 + idx * 10],
                guards=[ThinkGuard(in_think=True, cap=768, reserve=768) for _ in range(2)],
            )
            repl_wall = time.monotonic() - t1
            for g in repl_gens:
                c = extract_py_block(fast_tok._enc.decode(g["gen_ids"]))
                if _validate_bf_on_public(tk, c):
                    valid_repl.append(c)
                    if len(valid_repl) >= 2:
                        break

        def build_agreed_oracles(bf_list: List[str]) -> List[Tuple[Any, str]]:
            if len(bf_list) < 2:
                return []
            agreed = []
            for inp in adv_probes:
                ok0, out0 = run_probe_for_task(tk, bf_list[0], inp, timeout_s=1.5)
                ok1, out1 = run_probe_for_task(tk, bf_list[1], inp, timeout_s=1.5)
                if ok0 and ok1 and out0 == out1:
                    agreed.append((inp, out0))
            return agreed

        agreed_r0 = build_agreed_oracles(valid_base)
        agreed_r2 = build_agreed_oracles(valid_repl)
        oracle_cache[qid] = {
            "mode": mode,
            "n_adv_probes": len(adv_probes),
            "valid_bfs_r0": len(valid_base),
            "valid_bfs_r2": len(valid_repl),
            "agreed_probes_r0": len(agreed_r0),
            "agreed_probes_r2": len(agreed_r2),
            "base_wall_s": round(base_wall, 2),
            "repl_wall_s": round(repl_wall, 2),
            "_agreed_r0": agreed_r0,
            "_agreed_r2": agreed_r2,
        }
        print(
            f"  [5B {idx+1}/{len(target_qids)} {qid} ({mode})] valid_bfs: r0={len(valid_base)} -> r2={len(valid_repl)} | "
            f"agreed_probes: r0={len(agreed_r0)} -> r2={len(agreed_r2)} | wall={base_wall:.1f}s+{repl_wall:.1f}s",
            flush=True,
        )

    pool_audits = {}
    for pname, pdata in pools_data:
        def score_policy(use_repl: bool) -> Dict[str, Any]:
            n_pub_tasks = 0
            n_valid2 = 0
            tp_total, tp_false_rej = 0, 0
            fp_total, fp_caught = 0, 0
            s_before, s_after = 0, 0
            wins, losses = 0, 0
            oracle_wall_total = 0.0
            for tr in pdata["tasks"]:
                pub_cands = [c for c in tr["candidates"] if c["pub_ok"]]
                if not pub_cands:
                    continue
                n_pub_tasks += 1
                tk = by_qid[tr["qid"]]
                oc = oracle_cache[tr["qid"]]
                oracle_wall_total += oc["base_wall_s"] + (oc["repl_wall_s"] if use_repl else 0.0)
                vbfs = oc["valid_bfs_r2"] if use_repl else oc["valid_bfs_r0"]
                agreed = oc["_agreed_r2"] if use_repl else oc["_agreed_r0"]
                if vbfs >= 2:
                    n_valid2 += 1
                base_pick = pub_cands[0]
                s_before += int(base_pick["hid_ok"])
                survivors = []
                for c in pub_cands:
                    rejected = False
                    for (inp, exp_out) in agreed:
                        ok_c, out_c = run_probe_for_task(tk, c["code"], inp, timeout_s=1.5)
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
                "tp_false_rej_rate": round(tp_false_rej / max(1, tp_total), 4),
                "tp_false_rej_cp95_ub": clopper_pearson_upper(tp_false_rej, tp_total, 0.05),
                "S_before": s_before,
                "S_after": s_after,
                "wins": wins,
                "losses": losses,
                "mcnemar_p": exact_mcnemar_p(wins, losses),
                "oracle_wall_s": round(oracle_wall_total, 1),
            }

        r0 = score_policy(False)
        r2 = score_policy(True)
        pool_audits[pname] = {"retries_0": r0, "retries_2": r2}
        print(
            f"[5B AUDIT {pname}] valid_bfs=2: {r0['valid_bfs_2_count']}/{r0['n_pub_tasks']} -> {r2['valid_bfs_2_count']}/{r2['n_pub_tasks']} | "
            f"FP_caught: {r0['fp_caught']}/{r0['fp_total']} -> {r2['fp_caught']}/{r2['fp_total']} | "
            f"TP_false_rej: {r0['tp_false_rej']}/{r0['tp_total']} (UB95={r0['tp_false_rej_cp95_ub']}) -> "
            f"{r2['tp_false_rej']}/{r2['tp_total']} (UB95={r2['tp_false_rej_cp95_ub']}) | "
            f"S: {r0['S_before']} -> r0:{r0['S_after']} r2:{r2['S_after']}",
            flush=True,
        )

    clean_cache = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in oracle_cache.items()}
    summary = {
        "mode": "5b",
        "gpu": gpu_name,
        "vram_gib": vram_gib,
        "oracle_dir": str(oracle_dir),
        "pools": pool_audits,
        "per_task_oracles": clean_cache,
    }
    (out_dir / "c5b_double_oracle_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    del decoder, model
    torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Offline Self-Test
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    assert exact_mcnemar_p(6, 0) <= 0.032, exact_mcnemar_p(6, 0)
    assert exact_mcnemar_p(1, 0) == 1.0
    assert abs(clopper_pearson_upper(0, 10, 0.05) - 0.258866) < 1e-4, clopper_pearson_upper(0, 10, 0.05)
    assert clopper_pearson_upper(0, 59, 0.05) < 0.05
    w = paired_wilcoxon_summary([100, 200, 300, 400, 500, 600], [50, 100, 150, 200, 250, 300])
    assert abs(w["pct_change_mean"] - (-50.0)) < 1e-6 and w["p_approx"] < 0.05, w
    assert normalized_ast_hash("x = 1\n# comment\ny = x + 2\n") == normalized_ast_hash("x=1\ny=x+2")
    assert normalized_ast_hash("def broken(:\n") is None
    assert extract_py_block("<think>plan</think>\n```python\nprint(42)\n```") == "print(42)"
    assert parse_json_str_list('```json\n["1 2\\n", "0 0\\n"]\n```') == ["1 2\n", "0 0\n"]
    ok, out, _ = run_stdin_code("print(sum(map(int, input().split())))", "3 4\n")
    assert ok and out == "7"
    # Verify manifest exists and has valid disjoint splits
    m = json.loads(MANIFEST_DEFAULT.read_text(encoding="utf-8"))
    all_ids = sum(m["splits"].values(), [])
    assert len(all_ids) == len(set(all_ids)) == 44, len(all_ids)
    # Verify Eq. 4 alpha scaling invariant (top-8 weights sum to 1.0, top-16 sum in [1, 2])
    try:
        import torch
        import qwen4_cuda_trunk as T
        cfg = T.TrunkConfig(topk=16, topk_norm_k=8)
        probs = torch.softmax(torch.randn(4, 256), dim=-1)
        tw, _ = torch.topk(probs, cfg.topk, dim=-1)
        tw_eq4 = tw / tw[:, :cfg.topk_norm_k].sum(-1, keepdim=True)
        assert torch.allclose(tw_eq4[:, :8].sum(-1), torch.ones(4), atol=1e-5)
        assert (tw_eq4.sum(-1) >= 1.0).all() and (tw_eq4.sum(-1) <= 2.0).all()
    except ImportError:
        pass
    print("C5_SELF_TEST_OK")
    return 0


def task_io_mode(task: Any) -> str:
    return _detect_lcb_mode(task)[0]


LADDER_MANIFEST_DEFAULT = REPO / "tools" / "rsi_structural_dsl" / "c5_m3pro_ladder_manifest_2026-12-30.json"


def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign #5 Turnkey Harness (5A/5B/5C/5D + Native M3 Pro HTTP modes)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--mode",
        choices=("5a", "5b", "5c", "5d", "m3pro-grill", "m3pro-ladder", "m3pro-5b"),
        default="5d",
    )
    ap.add_argument("--manifest", default=str(MANIFEST_DEFAULT))
    ap.add_argument("--ladder-manifest", default=str(LADDER_MANIFEST_DEFAULT))
    ap.add_argument("--out-dir", default="/content/c5_out")
    # Model dirs (CUDA oQ3e)
    ap.add_argument("--stock-dir", default="/content/hf_models/qwen4_oq3e")
    ap.add_argument("--swift-dir", default="/content/hf_models/swift_qwen4_oq3e")
    ap.add_argument("--oracle-dir", default="/content/hf_models/swift_qwen4_oq3e")
    # 5A
    ap.add_argument("--budgets", default="768:1280,768:2816,2048:4096,4096:6144")
    ap.add_argument("--n-5a", type=int, default=8)
    # 5D
    ap.add_argument("--arms", default="stock_k8,swift_k8,stock_k16_eq4")
    ap.add_argument("--think-cap", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--n-5d-lcb", type=int, default=16)
    ap.add_argument("--k-lcb", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lcb-all-arms", action="store_true")
    ap.add_argument("--skip-grill", action="store_true")
    ap.add_argument("--lcb-split", default="")
    ap.add_argument("--tag", default="")
    # 5B
    ap.add_argument("--pool-files", default="")
    # 5C & Native M3 Pro HTTP modes
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model-id", default="qwen4-35b-a3b-turbo")
    ap.add_argument("--batch-widths", default="1,2,4,8")
    ap.add_argument("--batch-api", choices=("auto", "n", "concurrent"), default="auto")
    ap.add_argument("--c5c-max-tokens", type=int, default=512)
    ap.add_argument("--ignore-swap-abort", action="store_true")
    ap.add_argument("--strata", default="medium,hard")
    ap.add_argument("--n-per-stratum", type=int, default=8)
    ap.add_argument("--k-ladder", type=int, default=1)
    ap.add_argument("--confirm-sealed", action="store_true")
    ap.add_argument("--max-probes", type=int, default=16)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    if args.mode == "5c":
        run_mode_5c(args, out_dir)
    elif args.mode == "5a":
        run_mode_5a(args, manifest, out_dir)
    elif args.mode == "5d":
        run_mode_5d(args, manifest, out_dir)
    elif args.mode == "5b":
        run_mode_5b(args, manifest, out_dir)
    elif args.mode == "m3pro-grill":
        import m3pro_http_runner as M3
        M3.run_http_grill(
            c5_mod=sys.modules[__name__],
            url=args.url,
            model_id=args.model_id,
            out_dir=out_dir,
            max_tokens=args.max_new,
            think_cap_ref=args.think_cap,
            ignore_swap_abort=args.ignore_swap_abort,
        )
    elif args.mode == "m3pro-ladder":
        import m3pro_http_runner as M3
        l_manifest = json.loads(Path(args.ladder_manifest).read_text(encoding="utf-8"))
        M3.run_http_ladder(
            c5_mod=sys.modules[__name__],
            ladder_manifest=l_manifest,
            url=args.url,
            model_id=args.model_id,
            out_dir=out_dir,
            k_samples=args.k_ladder,
            n_per_stratum=args.n_per_stratum,
            strata=[s.strip() for s in args.strata.split(",") if s.strip()],
            confirm_sealed=args.confirm_sealed,
            ignore_swap_abort=args.ignore_swap_abort,
        )
    elif args.mode == "m3pro-5b":
        import m3pro_http_runner as M3
        pfs = [Path(x.strip()) for x in args.pool_files.split(",") if x.strip()]
        if not pfs:
            raise SystemExit("--pool-files is required for --mode m3pro-5b")
        M3.run_http_5b(
            c5_mod=sys.modules[__name__],
            pool_files=pfs,
            url=args.url,
            model_id=args.model_id,
            out_dir=out_dir,
            max_probes=args.max_probes,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
