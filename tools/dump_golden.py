#!/opt/homebrew/Cellar/omlx/0.8.6rc1/libexec/bin/python
"""Generate Milestone B1 64-token greedy oracle reference (`golden_ref/`) via stock oMLX (mtp=off)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np


DEFAULT_MODEL = os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp")
DEFAULT_HOLDOUT = os.environ.get("QWEN4_HOLDOUT_PATH", "./holdout_v1/qwen4_holdout_v1.json")
DEFAULT_OUT = os.environ.get("QWEN4_GOLDEN_DIR", "./golden_ref")

SHORT_SMOKE_PROMPT = {
    "id": "short_smoke_01",
    "messages": [
        {
            "role": "user",
            "content": "Write a Python function to compute the 10th Fibonacci number and print the result.",
        }
    ],
}


def memory_free_percent() -> int:
    out = subprocess.check_output(["memory_pressure"], text=True, timeout=5)
    m = re.search(r"System-wide memory free percentage:\s+(\d+)%", out)
    if not m:
        raise RuntimeError(f"Could not parse memory_pressure output:\n{out}")
    return int(m[1])


def swap_used_mib() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, timeout=5)
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return 0.0
    val = float(m[1])
    return val * 1024.0 if m[2] == "G" else val


def vm_pageouts() -> int:
    out = subprocess.check_output(["vm_stat"], text=True, timeout=5)
    m = re.search(r"Pageouts:\s+(\d+)", out)
    return int(m[1]) if m else 0


def rss_mib() -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True, timeout=5).strip()
    return int(out) / 1024.0 if out else 0.0


def dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def check_guards(min_free_observed: list[int], label: str) -> tuple[int, float]:
    free_pct = memory_free_percent()
    min_free_observed[0] = min(min_free_observed[0], free_pct)
    swap = swap_used_mib()
    if free_pct < 18:
        raise RuntimeError(f"Guard stop at {label}: free_percent={free_pct}% < 18%")
    return free_pct, swap


def load_stock_omlx_model(model_path: str):
    """Load qwen4-oq3e-text-mtp with stock oMLX loader (`mtp=off`, `PLE=mmap`)."""
    import mlx_vlm
    from omlx.engine import vlm as omlx_vlm
    from omlx.model_settings import ModelSettings
    from omlx.utils.model_loading import (
        materialize_lazy_state,
        maybe_apply_pre_load_patches,
    )

    settings = ModelSettings(qwen4_ple_ssd_offload=True, mtp_enabled=False)
    maybe_apply_pre_load_patches(
        model_path,
        model_settings=settings,
        for_vlm=True,
    )
    model_dir = Path(model_path)
    with (
        omlx_vlm._strip_vision_config_if_orphaned(model_dir),
        omlx_vlm._force_qwen4_exp_sanitize_on_load(model_dir),
    ):
        loaded_model, processor = mlx_vlm.load(
            model_path,
            trust_remote_code=True,
            lazy=True,
        )
    materialize_lazy_state(loaded_model)
    lm = getattr(loaded_model, "language_model", loaded_model)
    return loaded_model, lm, processor


def format_prompt_ids(processor: Any, messages: list[dict[str, str]]) -> tuple[str, np.ndarray]:
    tok = getattr(processor, "tokenizer", processor)
    formatted = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(formatted, add_special_tokens=False)
    return formatted, np.asarray(ids, dtype=np.int32)


def prefill_model(lm: Any, prompt_ids: np.ndarray, prefill_step: int = 512) -> tuple[list[Any], mx.array]:
    caches = lm.make_cache()
    tokens = mx.array(prompt_ids[None, :], dtype=mx.int32)
    hook = lm.prefetch_ple if hasattr(lm, "prefetch_ple") and lm.ple_gathers_ahead() else None
    last_logits = None
    while tokens.shape[1] > 0:
        n = min(prefill_step, int(tokens.shape[1]))
        cur = tokens[:, :n]
        if hook is not None and tokens.shape[1] > n:
            hook(tokens[:, n : 2 * n], cur)
        out = lm(cur, cache=caches)
        last_logits = out.logits[:, -1, :].astype(mx.float32)
        mx.eval(last_logits, *[c.state for c in caches])
        mx.clear_cache()
        tokens = tokens[:, n:]
    assert last_logits is not None
    return caches, last_logits[0]


def hc_residual_tensor(hidden_states: mx.array, write: Any) -> mx.array:
    from mlx_vlm.models.qwen4_exp.language import _hc_write

    if write is None:
        return hidden_states
    return _hc_write(hidden_states, *write)


def run_step0_traced(lm: Any, caches: list[Any], tok_id: int) -> dict[str, np.ndarray]:
    """Run decode step 0 (`M=1`) layer-by-layer and capture exact post-layer states."""
    from mlx_vlm.models.qwen4_exp import language as q4_lang
    from mlx_vlm.models.qwen3_5 import language as q35_lang

    core = lm.model
    inputs = mx.array([[tok_id]], dtype=mx.int32)
    raw_embed = core.embed_tokens(inputs)
    hidden_states = mx.tile(raw_embed, (1, 1, core.args.hc_count))
    mx.eval(raw_embed, hidden_states)

    out: dict[str, np.ndarray] = {
        "step0_embed": np.asarray(raw_embed[0, 0].astype(mx.float32)),
        "step0_post_embed": np.asarray(hidden_states[0, 0].astype(mx.float32)),
    }

    fa_mask = q4_lang._create_qwen3_5_attention_mask(hidden_states, caches[core.fa_idx])
    ssm_mask = q35_lang._create_qwen3_5_ssm_mask(hidden_states, caches[core.ssm_idx])
    defer_write = q4_lang.hc_fused.write_enabled()

    if inputs is not None:
        for index in core._ple_layer_ids:
            core.layers[index]["ple"].ple_embedding.schedule_host_inputs(inputs, caches[index])

    write = None
    for index, (layer, layer_cache) in enumerate(zip(core.layers, caches)):
        layer_mask = ssm_mask if layer.is_linear else fa_mask
        hidden_states = layer(
            hidden_states,
            inputs,
            mask=layer_mask,
            cache=layer_cache,
            position_ids=None,
            gdn_sink=None,
            target_verify=False,
            write=write,
            defer_write=defer_write,
            attention_sink=None,
        )
        if defer_write:
            hidden_states, write = hidden_states[0], hidden_states[1:]
        canon = hc_residual_tensor(hidden_states, write).astype(mx.float32)
        mx.eval(canon)
        out[f"step0_layer_out_{index:02d}"] = np.asarray(canon[0, 0])

    if write is not None:
        mixed, hidden_states = core.hyper_connection_mixer(
            hidden_states, target_verify=False, write=write
        )
    else:
        mixed = core.hyper_connection_mixer(hidden_states, target_verify=False)

    logits = lm.lm_head(mixed).astype(mx.float32)
    mx.eval(mixed, logits, *[c.state for c in caches])
    out["step0_final_mixed"] = np.asarray(mixed[0, 0].astype(mx.float32))
    out["step0_logits"] = np.asarray(logits[0, 0])
    return out


def capture_subblocks(
    lm: Any,
    prompt_ids: np.ndarray,
    tok_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    """Capture sub-block oracle tensors on layers 0 (GDN), 1 (GDN+PLE), and 3 (QSA)."""
    from mlx_vlm.models.qwen4_exp import language as q4_lang
    from mlx_vlm.models.qwen3_5 import language as q35_lang

    caches, _ = prefill_model(lm, prompt_ids)
    core = lm.model
    inputs = mx.array(tok_ids[None, :], dtype=mx.int32)
    hidden_states = mx.tile(core.embed_tokens(inputs), (1, 1, core.args.hc_count))
    fa_mask = q4_lang._create_qwen3_5_attention_mask(hidden_states, caches[core.fa_idx])
    ssm_mask = q35_lang._create_qwen3_5_ssm_mask(hidden_states, caches[core.ssm_idx])
    defer_write = q4_lang.hc_fused.write_enabled()

    if inputs is not None:
        for index in core._ple_layer_ids:
            core.layers[index]["ple"].ple_embedding.schedule_host_inputs(inputs, caches[index])

    data: dict[str, np.ndarray] = {"tok_ids": np.asarray(tok_ids, dtype=np.int32)}
    write = None

    for index in range(4):
        layer = core.layers[index]
        layer_cache = caches[index]
        layer_mask = ssm_mask if layer.is_linear else fa_mask

        if index in (0, 1, 3):
            in_canon = hc_residual_tensor(hidden_states, write).astype(mx.float32)
            mx.eval(in_canon)
            data[f"l{index}_in"] = np.asarray(in_canon[0])

        if index == 0:
            data["l0_gdn_conv_before"] = (
                np.asarray(layer_cache[0].astype(mx.float32))
                if layer_cache[0] is not None
                else np.empty((0,), dtype=np.float32)
            )
            data["l0_gdn_rec_before"] = (
                np.asarray(layer_cache[1].astype(mx.float32))
                if layer_cache[1] is not None
                else np.empty((0,), dtype=np.float32)
            )
        elif index == 1:
            data["l1_ple_input_ids"] = np.asarray(inputs[0], dtype=np.int32)
            data["l1_ple_conv_before"] = (
                np.asarray(layer_cache[2].astype(mx.float32))
                if layer_cache[2] is not None
                else np.empty((0,), dtype=np.float32)
            )
            data["l1_ple_hist_before"] = (
                np.asarray(layer_cache[3], dtype=np.int64)
                if layer_cache[3] is not None
                else np.empty((0,), dtype=np.int64)
            )
        elif index == 3:
            data["l3_qsa_offset_before"] = np.asarray([layer_cache.offset], dtype=np.int32)
            if layer_cache.keys is not None:
                k_cur = layer_cache.keys[..., : layer_cache.offset, :].astype(mx.float32)
                v_cur = layer_cache.values[..., : layer_cache.offset, :].astype(mx.float32)
                mx.eval(k_cur, v_cur)
                data["l3_qsa_k_before"] = np.asarray(k_cur)
                data["l3_qsa_v_before"] = np.asarray(v_cur)
            if layer_cache.index_keys is not None:
                ik = layer_cache.index_keys.astype(mx.float32)
                ip = layer_cache.index_position_ids
                mx.eval(ik, ip)
                data["l3_qsa_idx_k_before"] = np.asarray(ik)
                data["l3_qsa_idx_pos_before"] = np.asarray(ip)

        if index in (0, 1, 3):
            if "ple" in layer:
                if write is not None:
                    hidden_states = q4_lang._hc_write(hidden_states, *write)
                    write = None
                ple_out = layer["ple"](hidden_states, inputs, layer_cache, layer_mask, target_verify=False)
                hidden_states = hidden_states + ple_out
                mx.eval(ple_out, hidden_states)
                data[f"l{index}_ple_out"] = np.asarray(ple_out[0].astype(mx.float32))
                data[f"l{index}_post_ple"] = np.asarray(hidden_states[0].astype(mx.float32))

            mixed_a, hyper_a, w_a = layer["attn_hyper_connection"](
                hidden_states, target_verify=False, write=write
            )
            if layer.is_linear:
                branch_a = layer["linear_attn"](mixed_a, mask=layer_mask, cache=layer_cache)
            else:
                branch_a = layer["self_attn"](
                    mixed_a,
                    mask=layer_mask,
                    cache=layer_cache,
                    position_ids=None,
                    target_verify=False,
                )
            mixed_m, hyper_m, w_m = layer["mlp_hyper_connection"](
                hyper_a, target_verify=False, write=(branch_a, w_a)
            )
            mlp = layer["mlp"]
            # Capture exact router gates / top-8 / MoE output matching Qwen3_5MoeSparseMoeBlock
            gates_raw = mlp.gate(mixed_m)
            gates_sm = mx.softmax(gates_raw, axis=-1, precise=True)
            inds = mx.argpartition(gates_sm, kth=-mlp.top_k, axis=-1)[..., -mlp.top_k :]
            scores = mx.take_along_axis(gates_sm, inds, axis=-1)
            if mlp.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            branch_m = mlp(mixed_m)

            if defer_write:
                hidden_states = hyper_m
                write = (branch_m, w_m)
            else:
                hidden_states = q4_lang._hc_write(hyper_m, branch_m, w_m)
                write = None
            out_canon = hc_residual_tensor(hidden_states, write).astype(mx.float32)
            mx.eval(
                mixed_a,
                hyper_a,
                w_a,
                branch_a,
                mixed_m,
                hyper_m,
                w_m,
                gates_raw,
                inds,
                scores,
                branch_m,
                out_canon,
            )
            data[f"l{index}_attn_hc_mixed"] = np.asarray(mixed_a[0].astype(mx.float32))
            data[f"l{index}_attn_hc_hyper"] = np.asarray(hyper_a[0].astype(mx.float32))
            data[f"l{index}_attn_hc_w"] = np.asarray(w_a[0].astype(mx.float32))
            data[f"l{index}_attn_out"] = np.asarray(branch_a[0].astype(mx.float32))
            data[f"l{index}_mlp_hc_mixed"] = np.asarray(mixed_m[0].astype(mx.float32))
            data[f"l{index}_mlp_hc_hyper"] = np.asarray(hyper_m[0].astype(mx.float32))
            data[f"l{index}_mlp_hc_w"] = np.asarray(w_m[0].astype(mx.float32))
            data[f"l{index}_moe_router_logits"] = np.asarray(gates_raw[0].astype(mx.float32))
            data[f"l{index}_moe_topk_idx"] = np.asarray(inds[0], dtype=np.int32)
            data[f"l{index}_moe_topk_w"] = np.asarray(scores[0].astype(mx.float32))
            data[f"l{index}_moe_out"] = np.asarray(branch_m[0].astype(mx.float32))
            data[f"l{index}_out"] = np.asarray(out_canon[0])

            if index == 0:
                c_after = layer_cache[0].astype(mx.float32)
                r_after = layer_cache[1].astype(mx.float32)
                mx.eval(c_after, r_after)
                data["l0_gdn_conv_after"] = np.asarray(c_after)
                data["l0_gdn_rec_after"] = np.asarray(r_after)
        else:
            hidden_states = layer(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=layer_cache,
                position_ids=None,
                gdn_sink=None,
                target_verify=False,
                write=write,
                defer_write=defer_write,
                attention_sink=None,
            )
            if defer_write:
                hidden_states, write = hidden_states[0], hidden_states[1:]
            mx.eval(hidden_states)

    mx.clear_cache()
    return data


def generate_uninstrumented(lm: Any, prompt_ids: np.ndarray, num_steps: int = 64) -> np.ndarray:
    caches, last_logits = prefill_model(lm, prompt_ids)
    tok = int(mx.argmax(last_logits).item())
    gen = [tok]
    for _ in range(num_steps - 1):
        out = lm(mx.array([[tok]], dtype=mx.int32), cache=caches)
        logits = out.logits[0, -1, :].astype(mx.float32)
        tok = int(mx.argmax(logits).item())
        gen.append(tok)
        mx.eval(logits, *[c.state for c in caches])
    mx.clear_cache()
    return np.asarray(gen, dtype=np.int32)


def dump_prompt(
    lm: Any,
    processor: Any,
    out_dir: Path,
    prompt_id: str,
    formatted_text: str,
    prompt_ids: np.ndarray,
    num_steps: int,
    min_free_observed: list[int],
) -> tuple[np.ndarray, dict[str, Any]]:
    pdir = out_dir / prompt_id
    pdir.mkdir(parents=True, exist_ok=True)
    tok = getattr(processor, "tokenizer", processor)

    caches, prefill_logits = prefill_model(lm, prompt_ids)
    mx.eval(prefill_logits)

    def top16_from_logits(vec: mx.array) -> tuple[np.ndarray, np.ndarray]:
        inds = mx.argpartition(vec, kth=-16)[-16:]
        vals = vec[inds]
        mx.eval(inds, vals)
        inds_np = np.asarray(inds, dtype=np.int32)
        vals_np = np.asarray(vals, dtype=np.float32)
        order = np.argsort(-vals_np, kind="stable")
        return inds_np[order], vals_np[order]

    top16_ids = np.zeros((num_steps, 16), dtype=np.int32)
    top16_logits = np.zeros((num_steps, 16), dtype=np.float32)

    cur_tok = int(mx.argmax(prefill_logits).item())
    gen_ids = [cur_tok]
    top16_ids[0], top16_logits[0] = top16_from_logits(prefill_logits)

    np.save(pdir / "prompt_ids.npy", prompt_ids)
    np.save(pdir / "prefill_last_logits.npy", np.asarray(prefill_logits, dtype=np.float32))

    # Step 0 traced (feeding gen_ids[0] into fresh decode step 0)
    step0_tensors = run_step0_traced(lm, caches, cur_tok)
    for k, arr in step0_tensors.items():
        np.save(pdir / f"{k}.npy", arr)

    step0_logits_mx = mx.array(step0_tensors["step0_logits"])
    cur_tok = int(np.argmax(step0_tensors["step0_logits"]))
    gen_ids.append(cur_tok)
    top16_ids[1], top16_logits[1] = top16_from_logits(step0_logits_mx)

    # Remaining steps 2..63
    for step_idx in range(2, num_steps):
        out = lm(mx.array([[cur_tok]], dtype=mx.int32), cache=caches)
        logits = out.logits[0, -1, :].astype(mx.float32)
        mx.eval(logits, *[c.state for c in caches])
        top16_ids[step_idx], top16_logits[step_idx] = top16_from_logits(logits)
        cur_tok = int(mx.argmax(logits).item())
        gen_ids.append(cur_tok)
        if step_idx % 16 == 0:
            check_guards(min_free_observed, f"{prompt_id}:step_{step_idx}")

    gen_arr = np.asarray(gen_ids, dtype=np.int32)
    np.save(pdir / "generated_ids.npy", gen_arr)
    np.savez(pdir / "all_steps_top16.npz", top16_ids=top16_ids, top16_logits=top16_logits)

    if prompt_id == "short_smoke_01":
        sb1 = capture_subblocks(lm, prompt_ids, gen_arr[:1])
        np.savez(pdir / "subblocks_m1.npz", **sb1)
        sb4 = capture_subblocks(lm, prompt_ids, gen_arr[:4])
        np.savez(pdir / "subblocks_m4.npz", **sb4)

    free_pct, swap = check_guards(min_free_observed, f"{prompt_id}:done")
    decoded = tok.decode(gen_arr.tolist(), skip_special_tokens=False)
    meta = {
        "prompt_id": prompt_id,
        "prompt_len": int(len(prompt_ids)),
        "formatted_sha256": hashlib.sha256(formatted_text.encode("utf-8")).hexdigest(),
        "num_steps": num_steps,
        "generated_ids": gen_arr.tolist(),
        "decoded_preview": decoded[:300],
        "shapes": {
            "step0_embed": list(step0_tensors["step0_embed"].shape),
            "step0_post_embed": list(step0_tensors["step0_post_embed"].shape),
            "step0_layer_out": list(step0_tensors["step0_layer_out_00"].shape),
            "step0_final_mixed": list(step0_tensors["step0_final_mixed"].shape),
            "step0_logits": list(step0_tensors["step0_logits"].shape),
        },
        "free_percent": free_pct,
        "swap_mib": swap,
        "rss_mib": round(rss_mib(), 1),
    }
    (pdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    mx.clear_cache()
    return gen_arr, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--holdout", default=DEFAULT_HOLDOUT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--num-steps", type=int, default=64)
    ap.add_argument("--verify-determinism", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_free = memory_free_percent()
    init_swap = swap_used_mib()
    init_po = vm_pageouts()
    if init_free < 40:
        raise RuntimeError(f"Preflight failed: free_percent={init_free}% < 40%")
    min_free_observed = [init_free]

    holdout = json.loads(Path(args.holdout).read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in holdout["cold_tasks"]}
    prompt_specs = [
        SHORT_SMOKE_PROMPT,
        {"id": "code_1k_01", "messages": by_id["code_1k_01"]["messages"]},
        {"id": "reason_1k_01", "messages": by_id["reason_1k_01"]["messages"]},
        {"id": "tool_1k_01", "messages": by_id["tool_1k_01"]["messages"]},
    ]

    t0 = time.monotonic()
    _, lm, processor = load_stock_omlx_model(args.model)
    load_s = time.monotonic() - t0

    ple_layer = lm.model.layers[1].ple
    ple_cls = type(ple_layer.ple_embedding.ngram_embedding).__name__
    ple_gathers_ahead = bool(lm.ple_gathers_ahead())
    print(f"[B1] loaded stock oMLX model in {load_s:.2f}s ple_cls={ple_cls} ple_gathers_ahead={ple_gathers_ahead} rss={rss_mib():.1f} MiB", flush=True)

    formatted_prompts = []
    for spec in prompt_specs:
        fmt_text, pids = format_prompt_ids(processor, spec["messages"])
        formatted_prompts.append((spec["id"], fmt_text, pids))

    run1_ids: dict[str, np.ndarray] = {}
    metas: dict[str, dict[str, Any]] = {}
    peak_rss = rss_mib()
    for pid, fmt_text, pids in formatted_prompts:
        gen_arr, meta = dump_prompt(
            lm, processor, out_dir, pid, fmt_text, pids, args.num_steps, min_free_observed
        )
        run1_ids[pid] = gen_arr
        metas[pid] = meta
        peak_rss = max(peak_rss, meta["rss_mib"])
        print(f"[B1] dumped {pid}: prompt_len={len(pids)} gen[:8]={gen_arr[:8].tolist()} free={meta['free_percent']}% rss={meta['rss_mib']} MiB", flush=True)

    determinism = {}
    if args.verify_determinism:
        for pid, _, pids in formatted_prompts:
            run2 = generate_uninstrumented(lm, pids, num_steps=args.num_steps)
            exact = bool(np.array_equal(run1_ids[pid], run2))
            peak_rss = max(peak_rss, rss_mib())
            if not exact:
                raise RuntimeError(
                    f"Determinism mismatch on {pid}:\nrun1={run1_ids[pid].tolist()}\nrun2={run2.tolist()}"
                )
            determinism[pid] = {"exact_match": exact, "num_tokens": int(len(run2))}
            print(f"[B1] determinism PASS {pid}: 64/64 exact", flush=True)

    total_bytes = dir_size_bytes(out_dir)
    if total_bytes >= 2 * 1024**3:
        raise RuntimeError(f"golden_ref exceeded 2 GiB: {total_bytes}")

    summary = {
        "model": args.model,
        "load_s": round(load_s, 2),
        "ple_embedding_class": ple_cls,
        "ple_gathers_ahead": ple_gathers_ahead,
        "determinism_verified": args.verify_determinism,
        "determinism": determinism,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024**2), 2),
        "init_free_percent": init_free,
        "min_free_percent": min_free_observed[0],
        "init_swap_mib": init_swap,
        "end_swap_mib": swap_used_mib(),
        "pageouts_delta": vm_pageouts() - init_po,
        "peak_rss_mib": round(peak_rss, 1),
        "prompts": metas,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[B1] COMPLETE size={summary['total_mib']} MiB min_free={summary['min_free_percent']}% swap_delta={summary['end_swap_mib'] - init_swap:.2f} MiB po_delta={summary['pageouts_delta']} peak_rss={summary['peak_rss_mib']} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
