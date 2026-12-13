#!/opt/homebrew/Cellar/omlx/0.8.6rc1/libexec/bin/python
"""Generate FP32-activation greedy oracle reference (`golden_ref_fp32/`) from stock oMLX (`mtp=off`, `PLE=mmap`)."""

from __future__ import annotations

import os
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.utils as mu
import numpy as np

import dump_golden as dg


OUT_DIR = Path(os.environ.get("QWEN4_GOLDEN_FP32_DIR", "./golden_ref_fp32"))
BF16_DIR = Path(os.environ.get("QWEN4_GOLDEN_DIR", "./golden_ref"))
PROMPTS = ["short_smoke_01", "reason_1k_01", "code_1k_01", "tool_1k_01"]


def cast_model_to_fp32(lm) -> None:
    flat = []
    for k, v in mu.tree_flatten(lm.parameters()):
        if isinstance(v, mx.array) and v.dtype == mx.bfloat16:
            flat.append((k, v.astype(mx.float32)))
        else:
            flat.append((k, v))
    lm.update(mu.tree_unflatten(flat))
    try:
        emb = lm.model.layers[1].ple.ple_embedding.ngram_embedding
        if hasattr(emb, "weight_scale"):
            emb.weight_scale = emb.weight_scale.astype(mx.float32)
    except Exception:
        pass
    mx.eval(lm.parameters())


def prefill_chunk8(lm, prompt_ids: np.ndarray):
    caches = lm.make_cache()
    tokens = mx.array(prompt_ids[None, :], dtype=mx.int32)
    last_logits = None
    while tokens.shape[1] > 0:
        n = min(8, int(tokens.shape[1]))
        out = lm(tokens[:, :n], cache=caches)
        last_logits = out.logits[:, -1, :].astype(mx.float32)
        mx.eval(last_logits, *[c.state for c in caches])
        mx.clear_cache()
        tokens = tokens[:, n:]
    assert last_logits is not None
    return caches, last_logits[0]


def main() -> None:
    free0 = dg.memory_free_percent()
    swap0 = dg.swap_used_mib()
    po0 = dg.vm_pageouts()
    if free0 < 40:
        raise RuntimeError(f"Preflight failed: free_percent={free0}% < 40%")
    print(f"Preflight: free={free0}% swap={swap0:.2f} MiB pageouts={po0}")

    t_load = time.time()
    _, lm, _ = dg.load_stock_omlx_model(dg.DEFAULT_MODEL)
    cast_model_to_fp32(lm)
    load_s = time.time() - t_load
    print(f"Loaded + cast to FP32 in {load_s:.2f}s (rss={dg.rss_mib():.1f} MiB)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    min_free = [dg.memory_free_percent()]
    summary = {"model": dg.DEFAULT_MODEL, "load_s": round(load_s, 3), "prompts": {}}

    for pid in PROMPTS:
        pdir_in = BF16_DIR / pid
        pdir_out = OUT_DIR / pid
        pdir_out.mkdir(parents=True, exist_ok=True)

        prompt_ids = np.load(pdir_in / "prompt_ids.npy")
        bf16_gen = np.load(pdir_in / "generated_ids.npy").tolist()

        t0 = time.time()
        caches, pl_mx = prefill_chunk8(lm, prompt_ids)
        prefill_logits = np.array(pl_mx.astype(mx.float32))
        top2_ids = np.zeros((64, 2), dtype=np.int32)
        top2_logits = np.zeros((64, 2), dtype=np.float32)

        def record_top2(step_idx: int, lg_arr: np.ndarray) -> int:
            idx2 = np.argpartition(lg_arr, -2)[-2:]
            idx2 = idx2[np.argsort(lg_arr[idx2])[::-1]]
            top2_ids[step_idx] = idx2.astype(np.int32)
            top2_logits[step_idx] = lg_arr[idx2].astype(np.float32)
            return int(idx2[0])

        gen: list[int] = [record_top2(0, prefill_logits)]
        step0_logits: np.ndarray | None = None

        tok = gen[0]
        for step in range(63):
            out = lm(mx.array([[tok]], dtype=mx.int32), cache=caches)
            lg = np.array(out.logits[0, -1].astype(mx.float32))
            mx.eval(out.logits)
            if step == 0:
                step0_logits = lg
            tok = record_top2(step + 1, lg)
            gen.append(tok)

        dt = time.time() - t0
        dg.check_guards(min_free, pid)
        mx.clear_cache()

        assert step0_logits is not None
        np.save(pdir_out / "generated_ids.npy", np.asarray(gen, dtype=np.int32))
        np.save(pdir_out / "prefill_last_logits.npy", prefill_logits.astype(np.float32))
        np.save(pdir_out / "step0_logits.npy", step0_logits.astype(np.float32))
        np.savez(pdir_out / "top2.npz", top2_ids=top2_ids, top2_logits=top2_logits)

        exact_vs_bf16 = sum(1 for a, b in zip(gen, bf16_gen) if a == b)
        first_diff = next(((i, a, b) for i, (a, b) in enumerate(zip(gen, bf16_gen)) if a != b), None)
        summary["prompts"][pid] = {
            "prompt_len": int(prompt_ids.shape[0]),
            "elapsed_s": round(dt, 2),
            "generated_ids": gen,
            "exact_vs_bf16": exact_vs_bf16,
            "first_diff_vs_bf16": first_diff,
        }
        print(f"  {pid:16s} len={prompt_ids.shape[0]:4d} dt={dt:5.1f}s vs_bf16={exact_vs_bf16}/64 first_diff={first_diff}")

    swap1 = dg.swap_used_mib()
    po1 = dg.vm_pageouts()
    summary["min_free_percent"] = min_free[0]
    summary["swap_delta_mib"] = round(swap1 - swap0, 2)
    summary["pageouts_delta"] = po1 - po0
    summary["peak_rss_mib"] = round(dg.rss_mib(), 1)
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done: free_min={min_free[0]}% swap_delta={swap1-swap0:.2f} MiB peak_rss={dg.rss_mib():.1f} MiB")


if __name__ == "__main__":
    main()
