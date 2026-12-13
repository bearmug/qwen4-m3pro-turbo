# qwen4-m3pro-turbo — Verified Results vs. B5 & oMLX+A6 (2026-12-10)

Separate optimization workspace cloned from `qwen4-m3pro-engine` Milestone B5. Zero writes to `qwen4-metal-lab` (frozen weights, golden refs, and Holdout v1 suite accessed strictly read-only).

## Shipped Upgrades

1. **Lever 1 — Single-CB GPU Top-32 Sampled Lossless MTP Drafting (`84d18aa`):**
   - Replaced greedy-argmax drafting under stochastic verification with GPU Top-32 (`topk32_batch_stage{1,2}`, `topk32_remap_stage{1,2}`) + 32-lane `sample_top32_gpu` inside the single `mtp_batch` command buffer + exact lossless `min(1, p/q)` & `norm(max(0, p-q))` residual resampling (`QWEN4_SAMPLED_DRAFT=1`).
   - Verified: `0` sparse-vs-full error, `100/100` GPU-vs-CPU sampler parity, `TV = 0.0010` over 50k MC draws, `256/256` greedy parity, host sampling cut ~200× to **`0.011 ms/round`**, `0.01 ms` draft CB overhead (`6.14 ms` vs `6.13 ms`).

2. **Lever 2B — FP16 (`half`) QSA KV Cache + Shared-KV `M=4` GQA SDPA (`5c961a9`):**
   - Switched all 10 QSA layers + MTP `k_cache`/`v_cache` and warm prefix-cache snapshots from FP32 to FP16 (`half`), keeping dot/softmax/V accumulation in FP32, plus shared-KV `qsa_sdpa` for `M <= 4`.
   - Verified: `test_qsa` PASS (`cos = 0.9999875`), `test_greedy64` `64/64` exact FP32 match across all 3 long prompts (`step0 cos = 0.9999940`), `restore_prefix cos = 1.00000000`, `qsa all (10)` at `pos=2035` cut `5.64 → 4.68 ms` (`-17%`).

3. **Step 3A — Early Token-0 SSE Emission (`2c0a802`):**
   - Deferred MTP prefill priming until **after** Token 0 flushes over SSE with `TCP_NODELAY`, shaving `105–155 ms` off perceived TTFT with bit-exact token output and `restore_prefix cos = 1.00000000`.
   - *(Step 3B `BM=16` sparse prefill MoE was evaluated and intentionally skipped: `Bg + Bu` take `17.4 KB > 16 KB`, so shrinking `BM` cannot double M3 Pro threadgroup occupancy.)*

4. **Step 2 — Colab Lossless KL-Distilled Multi-Depth Qwen4 MTP Head (`dacf6e5`, `330e7b3`, `422df4e`):**
   - Added `QWEN4_MTP_OVERRIDE` / `--mtp-override <path.safetensors>` loader (`src/mtp.mm`, `src/engine.mm`, `src/main.mm`) and binary on-policy trace dumper (`tools/dump_mtp_traces.mm`).
   - Built exact PyTorch Qwen4 MTP replica (`tools/mtp_distill/qwen4_mtp_torch.py`) training ONLY the `~31.5 MB` dense MTP layers (62 tensors; 402 MB `switch_mlp`, embeddings, and `96k` draft `lm_head` frozen) against real M3 Pro quantized-trunk top-32 targets over `k=1,2,3` self-rollout.
   - **Key quantization discovery (LSQ+ exact-scale QAT):** `qwen4-oq3e-text-mtp` uses clipped affine grids (`15.7%` of groups have `qmax < 15`; `49.7%` have negative scales). Naive min-max QAT introduced a `4.3–6.4%` Step-0 weight error (`h_out_cos = 0.971`). Initializing learnable per-group `(scales, biases)` directly from the original BF16 scales/biases eliminated Step-0 shock completely:
     - **Step-0 Metal↔PyTorch Golden Parity (50 steps, QAT ON):** `h_out_cos_mean = 0.9999983` (`min 0.9999919`), `top32_logits_cos_mean = 0.9999974` (`min 0.9999918`), `top1_match = 1.00` (50/50 exact), `export_max_dequant_err_vs_qat = 0.0` (bit-exact).
     - **0-Delta Round-Trip Verification:** Exporting unmodified weights (`31.54 MB`, `62 tensors overridden, 0 ignored`) matched baseline `test_mtp_accept` bit-for-bit (`256/256` parity, `71.3%` accept).
   - **Distill R1 (Colab L4, `1.36 CU`, 40 short prompts / 7,274 decode steps):** Cut held-out val KL `-14.7%` (`1.6756 → 1.4297`), raised unseen `code_1k_01` warm decode `+5.5%` (`64.80 → 68.36 tok/s`, `+5.1 pp` accept) and warm avg `72.37 → 73.18 tok/s`, but limited short-context diversity showed variance on long prompts.
   - **Distill R2 (Colab A100-40GB, `2.12 CU`, 89 diverse short+long prompts up to `849` tok / `30,159` records / `17,040` decode steps, `0` Holdout v1 overlap, `lr=2.5e-5`, `grad_accum=4`, `anchor_wd=5e-3`, `max_len=1100`):**
     - Stratified 11-prompt held-out val KL dropped **`-20.0%`** (`1.9974 → 1.5977`; `kl1 -19.1%`, `kl2 -19.8%`, `kl3 -21.4%`; `agree1 +3.27 pp`, `agree2 +1.97 pp`, `agree3 +2.35 pp`, best restored at step 48).
     - Artifact: `artifacts/distill_r2/mtp_override.safetensors` (`31,541,512` bytes, SHA-256 `0cdd079725eddcb4`, `export_err = 0.0`).
     - Unseen M3 Pro `test_mtp_accept`: **`256/256`** greedy parity, 64-tok avg acceptance `71.3% → 75.9%` (`+4.6 pp`), warm decode `72.37 → 74.61 tok/s` (`+2.24 tok/s`).
   - **Distill R3 (Colab A100-40GB, `5.50 CU`, `Q4M2` shared-prefix compact traces, 440 diverse long+short prompts: 60 long contexts `1,000–1,808` tok × 5 tasks + 140 standalone / `86,721` decode steps, `0` Holdout v1 overlap, `lr=2.5e-5`, `grad_accum=4`, `warmup=30`, `anchor_wd=5e-3`, `max_len=2048` + exact `decode_start` slicing):**
     - Stratified 36-prompt held-out val KL dropped **`-27.2%`** (`1.7405 → 1.2675`, monotonically improving through `step=384/400` with zero overfitting; `kl1 -26.9%`, `kl2 -27.5%`, `kl3 -27.1%`; `agree1 +3.73 pp`, `agree2 +3.33 pp`, `agree3 +2.94 pp`; `exp_acc1 +3.40 pp`).
     - Artifact: `artifacts/distill_r3/mtp_override.safetensors` (`31,541,512` bytes, SHA-256 `f186e19c64639889`, `export_err = 0.0`).
     - **Unseen M3 Pro `test_mtp_accept` (`ALL PASS — 0 failures`, breaking the `75.0 tok/s` stretch gate for the first time!):**
       - Exact greedy parity: **`256/256`** (100% lossless)
       - 64-tok `reason_1k_01`: **`100.0%` accept (`47/47`, `3.94 tok/round`)**; 64-tok avg `75.0%`
       - Warm decode average: `72.37` (baseline) → `74.61` (R2) → **`75.94 tok/s`** (**`+3.57 tok/s` / `+4.9%`**), with `reason_1k_01` hitting **`85.22 tok/s` at `96.0%` accept (`3.88 tok/round`)** and `code_1k_01` `66.69 tok/s` (`71.3%` accept), Peak RSS `244.8 MiB`.

---

## Frozen Holdout v1 (24 Cold + 6 Warm, Clean Idle M3 Pro 36 GiB)

All Turbo runs executed via `tools/run_idle_holdout.sh` with Antigravity hidden (`Cmd+H`) and zero desktop GPU contention.

| Metric | oMLX + A6 | `qwen4-m3pro-engine` B5 | Turbo v1 (`L1+L2B`) | Turbo v2 (`+3A+R2`) | **Turbo v3 (`+3A+R3`, 440 prompts)** |
|---|---:|---:|---:|---:|---:|
| **Cold Load (`load_s`)** | `10.84 s` | `7.58 s` | **`6.46 s`** | `7.11 s` | `8.94 s` |
| **Peak RSS (Swap)** | `10,707 MiB` | `867.1 MiB` | **`618 MiB`** (`0`) | `696 MiB` (`0`) | **`687 MiB`** (`0.00 MiB`, **`15.6×` < oMLX**) |
| **Cold Prefill Med (overall)** | `495.2 tok/s` | `454.9 tok/s` | `524.1 tok/s` | `540.4 tok/s` | **`540.8 tok/s`** (**`+18.9%` vs B5**) |
| **Cold Prefill (`1k-2k` / `2k-4k`)** | — | `— / 452.0` | `532.9 / 518.5` | `568.6 / 532.5` | **`569.4 / 532.7 tok/s`** |
| **Cold TTFT Med** | — | `5.91 s` | `5.71 s` | `5.34 s` | **`5.33 s`** (**`-9.8%` vs B5**) |
| **Cold First-Visible Med** | — | — | — | `11.26 s` | **`10.87 s`** |
| **Cold Decode Med / Mean** | `66.2` / — | `66.9` / — | `67.3` / `65.5` | `66.7` / `66.2` | **`67.8` / `67.3 tok/s`** (**#1**, pk **`77.8`**) |
| **Cold Decode `1k-2k` Med** | — | — | `63.6 tok/s` | `63.4 tok/s` | **`65.7 tok/s`** (**`+2.3 tok/s`**) |
| **Cold Per-Task Accept Med / Mean** | — | `73.7%` (agg) | `79.66%` / `79.28%` | `80.31%` / `78.65%` | **`80.08%` / `79.99%`** |
| **Warm TTFT Med (`Ratio`)** | `1.05 s` (`7.28×`) | `1.32 s` (`6.58×`) | `1.00 s` (`7.39×`) | `0.96 s` (`7.51×`) | **`0.96 s` (`7.52×`, sub-second!)** |
| **Warm Tail Prefill Med** | — | `265.5 tok/s` | `351.5 tok/s` | `367.9 tok/s` | **`368.2 tok/s`** (**`+38.7%` vs B5**) |
| **Warm (`3.5k–4.3k`) Med Accept** | — | — | `74.07%` (mean `71.16%`) | `73.12%` (mean `73.65%`) | **`80.91%` (mean `75.18%`, `+6.84 pp`!)** |
| **Warm (`3.5k–4.3k`) Med Decode** | — | — | `65.6 tok/s` | `67.6 tok/s` | **`70.2 tok/s`** (**`+4.6 tok/s` / `+7.0%`!**) |
| **Warm Cold-Control Med Decode** | — | — | `63.6 tok/s` | `64.3 tok/s` | **`68.8 tok/s`** (**`+5.2 tok/s` / `+8.2%`!**) |
| **Cold / Warm Accuracy** | `17/24` / `5/6` | `17/24` / `5/6` | `16/24` / `5/6` | `17/24` / `5/6` | `16/24` (`7/8` code!) / `5/6` |

### Colab Compute Spend
- **Total Step 2 + Phase 2 Spend (R1 L4 `1.36 CU` + R2 A100 `2.12 CU` + R3 A100 `5.50 CU` + R4 L4 `1.82 CU`):** **`10.80 CU`** (`1,050.01 → 1,039.21 CU`; all sessions stopped immediately in `finally:`, `Active assignments: 0`).

---

## Phase 1 — True `128K–160K` Long-Context Scaling (`e0c692e`, `805813b`)

Qwen4 natively supports `1,048,576` context (`rope_theta = 10,000,000`) with 30 `O(1)` GDN layers and 10+1 sparse block-512 QSA layers. Shipped upgrades for fast, zero-swap `128K–160K` context on 36 GiB M3 Pro:
1. **FP16 (`half`) `ikc` + `bkeys`** across `shaders/qsa.metal`, `src/engine.mm`, `src/mtp.{h,mm}` (`test_qsa` PASS: scores `max_abs = 6.5e-5`, **512/512** top-512 recall; `test_greedy64` `64/64` exact FP32 on all 3 long prompts).
2. **Tiled shared-`bkeys` `qsa_indexer_scores_tiled`** (`8 × 128` tile, 16 KB `sh_q`), cutting global `bkeys` traffic `8×` on prefill and `M×` on decode.
3. **Capped `scores` scratch at `max_seq >= 65536`** (`512` rows, ~`80 MiB` vs `320 MiB` at `160K`) + **byte-budgeted prefix cache** (`QWEN4_PREFIX_CACHE_MIB`, default `1024 MiB`).

### Verified `32K → 150K` Needle-in-a-Haystack + Speed + Memory (`--ctx 163840`, Distill R3 MTP Head)

Executed via `tools/run_longctx_needle.py` (`load_s = 5.74 s`, `kv_alloc_mib = 4,076.9 MiB`, `rss_after_load = 173.5 MiB`, `160` decode tokens per prompt):

| Prompt Length | Depth | Prefill Speed | TTFT | Decode Speed | MTP Accept | Peak RSS | Swap Growth | Exact Retrieval |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`32,751` (32K)** | 50% | **`400.2 tok/s`** | `81.8 s` | **`57.92 tok/s`** | `77.8%` | **`188.3 MiB`** | `0.0 MiB` | **PASS** (`v4.12.7-cobalt-7492`) |
| **`65,559` (64K)** | 20% | **`387.1 tok/s`** | `169.3 s` | **`54.72 tok/s`** | `79.4%` | **`188.3 MiB`** | `0.0 MiB` | **PASS** (`v3.8.4-amber-5831`) |
| **`131,086` (128K)** | 50% | **`379.0 tok/s`** | `345.9 s` | **`69.35 tok/s`** | **`89.2%`** | **`188.3 MiB`** | `0.0 MiB` | **PASS** (`v5.2.1-quartz-9164`) |
| **`150,000` (150K)** | 80% | **`376.6 tok/s`** | `398.3 s` | **`62.60 tok/s`** | **`81.9%`** | **`188.3 MiB`** | `0.0 MiB` | **PASS** (`v6.0.9-silver-3048`) |

- **4/4 (100%) exact verbatim retrieval** across `20% / 50% / 80%` depths up to **`150,000` tokens** (`-5.9%` prefill drop across a `4.6×` context jump, **`69.35 tok/s` at 128K** and **`62.60 tok/s` at 150K**, `0.0 MiB` swap growth).

---

## Phase 2 — `M ≤ 6` (`K ≤ 5`) Roofline Study & Colab L4 Distill R4 (`kmax = 4`)

Built full fused `*_m6` verify kernels (`shaders/mtp_verify.metal`, `src/engine.mm`), zero-sync streak-adaptive `K ∈ [min_K .. max_K]` (`QWEN4_MTP_K`, `QWEN4_MTP_ADAPT`), and exact sparse top-512 QSA + `kmax = 4/5` support in `tools/mtp_distill/*` (`38/38` pytest passing), proving two clean hardware/data boundaries:
1. **Apple M3 Pro Register-File Roofline (`bench_b4_profile`, `M = 4, 5, 6`):**
   - `M = 4` (`K = 3`, `MT = 4, FULL = true`): **`38.07 ms`** verify → **`75.62–75.94 tok/s`** (`ALL PASS`, `reason_1k` **`85.22 tok/s`**).
   - `M = 5` (`K = 4`, `MT = 6, FULL = false`): **`53.89 ms`** (`+15.8 ms`, `60.97 tok/s`, `256/256` parity).
   - `M = 6` (`K = 5`, `MT = 6, FULL = true`): **`53.28 ms`** (`+15.2 ms` / `+40%` — `MT = 6` crosses M3 Pro's register-occupancy cliff across `hc +52%`, `moe_gu +60%`, `moe_dn +81%`, outweighing `3.88 → 5.12 tok/round` `+32%`, yielding `76.8–78.5 tok/s` on `reason_1k`, `256/256` parity).
   - **Conclusion:** `K = 3` (`M = 4`) is the verified hardware-optimal default on Apple M3 Pro; `QWEN4_MTP_K=1..5` and `QWEN4_MTP_ADAPT=1` remain available as opt-in env knobs.
2. **Colab L4 Distill R4 (`kmax = 4`, warm-started from R3, `1.82 CU`):** R3 already achieved `kl4 = 0.785` (`71.6%` depth-4 agreement) out of the box; continuing on the same 440-prompt corpus nudged `kl4 → 0.778` while drifting `kl1..3` slightly (`+0.006..+0.018`), so best-checkpoint restore cleanly kept **Distill R3** as the production MTP head.

### Reproducing Turbo v3 Final (Holdout v1 & 150K Needle Suite)
```bash
# Frozen Holdout v1 (clean idle screen)
QWEN4_MTP_OVERRIDE=<REPO_DIR>/artifacts/distill_r3/mtp_override.safetensors \
  DELAY=2 ./tools/run_idle_holdout.sh results/turbo_v3_r3_idle_holdout.jsonl

# 32K -> 150K Needle-in-a-Haystack + Speed + RSS/Swap
.venv/bin/python tools/run_longctx_needle.py --ctx 163840 --lengths 32768,65536,131072,150000 --decode 160
```
