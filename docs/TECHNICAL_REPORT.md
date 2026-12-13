# Technical Report: `qwen4-m3pro-turbo` on Apple M3 Pro (36 GiB)

This report documents the full systems, Metal 4 runtime, quantization, distillation, LoRA, and evaluation details behind `qwen4-m3pro-turbo` running **Qwen4-35B-A3B** on a **36 GiB Apple M3 Pro** (12-core CPU, 18-core GPU, 150 GB/s nominal / `124.8–131.5 GB/s` sustained unified LPDDR5, macOS 26+).

---

## 1. Model, Checkpoint & Hardware Roofline

### Base Checkpoint (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`)
- **Upstream model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0), quantized with [`oMLX`](https://github.com/jundot/omlx) v0.8.5 (`oQ` / `oQe`, Apache 2.0).
- **Topology (`src/model_config.h`):** 40 trunk layers (`30` Gated DeltaNet linear-attention layers + `10` sparse block-512 QSA full-attention layers at `3, 7, ..., 39`), `hidden_size = 2048`, 4-stream hyper-connections (`hc_count = 4`, `hc_lowrank = 256`), `vocab_size = 248,320`, 256 routed experts (top-8 + gated shared expert, `inter = 512`), 20.48B 4-bit per-layer n-gram embedding (PLE) table (`16` heads × `10M` × `128`), and a 1-layer hybrid QSA+MoE MTP draft head.
- **Storage & quantization:** `3.808` effective bpw language backbone (`35.038B` logical weights, `15.531 GiB`: `32.212B` routed experts at affine 3-bit/g64, dense/attention/shared layers at 4–8 bit and BF16), `11.921 GiB` for the 20.48B 4-bit/g32 PLE n-gram table on SSD, and `0.452 GiB` for the MTP head.
- **Vision stripping (`tools/strip_vision_mlx.py`):** Removes 333 unused `vision_tower.*` tensors (`-0.832 GiB`) and pops `"vision_config"`, leaving `2,927` tensors across 7 shards (`29.96 GB` total payload) and curing the `+1,245.75 MiB` preload swap hit by `oMLX + oQ4e-mtp`.

### Measured Roofline
- Sustained LPDDR5 bandwidth: **`124.8–131.5 GB/s`**.
- **Single-token decode (`M = 1`):** Hard bandwidth ceiling around **`~44 tok/s`** (our early B3 engine reached `39.65 tok/s`).
- **Speculative 4-token verify (`M = 4`, `K = 3` drafts + 1 target):** Reads dense, GDN, QSA, and `lm_head` weights once across four tokens and shares overlapping routed experts (~19–22 unique experts instead of 32), lifting the practical ceiling to **`~75–85 tok/s`**.

---

## 2. Bare-Metal C++20 / Metal 4 Runtime (`19,847 LOC`)

- **Zero ML framework dependencies:** `10,633` LOC C++20/Obj-C++ (`src/`, 20 files) + `9,214` LOC Metal shaders (`shaders/`, 16 files), linking only `-framework Metal` and `-framework Foundation`. (`--serve` uses a lightweight stdio Python helper importing `tiktoken` + `encoding_qwen4.py` for chat-template rendering; token decoding and all offline benchmarks run 100% in C++/Obj-C++.)
- **Metal 4 hot path vs. standard Metal (`src/metal_ctx.mm`):**
  - Hot inference steps encode an entire 40-layer pass (1,000+ dispatches) into a **single `MTL4CommandBuffer`** using `MTL4CommandQueue`, reusable `MTL4CommandAllocator`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable` (64-bit GPU virtual addresses, handling unaligned offsets in-shader), persistent `MTLResidencySet` (capacity `4096`), and explicit intra-encoder `MTLStageDispatch` barriers.
  - Startup shader compilation uses standard `[device newLibraryWithSource:]` parallelized across CPU threads (`MTL4Compiler` is probed in `probe_metal4()`).
- **Zero-copy `mmap` + 64-thread `pread()` PLE (`src/safetensors.cpp`, `src/ple_prefetch.mm`):**
  - Non-PLE spans are mapped read-only (`PROT_READ, MAP_PRIVATE`, `MADV_RANDOM`) and wrapped zero-copy with `newBufferWithBytesNoCopy` + `MTLResidencySet`.
  - The 128 PLE shards are never wrapped as `MTLBuffer`s; `PlePrefetcher` opens raw FDs (`F_RDAHEAD = 0`), deduplicates/sorts rows for `M >= 8`, and reads via a persistent 64-thread `pread()` IoPool overlapped with GPU Layer 0 (and double-buffered across prefill chunks).
  - Peak private RSS: **`687 MiB`** in `--serve` (`188.3 MiB` in `bench_longctx` at 150K), with `0.0 MiB` swap growth.
- **GPU Top-32 Lossless Sampled MTP (`shaders/mtp_verify.metal`, `src/mtp.mm`):**
  - All `K` draft steps + two-stage bitonic Top-32 extraction + 32-lane single-simdgroup sampling execute in one `mtp_batch` command buffer. Host reads back only 32 `TopKItem` entries for exact lossless rejection `min(1, p(d)/q(d))` and residual resampling `norm(max(0, p - q))`: **`0.011 ms/round`** host overhead, `TV = 0.0010` over 50k draws, `256/256` greedy parity. Partial-acceptance GDN/PLE rollbacks are deferred to the next round's command buffer.
- **`M = 4` vs. `M = 5, 6` Register-Occupancy Cliff (`bench_b4_profile`):**
  - `M = 4` (`K = 3`, `MT = 4, FULL = true`): **`38.07 ms`** verify → `75.62–75.94 tok/s` (`reason_1k`: `85.22 tok/s`, `3.88 tok/round`).
  - `M = 5` (`K = 4`, `MT = 6, FULL = false`): `53.89 ms` (`+41.6%`, `60.97 tok/s`).
  - `M = 6` (`K = 5`, `MT = 6, FULL = true`): `53.28 ms` (`+40.0%` — `hc +52%`, `moe_gu +60%`, `moe_dn +81%`), outweighing `+32%` tokens/round (`5.12`). `K = 3` (`M = 4`) is hardware-optimal.
- **150K Sparse Context (`--ctx 163840`):**
  - FP16 (`half`) `kc`, `vc`, `ikc`, and `bkeys` across all `10 + 1` QSA layers (`4,076.9 MiB` KV allocation; dot/softmax/V-accum stay FP32), tiled `qsa_indexer_scores_tiled` (`16 KiB` threadgroup tile cutting global `bkeys` traffic `8×` on prefill / `M×` on decode), and 512-row `scores` cap (`~80 MiB` vs `320 MiB`).
- **Atomic Hybrid-State SSD Prefix Cache (`Q4PC0001`, `src/prefix_cache_disk.{h,cpp}`):**
  - Serializes full trunk GDN (`conv` + `rec`) + FP16 QSA KV/indexer + MTP KV/indexer + `ple_conv` + `logits` + `last_h`, keyed by a 64-bit model/MTP/LoRA fingerprint and verified by streaming payload hash, written via `tmp` + `fsync` + `rename` with bounded LRU eviction (`4096 MiB`) and multi-turn `<|im_start|>` tail checkpoints.
- **Unmerged FP16 LoRA Runtime (`shaders/lora.metal`, `src/engine.mm`):**
  - Loads `r <= 64` FP16 adapters into one 16-byte-packed `MTLBuffer` across all 40 attention layers (`10×4` QSA + `30×2` GDN) without touching quantized `mmap` weights. Stage A dispatches in parallel with base QMM before the existing post-QMM barrier (zero extra Stage-A barrier). Overhead: **`+1.10 ms` (`+2.6%`)** on `M=4` verify, `+6.1 MiB` RSS, `16/16` exact MLX-vs-Metal token parity, `64/64` zero-B FP32 parity.

### Hard-Verified Comparison vs. `oMLX 0.8.6rc1`
`oMLX 0.8.6rc1` supports FP16/quantized QSA KV caches, SSD prefix caching for Qwen4 trunk state (GDN + QSA), and unmerged LoRA directories (`LoRALinear`). Verified deltas on 36 GiB M3 Pro:
1. **15.6× lower private RSS at `ctx = 8192`:** `687 MiB` vs. `10,707 MiB` (`oMLX + Patch A6`) via zero-copy `mmap` + `pread()` PLE instead of MLX-materialized weight arrays.
2. **Verified 150K context (`0 MiB` swap):** `qwen4-m3pro-turbo` passed `4/4` needles up to 150K (`4.08 GiB` KV, `188.3 MiB` RSS); `oMLX` was only benchmarked at 8K.
3. **Full trunk + MTP SSD persistence:** `oMLX`'s MTP priming snapshots (`_mtp_prefix_snapshots`) are RAM-only (4-entry LRU, lost on restart); `Q4PC0001` persists trunk + MTP state together across restarts (`48.20 s → 0.96 s` on 22.4K tokens).
4. **External `--mtp-override`:** Overlays our `31.54 MB` distilled MTP head onto the read-only `oQ3e` checkpoint at startup (`oMLX` loads only checkpoint-embedded MTP weights).

---

## 3. Model Customizations & Falsification Gates

### A. Scale-Preserving LSQ+ MTP KL Distillation (`10.80 CU`, R1–R4)
- **Target:** `62` dense MTP tensors (`31.54 MB`); `453 MB` MTP routed experts, embeddings, and 96K shortlist `draft_lm` stay frozen.
- **Quantization finding:** `oQ3e` stores clipped affine groups (`15.7%` `qmax < 15`, `49.7%` negative scales). Naive min-max QAT caused `4.3–6.4%` Step-0 weight error (`h_out cos = 0.971`). Initializing learnable per-group `(scale, bias)` from the original BF16 values yielded `h_out cos = 0.9999983`, `top32_logits cos = 0.9999974`, `50/50` top-1 match, and `0.0` export error.
- **Progression:**
  - R1 (L4, `1.36 CU`, 40 short, `7,274` steps): val KL `-14.7%`, `test_mtp_accept` `73.18 tok/s`.
  - R2 (A100, `2.12 CU`, 89 mixed, `17,040` steps): val KL `-20.0%`, `test_mtp_accept` `74.61 tok/s`.
  - **R3 (A100, `5.50 CU`, 440 prompts in `1.5 GB` `Q4M2` shared-prefix traces, `86,721` decode steps, `0` Holdout overlap):** val KL **`-27.2%`** (`1.7405 → 1.2675`), `test_mtp_accept` **`75.94 tok/s`** (`reason_1k_01`: **`85.22 tok/s`** at `96.0%` accept), Holdout 4K warm decode **`65.6 → 70.2 tok/s`** (`74.07% → 80.91%` accept).
  - R4 (L4, `1.82 CU`, `kmax = 4`, same 440 prompts): R3 already achieved `kl4 = 0.7852`; further training nudged `kl4` to `0.7780` while drifting `kl1..3`, so `best_step = 0` restored R3 byte-identically.

### B. Killed Experiment: `2-bit / g64` Routed-Expert QAT (`6.81 CU`)
- **Setup:** `58` non-overlapping calibration prompts (`3,072` real M3 Pro trunk activations/layer × 40 layers, `506 MB`), activation-weighted WLS + blocked-Cholesky GPTQ + 75-step Joint SwiGLU LSQ+ STE QAT across two parallel Colab L4s (`6.81 CU`), materialized via zero-error 2b→3b/g64 overlay (`max_abs_diff = 0.0`).
- **Layer cosine vs. `oQ3e`:** `0.98552` mean cosine (beating 3-bit `0.98452` on `25/40` layers).
- **Sealed `fast_50` result (KILL):** Pass rate fell **`45/50 → 40/50`** (`code_exec` `10/10 → 8/10`, `code_trace` `7/10 → 4/10`); thinking tokens exploded **`2.11×`** (`12,225 → 25,794`); aggregate MTP accept dropped `81.77% → 76.79%`; total wall-clock slowed **`0.70×`** (`442.14 s → 632.80 s`) despite raw decode rising `64.27 → 68.38 tok/s`. Killed cleanly under the 20 CU cap.

### C. Native M3 Pro Shorter-Thinking LoRA (`0 CU`)
- **Dataset:** `149/160` (`93.1%`) verified self-generated compact Qwen4 traces (`0` third-party teacher traces; `0` overlap with Holdout v1; note `code_exec` reused function specs from `release_240` with disjoint prompts/tests).
- **Training (`tools/shorter_think/train_mlx_lora.py`):** Native M3 Pro MLX QLoRA (`rank = 16`, `alpha = 16.0`, `100` QSA/GDN adapters, `22.64 MB`, `mx.checkpoint` + response-only `logits_to_keep`): `2,113 s` (~35 min), `21.68 GB` peak RAM, `0` swap growth, `0 CU`, val CE `0.1169 → 0.0778` (`-33.4%`).

---

## 4. Complete Verified Benchmark Tables

### A. Sampled Clean-Idle Holdout v1 (`temperature = 0.6`, `run_idle_holdout.sh` + `caffeinate -i`)

| Metric | `oMLX` + A6 | Engine B5 | Turbo v1 | Turbo v2 (+R2) | **Turbo v3 (+R3)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold Load | `10.84 s` | `7.58 s` | `6.46 s` | `7.11 s` | `8.94 s` |
| Peak Private RSS (`Swap`) | `10,707 MiB` (`0`) | `867 MiB` (`0`) | `618 MiB` (`0`) | `696 MiB` (`0`) | **`687 MiB` (`0`)** |
| Cold Prefill Med | `495.2 tok/s` | `454.9 tok/s` | `524.1 tok/s` | `540.4 tok/s` | **`540.8 tok/s`** |
| Cold Decode Med / Peak | `66.2` / — | `66.9` / `77.4` | `67.3` / — | `66.7` / — | **`67.8` / `77.8 tok/s`** |
| Warm TTFT (`Ratio`) | `1.05 s` (`7.28×`) | `1.32 s` (`6.58×`) | `1.00 s` (`7.39×`) | `0.96 s` (`7.51×`) | **`0.96 s` (`7.52×`)** |
| Warm 4K Decode Med (`Accept`) | — | `66.5` | `65.6` (`74.1%`) | `67.6` (`73.1%`) | **`70.2 tok/s` (`80.9%`)** |
| Accuracy (Cold / Warm) | `17/24` / `5/6` | `17/24` / `5/6` | `16/24` / `5/6` | `17/24` / `5/6` | `16/24` / `5/6` |

### B. 32K–150K Needle-in-a-Haystack (`--ctx 163840`, Distill R3, `4,076.9 MiB` KV, `188.3 MiB` Peak RSS, `0` Swap)

| Prompt Tokens | Depth | Prefill | TTFT | Decode | MTP Accept | Result |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `32,751` | 50% | `400.2 tok/s` | `81.8 s` | `57.92 tok/s` | `77.8%` | PASS (`v4.12.7-cobalt-7492`) |
| `65,559` | 20% | `387.1 tok/s` | `169.3 s` | `54.72 tok/s` | `79.4%` | PASS (`v3.8.4-amber-5831`) |
| `131,086` | 50% | `379.0 tok/s` | `345.9 s` | **`69.35 tok/s`** | `89.2%` | PASS (`v5.2.1-quartz-9164`) |
| `150,000` | 80% | `376.6 tok/s` | `398.3 s` | **`62.60 tok/s`** | `81.9%` | PASS (`v6.0.9-silver-3048`) |

### C. Cross-Restart SSD Prefix Cache (`Q4PC0001`, Full Process Kill + Restart, Greedy)

| Scenario | Cached / Prompt | Cold TTFT | Restart TTFT (`Speedup`) | SSD Restore | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| Agent prefix (`22.5K`) | `22,446 / 22,471` | `48.204 s` | **`0.964 s` (`50.0×`)** | `447.9 ms` | Byte-identical |
| Multi-turn tail (`6.3K`) | `6,229 / 6,257` | `13.496 s` | **`0.425 s` (`31.7×`)** | `135.0 ms` | Byte-identical |
| Holdout prefix (`3.8K`, `159 MB` file) | `3,522 / 3,834` | `8.269 s` | **`1.097 s` (`7.54×`)** | `103.4 ms` | Byte-identical |
| Mid-file byte-flip corruption | `0 / 3,834` | `8.269 s` | `8.282 s` (auto-unlink) | Fallback | Byte-identical |

### D. Track 3 LoRA Scale Sweep (Greedy `temp = 0.0`, Sealed `fast_50` & Disjoint Holdout v1)

| Config | `fast_50` Pass | `fast_50` Think (`Δ`) | `fast_50` Wall | Holdout Cold (Acc / Think / Wall) | Holdout Warm (Acc / Think / Wall) |
| --- | ---: | ---: | ---: | --- | --- |
| Baseline Turbo v3 | `45/50` | `12,225` | `442.1 s` | `16/24` / `15,852` / `455.2 s` | `5/6` / `1,957` / `50.2 s` |
| **LoRA `scale=1.0`** *(default)* | **`45/50`** (`+0 pp` all) | `10,362` (`-15.2%`) | `433.4 s` (`1.02×`) | **`17/24`** / `-23.9%` / **`377.4 s` (`1.21×`)** | **`6/6`** / `-36.2%` / **`35.3 s` (`1.42×`)** |
| LoRA `scale=1.5` | `44/50` | `9,219` (`-24.6%`) | `418.1 s` (`1.06×`) | `17/24` / `-25.6%` / `369.2 s` (`1.23×`) | `5/6` / `-32.2%` / `35.6 s` (`1.41×`) |
| **LoRA `scale=2.0`** *(fast)* | **`46/50`** (`code_exec` `9/10`) | `9,079` (`-25.7%`) | **`388.1 s` (`1.14×`)** | **`17/24`** / `-26.9%` / **`357.9 s` (`1.27×`)** | **`6/6`** / `-35.7%` / **`34.2 s` (`1.47×`)** |

### E. Full Sealed `phase2_release_240.json` (`240` Tasks, Greedy `temp = 0.0`, `LoRA scale = 1.0` + R3 MTP)

| Category | Passed / Total | Pass Rate |
| --- | ---: | ---: |
| `tool_calling` | **`48 / 48`** | `100.0%` |
| `longctx_extract` | **`48 / 48`** | `100.0%` |
| `code_exec` | **`44 / 48`** | `91.7%` |
| `structured_reasoning` | **`39 / 48`** | `81.2%` |
| `code_trace` | `26 / 48` | `54.2%` |
| **Overall** | **`205 / 240`** | **`85.4%`** |

*(Aggregate MTP acceptance: `79.9%`; `59,188` reasoning / `75,112` completion tokens; run on live `64K` server with `X-oMLX-Cache-Store: off`.)*
