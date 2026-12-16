---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
  - mlx-community/Qwen4-35B-A3B-oQ3e-mtp
tags:
  - qwen4_moe
  - mtp
  - dflash2
  - qat
  - gdn
  - lora
  - apple-silicon
  - metal
  - mlx
  - peft
  - speculative-decoding
---

# Qwen4-35B-A3B-oQ3e-turbo-adapters

Lightweight drop-in weight customizations (**Apache 2.0**) built for [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (quantized from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) via [`oMLX`](https://github.com/jundot/omlx) v0.8.5) on Apple Silicon.

All `v1`, `v2`, and `v3` adapter paths remain unchanged and backward-compatible. The **`v4.0.0`** [`qwen4-m3pro-turbo`](https://github.com/fiale-plus/qwen4-m3pro-turbo) runtime upgrades (`RadixPrefixCache` DAG + NEON packed `FP16` GDN, `B=1..8` batched Metal 4 decode with live OpenAI `"n": 2..8`, 2-hop cold-prefill compressor, and opt-in `0 ms` `--think-budget-reserve`) run directly on top of these existing **`v3`** adapter weights (`native/v3/dflash2/`, `native/v2/gdn_z5_o5_g64.safetensors`, `native/v2/mtp_override.safetensors`, `native/lora_r16.safetensors`) with zero new weight downloads required.

### What's Included
1. **v3 — On-Policy `Q4_g64 + Q8` STE QAT `DFlash2` Block-8 Drafter (`native/v3/dflash2/`, `790.33 MB`)** — 5-layer parallel block-8 speculative drafter with bilinear `candidate_selector` (`81` BF16 tensors, quantized on-the-fly to `Q4_g64` + `Q8` codebooks in RAM by [`qwen4-m3pro-turbo`](https://github.com/fiale-plus/qwen4-m3pro-turbo) `--dflash`). Distilled on-policy directly against the live `oQ3e + gdn_z5_o5_g64 + shorter_think_lora` production stack in two stages (`2.05 CU` Round 1 on Colab L4 + `0.00 CU` Round 2 on local Apple M3 Pro MPS across `650` diverse disjoint sequences / `136,139` generated tokens, depth-stratified anchor sampling, exact MLX affine `Q4_g64` linear STE + per-row `Q8` codebook STE). Lifted held-out `Q4_g64 + Q8` val acceptance `R_sel` from **`4.43 -> 5.25` (`+18.4%`)** and `k=7` survival from **`27.5% -> 41.5%` (`+14.0 pp`)**, driving `release_240` median decode from **`75.86 -> 94.01 tok/s` (`+23.9%`)** and aggregate decode from **`77.62 -> 87.58 tok/s` (`+12.8%`)**.
2. **v2 — 5-bit GDN Gate QAT Overlay (`native/v2/gdn_z5_o5_g64.safetensors`, `346.05 MB` / `330.02 MiB`)** — 180 tensors (`30` Gated DeltaNet layers × `in_proj_z` + `out_proj`, 5-bit / group-64 QAT trained on Colab L4 for `0.51` compute units against `Qwen/Qwen4-35B-A3B`). Cuts `~180 MiB` of per-step weight bandwidth vs. 8-bit `oQ3e` with no observed accuracy regression (`--attn-override`).
3. **v2 — Distilled MTP Draft Head R5 (`native/v2/mtp_override.safetensors`, `31.54 MB`)** — Scale-preserving LSQ+ KL-distilled dense MTP head (`62` tensors; routed experts, embeddings, and 96K shortlist `lm_head` stay frozen), trained locally on Apple M3 Pro MPS (`$0` / `0 CU`) targeted at the `z5_o5 + ST1` stack (`--mtp-override`). Existing `v1` R3 head remains at `native/mtp_override.safetensors`.
4. **v1/v2/v3 — Shorter-Thinking LoRA (`r=16`, `22.64 MB`)** — Rank-16 unmerged FP16 LoRA across all 40 trunk attention layers (`100` QSA/GDN projections), trained natively on a 36 GiB Apple M3 Pro in MLX (`~35 min`, `21.7 GB` peak RAM, `0` swap, `0 CU`) on `149` verified self-generated compact traces from Qwen4 itself (zero third-party teacher data). Included in **three layouts**:
   - `native/lora_r16.safetensors` — native single-file format for [`qwen4-m3pro-turbo`](https://github.com/fiale-plus/qwen4-m3pro-turbo) (`--lora`)
   - `mlx/` (`adapters.safetensors` + `adapter_config.json` with explicit 6-projection `lora_parameters.keys`) — pre-converted for [`oMLX`](https://github.com/jundot/omlx) (`LoRALinear` loader verified on all 100 projections)
   - `peft/` (`adapter_model.safetensors` + `adapter_config.json`) — pre-converted for Hugging Face `peft` (`Qwen4ExpForConditionalGeneration` `model.language_model.layers.*` path; pass `--peft-arch causal` to `export_hf_lora.py` if targeting `ForCausalLM`)
5. **Reproducible helper scripts (`scripts/`)**:
   - `scripts/strip_vision_mlx.py` — strips the 333 unused `vision_tower.*` tensors (`-0.832 GiB`) from upstream `oQ3e` in place. **Back up or run `--dry-run` first.**
   - `scripts/export_hf_lora.py` — stdlib + NumPy converter between native, `oMLX`/`mlx`, and `peft` LoRA formats.

---

## Repository Layout & SHA-256 Checksums

| File | Size | SHA-256 | Purpose |
| --- | ---: | --- | --- |
| `native/v3/dflash2/model.safetensors` | `790.33 MB` | `8dc9775ffbee98fa099d43b69aa766e8527f192a8e022c7c5e43cae4b828fa67` | **v3** On-policy `Q4_g64 + Q8` STE QAT `DFlash2` block-8 drafter (`--dflash`, 81 BF16 tensors) |
| `native/v3/dflash2/config.json` | `2.0 KB` | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` | **v3** `DFlash2` architecture config (`block_size=8`, `window=2048`, `selector_top_k=16`) |
| `native/v3/dflash2/summary.json` | `19.2 KB` | `cc7af2406b82dc63ac2f6939c86a81d65e2998d7f98f61f1be2909514e49513a` | **v3** Training & held-out `Q4_g64 + Q8` survival metrics (`R_sel: 5.11 -> 5.25`) |
| `native/v2/gdn_z5_o5_g64.safetensors` | `346.05 MB` | `24c0f1d9fbe748826c4c3a51334c416129525822e065790222aa819ac5a29599` | **v2** 5-bit/g64 GDN gate QAT overlay (`--attn-override`, 180 tensors) |
| `native/v2/mtp_override.safetensors` | `31.54 MB` | `69b0fc5ff02bf339e903b38f1520a7b6a157150bedebf3c6f70783e99af0c348` | **v2** Mac-trained R5 distilled dense MTP head (`--mtp-override`, 62 tensors) |
| `native/mtp_override.safetensors` | `31.54 MB` | `f186e19c646398897c080a0950c32f223dfa900ee897e964b833318484e1ae08` | **v1** R3 distilled dense MTP head (kept for backward compatibility) |
| `native/lora_r16.safetensors` | `22.64 MB` | `81d5d36e556e98665f5cca7ce72aab1a5f4952246051293f4db75e105e4bba4c` | Native unmerged FP16 shorter-thinking LoRA (`--lora`) |
| `mlx/adapters.safetensors` + `adapter_config.json` | `22.64 MB` | Transposed from `native/lora_r16.safetensors` | `oMLX` adapter directory (`100` projections validated) |
| `peft/adapter_model.safetensors` + `adapter_config.json` | `22.64 MB` | Remapped from `native/lora_r16.safetensors` | Hugging Face `peft` adapter (`ForConditionalGeneration`) |
| `scripts/strip_vision_mlx.py` | `10.5 KB` | — | Strip unused vision weights in place (`-0.832 GiB`, use `--dry-run` first) |
| `scripts/export_hf_lora.py` | `10.0 KB` | — | Stdlib + NumPy LoRA converter (`--self-test` included) |

---

## Quick Usage

### With `qwen4-m3pro-turbo` (`v4.0.0`, C++20 / Metal 4 runtime)
```bash
# 1. Download all adapters (including v3 on-policy DFlash2 block-8 drafter)
hf download fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters --local-dir ./adapters

# 2. Optional: preview first, then strip unused vision tower (-0.832 GiB, modifies shards in place)
python3 ./adapters/scripts/strip_vision_mlx.py --model-dir /path/to/Qwen4-35B-A3B-oQ3e-mtp --dry-run
python3 ./adapters/scripts/strip_vision_mlx.py --model-dir /path/to/Qwen4-35B-A3B-oQ3e-mtp

# 3. Serve v4.0.0 runtime with v3 adapter stack (on-policy DFlash2 + 5-bit GDN + R5 MTP + shorter-thinking LoRA + Q8 KV)
./build/qwen4_engine \
  --model /path/to/Qwen4-35B-A3B-oQ3e-mtp \
  --serve --host 127.0.0.1 --port 8000 --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --attn-override ./adapters/native/v2/gdn_z5_o5_g64.safetensors \
  --mtp-override ./adapters/native/v2/mtp_override.safetensors \
  --lora ./adapters/native/lora_r16.safetensors --lora-scale 1.0 \
  --dflash ./adapters/native/v3/dflash2 \
  --kv-q8
```
*(Omit `--dflash` to use the built-in `M=4` R5 MTP head alone. Optional `v4.0.0` flags: `--radix-gdn-codec fp16`, `--think-budget-reserve 1024`, and OpenAI `"n": 2..8` batched multi-choice decode (`stream: false`). `--modes` dynamic expert pruning and `--deer-lambda` early exit are strictly opt-in and **disabled by default**.)*

### With `oMLX` / `peft`
Point your adapter loader at `mlx/` (for `oMLX`) or `peft/` (for Hugging Face `peft` on `Qwen4ExpForConditionalGeneration`).

---

## Verified Benchmarks (36 GiB Apple M3 Pro, 12-core CPU / 18-core GPU, macOS 26+, `0 MiB` Swap)

### Methodology & Scope Disclosures
- **Evaluation suites:** `fast_50` (50 tasks) and `release_240` (240 tasks: `tool_calling`, `longctx_extract`, `code_exec`, `structured_reasoning`, `code_trace`, SHA-256 manifest in `qwen4-m3pro-turbo/evals/`) are custom deterministic (`temperature=0.0`, `X-oMLX-Cache-Store: off`) regression suites. `public_unseen_v3.json` (`90` tasks: 30 HumanEval+, 30 LiveCodeBench, 30 AIME) is a SHA-256-locked unseen public graduation suite run one-shot with zero tuning.
- **Wall-clock vs. decode throughput:** We report aggregate decode (`total_gen_tokens / total_decode_s`), median per-task decode, and end-to-end wall-clock separately.
- **Context feasibility vs. retrieval validation:** Both `150K` (FP16 KV, `kv_alloc=3,732.5 MiB`, `peak_rss=927.9 MiB`) and `256K` (`--kv-q8`, `kv_alloc=4,043.0 MiB`, `peak_rss=1,126.9 MiB`) run with **`0.00 MB` swap growth**; verbatim needle retrieval (`4/4` pass) is validated up to **`150K`**.

### 1. Model-Only Progression on Sealed `release_240` (`--ctx-size 32768`, `0` Swap)

| Stack | `release_240` Score | Agg. Decode | Median Decode | Accept | Total Wall-Clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v1** (`oQ3e` + R3 MTP + LoRA `s=1.0`) | `205/240` (`85.4%`) | `~65 tok/s` | `~65–70 tok/s` | — | `3,321 s` (`1.00×`) |
| **v2** (`+ GDN Q5 + R5 MTP + DFlash2 M=8`) | `213/240` (`88.8%`) | `77.62 tok/s` | `75.86 tok/s` | `55.4%` | `1,863.9 s` (`1.78×`) |
| **v3** (`+ Sprint 1 Metal + On-Policy DFlash2 v3-R2`) | `209/240` (`87.1%`, PASS) | **`87.58 tok/s`** | **`94.01 tok/s`** | `78.7%` | **`1,723.1 s` (`1.93×`)** |
| **v4.0.0** (`+ RadixPrefixCache, B=1..8 Batched Decode, OpenAI n=2..8`) | **`210/240` (`87.5%`, PASS)** | `68.96 tok/s`* | `77.75 tok/s`* | **`78.9%`** | `1,943.0 s`* |

*\*`v4.0.0` `release_240` ran during desktop/browser GPU contention (`+1` net accuracy win, `78.9%` accept); idle `v4.0.0` matches `v3.0.0` single-stream speed on `public_unseen_v3` (`med_dec 90.68` vs. `91.40 tok/s`, `HE+` `123.33` vs. `120.13 tok/s`) and verifies `0.00 MB` swap growth at `150K` (`kv=3,822.1 MiB`, `peak_rss=253.2 MiB`) and `256K` (`--kv-q8`, `kv=4,043.0 MiB`, `peak_rss=265.7 MiB`).*

### 2. Sealed `fast_50`, One-Shot Unseen `public_unseen_v3`, & `v4.0.0` Systems Gains
- **`fast_50` (`v3`/`v4` weights):** **`47/50` (`94.0%`, `b=0` vs. `v2`/`S1`)**, `med_dec = 84.63 tok/s`, `accept = 77.6%`, `wall = 343.3 s` (`tool_calling`: **`109.7 tok/s`**, `92.0%` accept, `1.86×` vs. `58.9 tok/s`).
- **One-Shot Sealed `public_unseen_v3` (`90` unseen tasks, `PUBLIC_MANIFEST.sha256: OK` before & after):** `v4.0.0` achieved **`62/90` (`68.9%`)** — exact per-category match to `v3.0.0` (`HE+ 28/30`, `AIME 20/30`, `LCB 14/30`), `agg_dec 73.04 tok/s`, `med_dec 90.68 tok/s`, `accept 73.8%`, `wall 2,491.1 s`.
- **`v4.0.0` Batched Decode & Prefix Multipliers:** `B=8` batched Metal decode **`131.94 tok/s`** (`L=256`, **`3.41×`**) / **`122.65 tok/s`** (`L=4096`, **`3.44×`**, after `25.3×` parallel PLE gather fix); live OpenAI `"n"=4` **`3.81×`** (`83.6 tok/s`) and `"n"=8` **`3.66×`** (`120.2 tok/s`); `RadixPrefixCache` **`15.8×–50.0×`** warm TTFT (`--radix-gdn-codec fp16` `2×` tighter branch budget); 2-hop cold-prefill compressor **`3.85×–8.28×`** cold TTFT on 16K/32K real repo queries.

### 3. Honest Negative Results (Killed Optimizations — Not Shipped)
1. **`DFlash2 v4` Long-Horizon + First-Mismatch Distillation (Colab T4 FP32, `0.71 CU`):** Held-out `R_sel` moved only `5.2307 -> 5.2494` (`+0.0187`, `R12_extrap=6.512 < 7.2`), confirming 5-layer `DFlash2 v3-R2` is at architectural capacity. Killed.
2. **On-Policy `oQ3e` RLVR / SimPO / Winner RFT LoRA (`0 CU` local MLX ablations):** Both SimPO (`pref_weight=0.4`) and pure Winner RFT (`pref_weight=0.0`) regressed `fast_50` `47 -> 45/50` (`code_trace 6–7/10`) due to stochastic `high`-effort winners vs. `low`-effort deployment; rank-32 interpolation scored `46/50`. Kept frozen `47/50` champion LoRA.
3. **Single-Stream `0-CU` Lossless Probes (All Killed by Strict Gates):** MoE mass-adaptive Top-k (`mean_K = 7.998/8.0` at `tau=0.97`), `oQ3e` weight Shannon entropy coding (`H = 2.842–2.995/3.0 bits`, `1.002–1.055×`), `EVICT` calibrated stopping over `ADAPT=2` (`+0.55%` OOF vs. `+4.0%` gate), mid-pass Layer-8 suffix eviction `M=8 → M=4` (`+2.14%` zero-overhead oracle ceiling on `ADAPT=2`), and default thinking-mode structural FSM skipping (`4.24%` E2E upper bound across `192` structured tasks).
4. **Earlier `v3` Kills Retained:** 2-bit/g64 routed-expert QAT (`6.81 CU`, `45 -> 40/50`, `2.11×` think bloat), counterfactual shorter-thinking LoRA (`7.24 CU`, `31/50`), `N1_qsa_qo` attention QAT (`209 -> 205/240`), `--modes` dynamic expert pruning (`46 -> 45/50`, opt-in OFF), `WS4` FP16 prepacked prefill (`0.0%` net 8K gain), `M=10`/`M=12` verify kernels (`109.37 ms` / `R12=6.52 < 7.2`), local `max_seq=1600` ThinkPrune LoRA (`46 -> 44/50`).

---

## Attribution & License
- **License:** Apache 2.0, following [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Base quantized checkpoint:** [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`oMLX v0.8.5`). Note that the upstream checkpoint requires **Trust Remote Code** for its tokenizer (`encoding_qwen4.py`).
- **Upstream DFlash2 block-diffusion drafter architecture:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache 2.0).
