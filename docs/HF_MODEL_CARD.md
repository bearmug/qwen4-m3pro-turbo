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

All `v1` paths remain untouched for backward compatibility (tagged `v1`). New `v2` weights live under `native/v2/` (tagged `v2`).

### What's Included
1. **v2 — 5-bit GDN Gate QAT Overlay (`native/v2/gdn_z5_o5_g64.safetensors`, `346.05 MB` / `330.02 MiB`)** — 180 tensors (`30` Gated DeltaNet layers × `in_proj_z` + `out_proj`, 5-bit / group-64 QAT trained on Colab L4 for `0.51` compute units against `Qwen/Qwen4-35B-A3B`). Cuts `~180 MiB` of per-step weight bandwidth vs. 8-bit `oQ3e` with no observed accuracy regression (`--attn-override`).
2. **v2 — Distilled MTP Draft Head R5 (`native/v2/mtp_override.safetensors`, `31.54 MB`)** — Scale-preserving LSQ+ KL-distilled dense MTP head (`62` tensors; routed experts, embeddings, and 96K shortlist `lm_head` stay frozen), trained locally on Apple M3 Pro MPS (`$0` / `0 CU`) targeted at the `z5_o5 + ST1` stack (`--mtp-override`). Existing `v1` R3 head remains at `native/mtp_override.safetensors`.
3. **v1/v2 — Shorter-Thinking LoRA (`r=16`, `22.64 MB`)** — Rank-16 unmerged FP16 LoRA across all 40 trunk attention layers (`100` QSA/GDN projections), trained natively on a 36 GiB Apple M3 Pro in MLX (`~35 min`, `21.7 GB` peak RAM, `0` swap, `0 CU`) on `149` verified self-generated compact traces from Qwen4 itself (zero third-party teacher data). Included in **three layouts**:
   - `native/lora_r16.safetensors` — native single-file format for [`qwen4-m3pro-turbo`](https://github.com/fiale-plus/qwen4-m3pro-turbo) (`--lora`)
   - `mlx/` (`adapters.safetensors` + `adapter_config.json` with explicit 6-projection `lora_parameters.keys`) — pre-converted for [`oMLX`](https://github.com/jundot/omlx) (`LoRALinear` loader verified on all 100 projections; note standalone `mlx-lm` does not yet ship Qwen4 support)
   - `peft/` (`adapter_model.safetensors` + `adapter_config.json`) — pre-converted for Hugging Face `peft` (`Qwen4ExpForConditionalGeneration` `model.language_model.layers.*` path; pass `--peft-arch causal` to `export_hf_lora.py` if targeting `ForCausalLM`)
4. **Reproducible helper scripts (`scripts/`)**:
   - `scripts/strip_vision_mlx.py` — strips the 333 unused `vision_tower.*` tensors (`-0.832 GiB`) from upstream `oQ3e` so you never need to download a duplicate 30 GB checkpoint. **Warning: modifies safetensors shards in place** — back up or run `--dry-run` first.
   - `scripts/export_hf_lora.py` — stdlib + NumPy converter between native, `oMLX`/`mlx`, and `peft` LoRA formats.

*(Optional DFlash2 parallel block-8 drafter: we do **not** mirror the 790 MB upstream checkpoint here — download [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) directly via `hf download` and pass `--dflash`.)*

---

## Repository Layout & SHA-256 Checksums

| File | Size | SHA-256 | Purpose |
| --- | ---: | --- | --- |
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

### With `qwen4-m3pro-turbo` (`v2.0.0`, C++20 / Metal 4 runtime)
```bash
# 1. Download adapters + optional upstream DFlash2 block-8 drafter
hf download fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters --local-dir ./adapters
hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir ./dflash2

# 2. Optional: preview first, then strip unused vision tower (-0.832 GiB, modifies shards in place)
python3 ./adapters/scripts/strip_vision_mlx.py --model-dir /path/to/Qwen4-35B-A3B-oQ3e-mtp --dry-run
python3 ./adapters/scripts/strip_vision_mlx.py --model-dir /path/to/Qwen4-35B-A3B-oQ3e-mtp

# 3. Serve v2 stack (M=8 DFlash2 + 5-bit GDN + R5 MTP + shorter-thinking LoRA + Q8 KV)
./build/qwen4_engine \
  --model /path/to/Qwen4-35B-A3B-oQ3e-mtp \
  --serve --host 127.0.0.1 --port 8000 --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --attn-override ./adapters/native/v2/gdn_z5_o5_g64.safetensors \
  --mtp-override ./adapters/native/v2/mtp_override.safetensors \
  --lora ./adapters/native/lora_r16.safetensors --lora-scale 1.0 \
  --dflash ./dflash2 \
  --kv-q8
```
*(Omit `--dflash` to use the built-in `M=4` R5 MTP head alone. `--modes` dynamic expert pruning is opt-in and **disabled by default** because it regressed `fast_50`.)*

### With `oMLX` / `peft`
Point your adapter loader at `mlx/` (for `oMLX`) or `peft/` (for Hugging Face `peft` on `Qwen4ExpForConditionalGeneration`).

---

## Verified Benchmarks (36 GiB Apple M3 Pro, 12-core CPU / 18-core GPU, macOS 26+, `0 MiB` Swap)

### Methodology & Scope Disclosures
- **Custom sealed suites, not a public leaderboard:** `fast_50` (50 tasks) and `release_240` (240 tasks: `tool_calling`, `longctx_extract`, `code_exec`, `structured_reasoning`, `code_trace`, SHA-256 manifest in `qwen4-m3pro-turbo/evals/`) are custom deterministic (`temperature=0.0`, `X-oMLX-Cache-Store: off`) evaluations. Small score deltas (`205 → 209 → 213/240`) are reported as directional / no-regression evidence, not claims of statistical significance.
- **Wall-clock vs. decode throughput:** The `1.78×` speedup below (`3,321 s → 1,864 s`) is **end-to-end 240-task wall-clock time** (combining prefill, shorter thinking, draft acceptance, and decode), not raw decode throughput. Warm reasoning peaks (`94.97 tok/s`) are reported separately from full-suite median decode (`75.86 tok/s`).
- **Context feasibility vs. retrieval validation:** `256K` (`--kv-q8`, `4,043 MiB` KV, `-2,480 MiB` vs. FP16, `0` swap growth) is a **memory-feasibility test**; verbatim needle retrieval (`4/4` pass) is validated up to **`150K`** (`59.72 tok/s` decode, `468.9 tok/s` prefill with `--kv-q8 + --dflash`).

### 1. Model-Only Progression on Sealed `release_240` (`--ctx-size 32768`, `0` Swap)

| Stack | `release_240` Score | Median Decode | Total Wall-Clock | Notes |
| --- | ---: | ---: | ---: | --- |
| **v1** (`oQ3e` + R3 MTP + LoRA `s=1.0`) | `205/240` (`85.4%`) | `~65–70 tok/s` | `3,321 s` (`1.00×`) | Baseline (`code_trace 26/48`) |
| **Mid** (`+ v2/gdn_z5_o5_g64`, `0.51 CU`) | `209/240` (`87.1%`) | `65.19 tok/s` | `2,106 s` (`1.58×`) | `-180 MiB/step`, `code_trace 28/48` |
| **v2** (`+ R5 MTP + DFlash2 M=8 + SK4 kernels`) | **`213/240` (`88.8%`)** | **`75.86 tok/s`** | **`1,864 s` (`1.78×`)** | `code_trace 32/48`, `tool 48/48`, `longctx 48/48`, `code_exec 45/48`, `struct 40/48`; warm `reason_1k`: `94.97 tok/s` |

### 2. Honest External Comparison on the Same M3 Pro (`fast_50`)
On the same 36 GiB M3 Pro running `fast_50` with `DFlash2`:
- **Open-source (Apache 2.0) [`Splash 1.8.1`](https://github.com/incoai/splash) + `DFlash2`:** `47/50`, **`122.37 tok/s`**, `260.7 s` wall.
- **Open-source `qwen4-m3pro-turbo` (`--dflash`):** `45/50`, **`76.53 tok/s`** (`355.0 s`) at `HILO=0`, and **`71.10 tok/s`** (`374.3 s`) at `HILO=2`.
- **Open-source `qwen4-m3pro-turbo` (R5 MTP only, no DFlash2):** `46/50`, **`72.94 tok/s`** (`380.5 s` wall).

### 3. Honest Negative Results (Four Killed Optimizations — Not Shipped)
1. **2-bit / g64 Routed-Expert QAT (`6.81 CU`):** Beat 3-bit on `25/40` layers by cosine (`0.9855` vs `0.9845`), but `fast_50` dropped `45/50 → 40/50` and thinking tokens doubled (`2.11×`), making wall-clock **43% longer** (`442 s → 633 s`). Killed.
2. **Exp #3 Counterfactual Shorter-Thinking LoRA (`7.24 CU`):** Scored `100%` on synthetic validation, then collapsed to `31/50` (`code_trace 0/10`) on sealed `fast_50` due to premature `</think>` overfitting. Killed.
3. **N1 Attention QAT (`N1_qsa_qo`):** Scored `47/50` on `fast_50`, then regressed `release_240` from `209/240` back to `205/240` (`structured_reasoning 40 → 34`). Killed.
4. **MoDES Dynamic Expert Pruning (`--modes`):** Cut `M=8` verify latency from `58.9 → 50.5 ms`, but dropped `fast_50` from `46/50` to `43/50` (`mild78_noren`). Retained strictly as opt-in and **OFF by default**.

---

## Attribution & License
- **License:** Apache 2.0, following [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Base quantized checkpoint:** [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`oMLX v0.8.5`). Note that the upstream checkpoint requires **Trust Remote Code** for its tokenizer (`encoding_qwen4.py`).
- **Optional DFlash2 drafter (upstream, not mirrored here):** [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (Apache 2.0, fine-tuned from [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)).
