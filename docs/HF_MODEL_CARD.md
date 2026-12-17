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

Lightweight optional drop-in weight customizations (**Apache 2.0**) built for [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (quantized from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) via [`oMLX`](https://github.com/jundot/omlx) v0.8.5) on Apple Silicon.

All `v1`, `v2`, and `v3` adapter paths remain unchanged and backward-compatible. The **`v4.1.0`** [`qwen4-m3pro-turbo`](https://github.com/fiale-plus/qwen4-m3pro-turbo) runtime runs **stock `oQ3e` weights by default** and supports all new runtime features (windowed, math-safe `ThinkLoopGuard`, batched irreversible plurality `Quorum`, local `DeepConf` confidence stats, `RadixPrefixCache` DAG + FP16 GDN, and `B=1..8` batched Metal 4 decode) either on stock weights or with any subset of these optional adapters—with **zero new weight downloads required**.

### What's Included

#### Speculative Drafting Adapters *(Target Weights Unchanged)*
1. **v3 — On-Policy `Q4_g64 + Q8` STE QAT `DFlash2` Block-8 Drafter (`native/v3/dflash2/`, `790.33 MB`)** — 5-layer parallel block-8 speculative drafter with bilinear `candidate_selector` (`81` BF16 tensors, quantized on-the-fly to `Q4_g64` + `Q8` codebooks in RAM by [`qwen4-m3pro-turbo`](https://github.com/fiale-plus/qwen4-m3pro-turbo) `--dflash`). Distilled on-policy in two stages (`2.05 CU` Round 1 on Colab L4 + `0.00 CU` Round 2 on local Apple M3 Pro MPS across `650` disjoint sequences / `136,139` generated tokens). Lifted held-out `R_sel` from **`4.43 -> 5.25` (`+18.4%`)** and `k=7` survival from **`27.5% -> 41.5%` (`+14.0 pp`)**, enabling **`115.0 tok/s`** med (`134.1` peak) on `HumanEval+` and **`104.4 tok/s`** med on `BFCL v3`. *(Note: does not require `lora_r16` or `gdn_z5_o5` at runtime; remains opt-in via `--dflash` because historical greedy parity logged `169/256` matches—plausible FP accumulation-order drift—and adds Metal memory headroom pressure on crowded 36 GiB Macs.)*
2. **v2 — Distilled MTP Draft Head R5 (`native/v2/mtp_override.safetensors`, `31.54 MB`)** — Scale-preserving LSQ+ KL-distilled dense MTP head (`62` tensors; routed experts, embeddings, and 96K shortlist `lm_head` stay frozen), trained locally on Apple M3 Pro MPS (`$0` / `0 CU`, `--mtp-override`). Changes drafting only, never the target distribution. Existing `v1` R3 head remains at `native/mtp_override.safetensors`.

#### Optional "Fast Answers" Adapters *(Lossy Target-Weight Customizations — Opt-In)*
3. **v2 — 5-bit GDN Gate QAT Overlay (`native/v2/gdn_z5_o5_g64.safetensors`, `346.05 MB` / `330.02 MiB`)** — 180 tensors (`30` Gated DeltaNet layers × `in_proj_z` + `out_proj`, 5-bit / group-64 QAT trained on Colab L4 for `0.51 CU` against `Qwen/Qwen4-35B-A3B`). Replaces **8-bit** GDN projections, cutting `~180 MiB` of per-step weight bandwidth (`--attn-override`).
4. **v1/v2/v3 — Shorter-Thinking LoRA (`r=16`, `22.64 MB`)** — Rank-16 unmerged FP16 LoRA across all 40 trunk attention layers (`100` QSA/GDN projections), trained natively on a 36 GiB Apple M3 Pro in MLX (`~35 min`, `21.7 GB` peak RAM, `0` swap, `0 CU`) on `149` verified self-generated compact traces from Qwen4 itself (zero third-party teacher data). Shortens `<think>` chains (`-28.7%` on `public180` at `reasoning_effort="low"`, `1.25×` faster wall; `-11.8%` on `blind_380`), at `+1.10 ms` per `M=4` step and an inconclusive `-1.84 pp` (`p=0.324`) directional delta on 380 blind tasks when guards are off. Included in **three layouts**:
   - `native/lora_r16.safetensors` — native single-file format for [`qwen4-m3pro-turbo`](https://github.com/fiale-plus/qwen4-m3pro-turbo) (`--lora`)
   - `mlx/` (`adapters.safetensors` + `adapter_config.json` with explicit 6-projection `lora_parameters.keys`) — pre-converted for [`oMLX`](https://github.com/jundot/omlx) (`LoRALinear` loader verified on all 100 projections)
   - `peft/` (`adapter_model.safetensors` + `adapter_config.json`) — pre-converted for Hugging Face `peft` (`Qwen4ExpForConditionalGeneration` `model.language_model.layers.*` path; pass `--peft-arch causal` to `export_hf_lora.py` if targeting `ForCausalLM`)

#### Reproducible Helper Scripts (`scripts/`)
5. `scripts/strip_vision_mlx.py` — strips the 333 unused `vision_tower.*` tensors (`-0.832 GiB`) from upstream `oQ3e` in place (**run `--dry-run` first**).
6. `scripts/export_hf_lora.py` — stdlib + NumPy converter between native, `oMLX`/`mlx`, and `peft` LoRA formats.

---

## Repository Layout & SHA-256 Checksums

| File | Size | SHA-256 | Purpose |
| --- | ---: | --- | --- |
| `native/v3/dflash2/model.safetensors` | `790.33 MB` | `8dc9775ffbee98fa099d43b69aa766e8527f192a8e022c7c5e43cae4b828fa67` | **v3** On-policy `Q4_g64 + Q8` STE QAT `DFlash2` block-8 drafter (`--dflash`, 81 BF16 tensors) |
| `native/v3/dflash2/config.json` | `2.0 KB` | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` | **v3** `DFlash2` architecture config (`block_size=8`, `window=2048`, `selector_top_k=16`) |
| `native/v3/dflash2/summary.json` | `19.2 KB` | `cc7af2406b82dc63ac2f6939c86a81d65e2998d7f98f61f1be2909514e49513a` | **v3** Training & held-out `Q4_g64 + Q8` survival metrics (`R_sel: 5.11 -> 5.25`) |
| `native/v2/gdn_z5_o5_g64.safetensors` | `346.05 MB` | `24c0f1d9fbe748826c4c3a51334c416129525822e065790222aa819ac5a29599` | **v2** Opt-in 5-bit/g64 GDN gate QAT overlay (`--attn-override`, 180 tensors) |
| `native/v2/mtp_override.safetensors` | `31.54 MB` | `69b0fc5ff02bf339e903b38f1520a7b6a157150bedebf3c6f70783e99af0c348` | **v2** Mac-trained R5 distilled dense MTP head (`--mtp-override`, 62 tensors) |
| `native/mtp_override.safetensors` | `31.54 MB` | `f186e19c646398897c080a0950c32f223dfa900ee897e964b833318484e1ae08` | **v1** R3 distilled dense MTP head (kept for backward compatibility) |
| `native/lora_r16.safetensors` | `22.64 MB` | `81d5d36e556e98665f5cca7ce72aab1a5f4952246051293f4db75e105e4bba4c` | Opt-in native unmerged FP16 shorter-thinking LoRA (`--lora`) |
| `mlx/adapters.safetensors` + `adapter_config.json` | `22.64 MB` | Transposed from `native/lora_r16.safetensors` | `oMLX` adapter directory (`100` projections validated) |
| `peft/adapter_model.safetensors` + `adapter_config.json` | `22.64 MB` | Remapped from `native/lora_r16.safetensors` | Hugging Face `peft` adapter (`ForConditionalGeneration`) |
| `scripts/strip_vision_mlx.py` | `10.5 KB` | — | Strip unused vision weights in place (`-0.832 GiB`, use `--dry-run` first) |
| `scripts/export_hf_lora.py` | `10.0 KB` | — | Stdlib + NumPy LoRA converter (`--self-test` included) |

---

## Quick Usage (`qwen4-m3pro-turbo` `v4.1.0`)

```bash
# 1. Download optional adapters
hf download fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters --local-dir ./adapters

# 2. Recommended: Stock oQ3e target weights + DFlash2 & R5 MTP speculative drafting
./build/qwen4_engine \
  --model /path/to/Qwen4-35B-A3B-oQ3e-mtp \
  --serve --host 127.0.0.1 --port 8000 --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --mtp-override ./adapters/native/v2/mtp_override.safetensors \
  --dflash ./adapters/native/v3/dflash2 \
  --kv-q8

# 3. Optional "Fast Answers" preset: add --attn-override and --lora for shorter thinking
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

*(Opt-in `v4.1.0` runtime flags—all OFF by default: `--think-budget-reserve 1024 --think-loop-min-tokens 1024 --think-loop-repeat-12gram 3 --think-loop-window 512 --think-loop-min-span 10` for reasoning-starvation rescue; `--radix-gdn-codec fp16` for 2× tighter in-memory radix branch budgets; and OpenAI `"n": 3..8, "quorum_mode": "auto"` for irreversible plurality early-stop.)*

### With `oMLX` / `peft`
Point your adapter loader at `mlx/` (for `oMLX`) or `peft/` (for Hugging Face `peft` on `Qwen4ExpForConditionalGeneration`).

---

## Verified Benchmarks & Disclosures (36 GiB Apple M3 Pro, macOS 26+, `0.00 MB` Incremental Swap)

- **Memory Accounting:** At `32K` serving, `qwen4-m3pro-turbo` uses **`3.58–3.71 GiB` dirty `phys_footprint`** (`175 MiB` RSS, `19.51 GiB` / `19,979 MiB` reclaimable `mmap` `metal_allocated`) on stock `oQ3e`, or **`4.05 GiB` dirty `phys_footprint`** (`343 MiB` RSS, `20.25 GiB` / `20,736 MiB` `metal_allocated`) with the full adapter stack—vs. `~18 GB` (`~17 GB` dirty) for stock `oMLX v0.8.6`. Verified `0.00 MB` incremental swap growth through **`150K`** FP16 (`285 MiB` RSS, `6.19 GiB` footprint) and **`256K`** `--kv-q8` (`346 MiB` RSS, `6.60 GiB` footprint); verbatim needle retrieval (`4/4`) validated up to `150K`.
- **3-Way E2E vs. Stock `oMLX v0.8.6` (`60` public tasks: `30` HE+ + `30` BFCL v3):** Full stack `56/60` (`130.4 s`, **`1.63×` raw / `1.44×` excluding `HumanEval/10` outlier** vs. `oMLX` `52/60`, `212.8 s`; HE+ `115.5` vs. `83.3 tok/s`, BFCL `106.3` vs. `71.7 tok/s`); stock naked `oQ3e` `55/60` (`161.7 s`, **`1.32×` raw / `1.16×` trimmed**).
- **Project-Disjoint Blind Validation (`blind_380`, `temperature=0.0`):** Stock naked `oQ3e` `303/380` (`79.74%`, `44` length fails); full stack (guards OFF) `296/380` (`77.89%`, `39` length fails, `-1.84 pp`, `p=0.324`, inconclusive); full stack + Unified Safe `ThinkLoopGuard` **`312/380` (`82.11%`, `+4.21 pp` vs. guards OFF, `p=0.00086`, `+19/-3`, `9` length fails, `GPQA70` `67.1% → 84.3%`)**.
- **Blind Batched `B=4` Quorum (`n=50`, `temp=0.6`):** `Maj@4` preserved identically **`41/50 → 41/50` (`+0/-0`)** at `83.63 tok/s` (`-8.4%` overall / `-12.5%` on `MATH-500`, `0.00 MB` swap); `B=8` `GPQA-30` preserved `28/30 → 28/30` (`-20.8%` wall).
- **Sealed Regression Suites:** `release_240` `210/240` (`87.5%`, `v3` `94.0` med / `87.6` agg, `1.93×` vs. `v1`); `fast_50` `47/50` (`94.0%`, `84.64 tok/s` med); one-shot sealed `public_unseen_v3` `62/90` (`68.9%`, `90.68 tok/s` med).
- **Honest Negative Results (`v4.1.0` + Earlier):** 5L & 8L prose-retrained `DFlash2` (`2.62 CU`, `gain=+0.0000`, `prose_val 4.069→4.053` — prose acceptance is target-entropy bounded); online `DeepConf` pruning (`40/50` vs. `41/50` `Maj@4`); unconditional self-cascade (`4/70` false cert); `DFlash2 v4` (`+0.0187`); MoE Top-k (`mean_K=7.998/8`); `oQ3e` entropy coding (`H=2.84–2.995/3.0`); `EVICT` (`+0.55%`); Layer-8 suffix eviction (`+2.14%` oracle ceiling); on-policy RLVR/SimPO/RFT LoRA (`47→45/50`); 2-bit routed QAT (`45→40/50`).

---

## Attribution & License
- **License:** Apache 2.0, following [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Base quantized checkpoint:** [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`oMLX v0.8.5`). Upstream checkpoint requires **Trust Remote Code** for its tokenizer (`encoding_qwen4.py`).
- **Upstream DFlash2 block-diffusion drafter architecture:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache 2.0).
