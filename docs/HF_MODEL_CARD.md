---
license: apache-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
  - mlx-community/Qwen4-35B-A3B-oQ3e-mtp
tags:
  - qwen4_moe
  - mtp
  - lora
  - apple-silicon
  - metal
  - mlx
  - peft
  - speculative-decoding
---

# Qwen4-35B-A3B-oQ3e-turbo-adapters

Lightweight drop-in weight customizations (**Apache 2.0**) built for [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (quantized from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) via [`oMLX`](https://github.com/jundot/omlx) v0.8.5) on Apple Silicon:

1. **Distilled MTP Draft Head (`native/mtp_override.safetensors`, `31.54 MB`)** — Scale-preserving LSQ+ KL-distilled dense MTP head (`62` tensors; routed experts, embeddings, and 96K shortlist `lm_head` stay frozen). Lifts speculative 4-token acceptance on the quantized `oQ3e` trunk without altering base model outputs (lossless speculative verification).
2. **Shorter-Thinking LoRA (`r=16`, `22.64 MB`)** — Rank-16 unmerged FP16 LoRA across all 40 trunk attention layers (`100` QSA/GDN projections), trained natively on a 36 GiB Apple M3 Pro in MLX (`~35 min`, `21.7 GB` peak RAM, `0` swap, `0` cloud GPU cost) on `149` verified self-generated compact traces from Qwen4 itself (zero third-party teacher data). Included in **three layouts**:
   - `native/lora_r16.safetensors` — native single-file format for [`qwen4-m3pro-turbo`](https://github.com/fiale-plus/qwen4-m3pro-turbo)
   - `mlx/` (`adapters.safetensors` + `adapter_config.json` with explicit 6-projection `lora_parameters.keys`) — pre-converted for [`oMLX`](https://github.com/jundot/omlx) (`LoRALinear` loader verified on all 100 projections; note standalone `mlx-lm` does not yet ship Qwen4 support)
   - `peft/` (`adapter_model.safetensors` + `adapter_config.json`) — pre-converted for Hugging Face `peft` (`Qwen4ExpForConditionalGeneration` `model.language_model.layers.*` path; pass `--peft-arch causal` to `export_hf_lora.py` if targeting `ForCausalLM`)
3. **Reproducible helper scripts (`scripts/`)**:
   - `scripts/strip_vision_mlx.py` — strips the 333 unused `vision_tower.*` tensors (`-0.832 GiB`) from upstream `oQ3e` so you never need to download a duplicate 30 GB checkpoint. **Warning: modifies safetensors shards in place** — back up or run `--dry-run` first.
   - `scripts/export_hf_lora.py` — stdlib + NumPy converter between native, `oMLX`/`mlx`, and `peft` LoRA formats.

---

## Repository Layout & SHA-256 Checksums

| File | Size | SHA-256 | Purpose |
| --- | ---: | --- | --- |
| `native/mtp_override.safetensors` | `31.54 MB` | `f186e19c646398897c080a0950c32f223dfa900ee897e964b833318484e1ae08` | Distilled dense MTP draft head (`--mtp-override`) |
| `native/lora_r16.safetensors` | `22.64 MB` | `81d5d36e556e98665f5cca7ce72aab1a5f4952246051293f4db75e105e4bba4c` | Native unmerged FP16 shorter-thinking LoRA (`--lora`) |
| `mlx/adapters.safetensors` + `adapter_config.json` | `22.64 MB` | Transposed from `native/lora_r16.safetensors` | `oMLX` adapter directory (`100` projections validated) |
| `peft/adapter_model.safetensors` + `adapter_config.json` | `22.64 MB` | Remapped from `native/lora_r16.safetensors` | Hugging Face `peft` adapter (`ForConditionalGeneration`) |
| `scripts/strip_vision_mlx.py` | `10.5 KB` | — | Strip unused vision weights in place (`-0.832 GiB`, use `--dry-run` first) |
| `scripts/export_hf_lora.py` | `10.0 KB` | — | Stdlib + NumPy LoRA converter (`--self-test` included) |

---

## Quick Usage

### With `qwen4-m3pro-turbo` (C++20 / Metal 4 runtime)
```bash
# Optional: preview first, then strip unused vision tower (-0.832 GiB, modifies shards in place)
python3 scripts/strip_vision_mlx.py --model-dir /path/to/Qwen4-35B-A3B-oQ3e-mtp --dry-run
python3 scripts/strip_vision_mlx.py --model-dir /path/to/Qwen4-35B-A3B-oQ3e-mtp

./build/qwen4_engine \
  --model /path/to/Qwen4-35B-A3B-oQ3e-mtp \
  --serve --host 127.0.0.1 --port 8000 --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --mtp-override native/mtp_override.safetensors \
  --lora native/lora_r16.safetensors --lora-scale 1.0
```

### With `oMLX` / `peft`
Point your adapter loader at `mlx/` (for `oMLX`) or `peft/` (for Hugging Face `peft` on `Qwen4ExpForConditionalGeneration`).

---

## Verified Benchmarks (Apple M3 Pro 36 GiB, `0 MiB` Swap)

### 1. Distilled MTP Draft Head (`native/mtp_override.safetensors`, Distill R3)
- Trained on `440` prompts (`86,721` decode steps, `0` Holdout v1 overlap) using scale-preserving LSQ+ QAT (`h_out cos = 0.9999983` at Step 0, `0.0` export dequant error).
- Held-out validation KL: **`-27.2%`** (`1.7405 → 1.2675`).
- `test_mtp_accept` warm decode: **`72.37 → 75.94 tok/s`** (`reason_1k_01`: **`85.22 tok/s`** at `96.0%` accept, `256/256` lossless greedy parity).
- Holdout v1 warm 4K decode: **`65.6 → 70.2 tok/s`** (`74.07% → 80.91%` accept).

### 2. Shorter-Thinking LoRA (`lora_r16`, Greedy `temperature=0.0`)

| Config | Sealed `fast_50` Pass | `fast_50` Think Tokens | `fast_50` Wall | Holdout v1 Cold (Acc / Think / Wall) | Holdout v1 Warm (Acc / Think / Wall) |
| --- | ---: | ---: | ---: | --- | --- |
| Baseline (`oQ3e` + R3 MTP) | `45/50` (`90%`) | `12,225` | `442.1 s` | `16/24` / `15,852` / `455.2 s` | `5/6` / `1,957` / `50.2 s` |
| **LoRA `scale=1.0` (recommended default)** | **`45/50`** (`+0 pp` all cats) | `10,362` (**`-15.2%`**) | `433.4 s` (`1.02×`) | **`17/24`** / **`-23.9%`** / **`377.4 s` (`1.21×`)** | **`6/6`** / **`-36.2%`** / **`35.3 s` (`1.42×`)** |
| LoRA `scale=2.0` (aggressive speed) | **`46/50`** (`code_exec` `9/10`) | `9,079` (**`-25.7%`**) | **`388.1 s` (`1.14×`)** | **`17/24`** / **`-26.9%`** / **`357.9 s` (`1.27×`)** | **`6/6`** / **`-35.7%`** / **`34.2 s` (`1.47×`)** |

*(Caveats: `code_exec` training tasks reused function specs from `release_240` with disjoint prompts/tests; Holdout v1 is 100% disjoint. `scale=1.5` showed a minor 1-task non-monotonic dip; `scale=1.0` passed every category regression gate.)*

### 3. Full Sealed `phase2_release_240.json` (`240` Tasks, Greedy `temperature=0.0`, `LoRA scale=1.0` + R3 MTP)

| Category | Score | Rate |
| --- | ---: | ---: |
| `tool_calling` | **`48/48`** | `100.0%` |
| `longctx_extract` | **`48/48`** | `100.0%` |
| `code_exec` | **`44/48`** | `91.7%` |
| `structured_reasoning` | **`39/48`** | `81.2%` |
| `code_trace` | `26/48` | `54.2%` |
| **Overall** | **`205/240`** | **`85.4%`** |

*(Aggregate MTP acceptance: `79.9%`; `59,188` reasoning / `75,112` completion tokens; `X-oMLX-Cache-Store: off`.)*

### 4. Honest Negative Result (Why We Did Not Ship 2-Bit Routed Experts)
We also tested `2-bit / group-64` Hessian-GPTQ + Joint SwiGLU LSQ+ QAT on all 40 layers of routed experts (`6.81 CU`). Despite beating 3-bit `oQ3e` on mean per-layer SwiGLU cosine (`0.98552` vs `0.98452`, winning `25/40` layers), end-to-end `fast_50` pass rate fell from **`45/50` to `40/50`** because subtle 2-bit precision loss triggered **`2.11×` thinking-token bloat** (`12,225 → 25,794`), making wall-clock **43% longer** (`442.1 s → 632.8 s`, `0.70×` speed). That experiment was killed rather than shipped.

---

## Attribution & License
- **License:** Apache 2.0, following [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Base quantized checkpoint:** [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`oMLX v0.8.5`). Note that the upstream checkpoint requires **Trust Remote Code** for its tokenizer (`encoding_qwen4.py`).
