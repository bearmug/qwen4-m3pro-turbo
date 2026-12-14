# qwen4-m3pro-turbo

A standalone **C++20 / Objective-C++ / Metal 4** inference runtime for **Qwen4-35B-A3B** (35B total / ~3B active MoE) tuned for **36 GiB Apple Silicon (M3 Pro, macOS 26+)**.

Zero MLX, PyTorch, or llama.cpp dependencies in the C++ runtime—links only `-framework Metal` and `-framework Foundation` (plus a tiny `tiktoken` chat-template helper in `--serve` mode).

## What's New in `v2.0.0`
- **Sealed `release_240` (`--ctx-size 32768`, model-only, `0` swap):** **`213/240` (`88.8%`)** vs. `205/240` (`85.4%`) in v1, cutting end-to-end 240-task wall-clock **`1.78×`** (`3,321 s → 1,864 s`) at **`75.86 tok/s`** median decode (`94.97 tok/s` warm reasoning on `reason_1k_01`).
- **`DFlash2` (`--dflash`, block-8 drafter) + `M=8` Metal 4 kernels:** Split-K4 QMM (`qmm_gemm_m8_sk4*`), 4-stream HC MMA tiling, and single-pass Q3 MoE gate/up cut `M=8` verify latency from **`114 ms → 54.78 ms`** (`51.94 ms` at `HILO=0`), integrating [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2).
- **Q8/g64 QSA KV Cache (`--kv-q8`, auto `>64K`):** Validated **`4/4` needles up to `150K`** with `--kv-q8 + --dflash` (`59.72 tok/s` decode, `468.9 tok/s` prefill, `0` swap) and demonstrated **`256K` memory feasibility at `0 MiB` swap** (`4,043 MiB` KV, `-2,480 MiB` vs. FP16).
- **Dual-Granularity Prefill (`2048` trunk / `512` QSA):** Bit-exact prefill speedups of `+11.4%` (8K), `+13.6%` (32K), and `+13.7%` (`-16.85 s`) at 64K–128K (`598 tok/s` warm `code_1k`).
- **v2 Drop-In Weights on Hugging Face:** 5-bit GDN gate QAT overlay (`gdn_z5_o5_g64.safetensors`, `346 MB`, `0.51 CU`, `-180 MiB/step`) + Mac-trained MTP Distill R5 (`31.5 MB`, `$0` MPS) at [`fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters`](https://huggingface.co/fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters) (`native/v2/`).

## Core Architecture
- **Reclaimable low-RSS memory (`0 MiB` swap):** Maps safetensors weights read-only via zero-copy `mmap` (`newBufferWithBytesNoCopy` + `MTLResidencySet`) and demand-loads the 20.48B 4-bit per-layer n-gram embedding (PLE) table via a 64-thread `pread()` pool. Peak private RSS: **`687 MiB`** at 8K (`1,125 MiB` at 150K with `--kv-q8 + --dflash`, `0` swap growth).
- **Single-command-buffer Metal 4 speculative decode:** Supports both built-in `M=4` (`K=3`) MTP lossless verification (`0.011 ms/round` host overhead) and `M=8` (`K=7`) `DFlash2` block-diffusion drafting (`--dflash`), plus SAMD prompt lookup.
- **Persistent hybrid-state SSD prefix cache (`Q4PC0001`):** Atomically snapshots and restores full GDN recurrent state + QSA KV (`FP16` or `Q8`, isolated by flag) + MTP KV + multi-turn tails across server restarts (`48.20 s → 0.96 s` / `50.0×` on a 22.4K-token agent prompt, byte-identical greedy output).
- **Zero-copy overrides & unmerged FP16 LoRA (`shaders/lora.metal`):** `--attn-override` (5-bit GDN QAT), `--mtp-override` (distilled draft head), and `--lora` (`r <= 64` FP16 adapters across all 40 attention layers without touching quantized `mmap` weights; `+1.10 ms` verify delta). `--modes` dynamic expert pruning is opt-in and **disabled by default** (failed `fast_50`).
- **OpenAI-compatible loopback server:** Early Token-0 SSE (`TCP_NODELAY`), `reasoning_content` separation, `reasoning_effort`, and JSON Schema-aware Qwen4 `<tool_call>` parsing.

## Benchmarks & Honest Disclosures (36 GiB Apple M3 Pro, macOS 26+)

*`fast_50` and `release_240` are custom deterministic (`temperature=0.0`, `X-oMLX-Cache-Store: off`) sealed suites (SHA-256 manifest in `evals/`), not standardized public leaderboards. Score deltas (`205 → 209 → 213/240`) are reported as directional / no-regression evidence rather than claims of statistical significance. The `1.78×` speedup is end-to-end 240-task wall-clock time, not raw decode throughput.*

| Milestone (Model-Only, `release_240` `--ctx-size 32768`) | Score | Median Decode | Total Wall | Long Context (`0` Swap) |
| --- | ---: | ---: | ---: | --- |
| **v1** (`oQ3e` + R3 MTP + LoRA `s=1.0`) | `205/240` (`85.4%`) | `~65–70 tok/s` | `3,321 s` (`1.00×`) | `150K` (`4/4` needles) |
| **Mid** (`+ gdn_z5_o5_g64`, `0.51 CU`) | `209/240` (`87.1%`) | `65.19 tok/s` | `2,106 s` (`1.58×`) | `150K` (`4/4`, `500 tok/s` prefill) |
| **v2.0.0** (`+ R5 MTP + DFlash2 M=8 + SK4`) | **`213/240` (`88.8%`)** | **`75.86 tok/s`** (`95.0` warm) | **`1,864 s` (`1.78×`)** | `150K` `4/4` w/ `--kv-q8 + --dflash`; `256K` memory-verified |

**External comparison on the same M3 Pro (`fast_50` with `DFlash2`):**
- Open-source (Apache 2.0) [**Splash `1.8.1`**](https://github.com/incoai/splash) + `DFlash2`: `47/50`, **`122.37 tok/s`**, `260.7 s`.
- Open-source **`qwen4-m3pro-turbo` (`--dflash`)**: `45/50`, **`76.53 tok/s`** (`355.0 s`) at `HILO=0` / **`71.10 tok/s`** (`374.3 s`) at `HILO=2`.
- Open-source **`qwen4-m3pro-turbo` (R5 MTP only)**: `46/50`, **`72.94 tok/s`** (`380.5 s`).

**Four killed optimizations (falsified by sealed evals):**
- **2-bit routed-expert QAT (`6.81 CU`):** beat 3-bit cosine on `25/40` layers, but `fast_50` fell `45/50 → 40/50` and wall-clock took **43% longer** (`2.11×` think bloat).
- **Counterfactual shorter-thinking LoRA (`7.24 CU`):** `100%` synthetic val → collapsed to `31/50` (`code_trace 0/10`) on sealed `fast_50`.
- **Attention QAT (`N1_qsa_qo`):** `47/50` on `fast_50` → regressed `release_240` (`209 → 205/240`, `structured_reasoning 40 → 34`).
- **MoDES dynamic top-k pruning (`--modes`):** cut `M=8` `58.9 → 50.5 ms` → dropped `fast_50` `46/50 → 43/50` (kept opt-in, **OFF by default**).

## Requirements
- Apple Silicon Mac with **Metal 4** support (**macOS 26.0+**, tested on M3 Pro 36 GiB)
- Xcode / Command Line Tools (`clang++`, `cmake >= 3.24`)
- Python 3.10+ with `tiktoken` (for `--serve` chat template rendering) and `mlx` (only if running `tools/strip_vision_mlx.py` or training adapters)

## Quick Start

### 1. Download Base Checkpoint, Adapters & Optional DFlash2 Drafter
```bash
# Base Apache 2.0 quantized checkpoint
hf download mlx-community/Qwen4-35B-A3B-oQ3e-mtp --local-dir ./Qwen4-35B-A3B-oQ3e-mtp

# Optional: preview first, then strip 333 unused vision tensors (-0.832 GiB, modifies shards in place)
python3 tools/strip_vision_mlx.py --model-dir ./Qwen4-35B-A3B-oQ3e-mtp --dry-run
python3 tools/strip_vision_mlx.py --model-dir ./Qwen4-35B-A3B-oQ3e-mtp

# Drop-in v1/v2 adapters (Apache 2.0: 5-bit GDN overlay, R5 MTP, shorter-thinking LoRA)
hf download fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters --local-dir ./adapters

# Optional upstream DFlash2 block-8 drafter (Apache 2.0)
hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir ./dflash2
```

### 2. Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 3. Serve Locally (`v2.0.0`, OpenAI API on `127.0.0.1:8000`)
```bash
./build/qwen4_engine \
  --model ./Qwen4-35B-A3B-oQ3e-mtp \
  --model-id qwen4-35b-a3b-turbo \
  --serve --host 127.0.0.1 --port 8000 \
  --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --attn-override ./adapters/native/v2/gdn_z5_o5_g64.safetensors \
  --mtp-override ./adapters/native/v2/mtp_override.safetensors \
  --lora ./adapters/native/lora_r16.safetensors --lora-scale 1.0 \
  --dflash ./dflash2 \
  --kv-q8
```
*(Omit `--dflash`, `--attn-override`, `--mtp-override`, `--lora`, or `--kv-q8` to run any subset or stock `oQ3e-mtp`.)*

### 4. Verify & Run Benchmarks
```bash
# Standalone unit tests (no model download required)
./build/test_lora
./build/test_prefix_cache_disk

# Hardware / checkpoint tests (set QWEN4_MODEL_DIR)
export QWEN4_MODEL_DIR=./Qwen4-35B-A3B-oQ3e-mtp
./build/test_metal_runtime
./build/test_safetensors
./build/test_qsa
./build/test_dflash

# Sealed deterministic eval suites (fast_50 / release_240)
(cd evals && shasum -a 256 -c MANIFEST.sha256)
python3 evals/run_phase2_eval.py --suite fast --backend url \
  --url http://127.0.0.1:8000 --model-id qwen4-35b-a3b-turbo \
  --out results/my_fast50.jsonl
```

### 5. Export Shorter-Thinking LoRA for PEFT / `oMLX`
```bash
python3 tools/shorter_think/export_hf_lora.py \
  --input ./adapters/native/lora_r16.safetensors \
  --out-dir ./exported_peft --format peft

python3 tools/shorter_think/export_hf_lora.py \
  --input ./adapters/native/lora_r16.safetensors \
  --out-dir ./exported_mlx --format mlx
```

## Results & Documentation
- [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — Phase 1/2 engineering report (hardware roofline, Metal 4 hot path, LSQ+ MTP distillation, native MLX LoRA, verified `oMLX` delta, and benchmark tables).
- [docs/HF_MODEL_CARD.md](docs/HF_MODEL_CARD.md) — Model card for all `v1` & `v2` drop-in weights (`native/v2/gdn_z5_o5_g64.safetensors`, `native/v2/mtp_override.safetensors`, `lora_r16.safetensors`), SHA-256 checksums, and disclosures.
- [RESULTS_TURBO.md](RESULTS_TURBO.md) — Phase 1 engineering ledger.

## Attribution & License
- Licensed under **Apache 2.0** ([LICENSE](LICENSE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0).
- Quantized checkpoint format & base quant: [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp), quantized with [`oMLX`](https://github.com/jundot/omlx) v0.8.5 (`oQ` / `oQe`, Apache 2.0).
- Optional DFlash2 drafter: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (Apache 2.0).
