# qwen4-m3pro-turbo

A standalone **C++20 / Objective-C++ / Metal 4** inference runtime for **Qwen4-35B-A3B** (35B total / ~3B active MoE) tuned for **36 GiB Apple Silicon (M3 Pro, macOS 26+)**.

Zero MLX, PyTorch, or llama.cpp dependencies in the C++ runtime—links only `-framework Metal` and `-framework Foundation` (plus a tiny `tiktoken` chat-template helper in `--serve` mode).

## What's New in `v3.0.0`
- **On-Policy `Q4_g64 + Q8` STE QAT `DFlash2` Drafter (`native/v3/dflash2/`, Apache 2.0):** Two-stage on-policy block-8 speculative drafter distilled directly against the live `oQ3e + gdn_z5_o5_g64 + shorter_think_lora` production stack (`2.05 CU` Round 1 on Colab L4 + `0.00 CU` Round 2 on local M3 Pro MPS across `650` diverse disjoint sequences / `136K` generated tokens, with exact MLX affine `Q4_g64` linear STE + per-row `Q8` candidate-selector codebook STE and depth-stratified anchor sampling). Lifted held-out `Q4_g64 + Q8` val acceptance `R_sel` from **`4.43 -> 5.25` (`+18.4%`)** and `k=7` survival from **`27.5% -> 41.5%` (`+14.0 pp`)**.
- **Sealed `release_240` (`--ctx-size 32768`, model-only, `0` swap):** **`209/240` (`87.1%`, gate `PASS`, McNemar `p=0.34`)**, lifting aggregate decode **`77.62 -> 87.58 tok/s` (`+12.8%`)**, median decode **`75.86 -> 94.01 tok/s` (`+23.9%`)**, draft acceptance **`55.4% -> 78.7%` (`+23.3 pp`)**, and cutting 240-task wall-clock to **`1,723.1 s`** (**`1.08×`** vs. `v2.0.0`, **`1.93×`** vs. `v1`).
- **Sealed `fast_50` (`50` dev tasks):** New record **`47/50` (`94.0%`, `0` paired losses vs. `v2.0.0`/`S1`)**, with `tool_calling` jumping **`58.9 -> 109.7 tok/s` (`1.86×`, `92.0%` accept)**.
- **Clean-Room Metal 4 Decode & Sparse QSA Prefill Kernels:**
  - `M=8` verify latency cut from **`54.90 -> 51.04 ms` (`-7.0%`)** dense and **`58.48 -> 54.10 ms` (`-7.5%`)** sparse (`pos=8192`) via split-slice `moe_down`, HC+GDN fusion, and tuned Split-K4 QMM.
  - Zero-spill FP16 MMA sparse QSA prefill (`qsa_sdpa_sparse_gqa8_mma` + Q8 KV variant in `shaders/moe_prefill_seq.metal`) cut sparse `t_qsa_sdpa` by **`-37%`** (`505–514 -> 304–338 ms/chunk`), lifting aggregate `release_240` prefill from `508.6 -> 521.5 tok/s` (and long-context prefill `537 -> 556 tok/s`).
- **Transactional Opt-In `DEER v2` (`--deer-lambda`, OFF by default):** Exact `MtpHead::VocabMonitorState` + `logits` save/restore with tokenizer-backed code/scaffold guards and `256/256` + `32/32` forced-reject parity (`ALL PASS`). Defaults to **OFF**; opt-in safe defaults (`min_think=384, min_info=8, min_p=0.70, para=1`).
- **New Evaluation Firewall:** Added a disjoint hard dev suite (`evals/dev_hard_200.json`, `140` train / `60` val across HumanEval+, LiveCodeBench, AIME, MATH-500 L4–5) AND a SHA-256-locked unseen public graduation suite (`evals/public_unseen_v3.json`, `90` tasks, never touched during tuning).
- **Drop-In `v3` Weights on Hugging Face:** Published `native/v3/dflash2/` (`model.safetensors`, `config.json`, `summary.json`) alongside backward-compatible `v1`/`v2` weights at [`fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters`](https://huggingface.co/fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters).

## Core Architecture
- **Reclaimable low-RSS memory (`0 MiB` swap):** Maps safetensors weights read-only via zero-copy `mmap` (`newBufferWithBytesNoCopy` + `MTLResidencySet`) and demand-loads the 20.48B 4-bit per-layer n-gram embedding (PLE) table via a 64-thread `pread()` pool. Verified **`0.00 MB` swap growth** at **`150K`** (FP16 KV, `kv_alloc=3,732.5 MiB`, `peak_rss=927.9 MiB`) and **`256K`** (`--kv-q8`, `kv_alloc=4,043.0 MiB`, `peak_rss=1,126.9 MiB`).
- **Single-command-buffer Metal 4 speculative decode:** Supports both built-in `M=4` (`K=3`) MTP lossless verification (`0.011 ms/round` host overhead) and `M=8` (`K=7`) `DFlash2` block-diffusion drafting (`--dflash`) with adaptive post-draft length pruning (`QWEN4_DFLASH_ADAPT=2`), plus SAMD prompt lookup.
- **Persistent hybrid-state SSD prefix cache (`Q4PC0001`):** Atomically snapshots and restores full GDN recurrent state + QSA KV (`FP16` or `Q8`, isolated by flag) + MTP KV + multi-turn tails across server restarts (`48.20 s → 0.96 s` / `50.0×` on a 22.4K-token agent prompt, byte-identical greedy output).
- **Zero-copy overrides & unmerged FP16 LoRA (`shaders/lora.metal`):** `--attn-override` (5-bit GDN QAT), `--mtp-override` (distilled draft head), and `--lora` (`r <= 64` FP16 adapters across all 40 attention layers without touching quantized `mmap` weights; `+1.10 ms` verify delta). `--modes` dynamic expert pruning and `--deer-lambda` early exit are strictly opt-in and **disabled by default**.
- **OpenAI-compatible loopback server:** Early Token-0 SSE (`TCP_NODELAY`), `reasoning_content` separation, `reasoning_effort`, and JSON Schema-aware Qwen4 `<tool_call>` parsing.

## Benchmarks & Honest Disclosures (36 GiB Apple M3 Pro, macOS 26+)

*`fast_50` and `release_240` are custom deterministic (`temperature=0.0`, `X-oMLX-Cache-Store: off`) sealed suites (SHA-256 manifest in `evals/`). `public_unseen_v3.json` (`90` tasks: 30 HumanEval+, 30 LiveCodeBench, 30 AIME) is a SHA-256-locked unseen graduation suite run one-shot with zero tuning. Small score deltas between runs with identical target weights reflect FP32 near-tie greedy trajectory variance (`McNemar p > 0.34`), not model drift.*

### 1. Sealed `release_240` Progression (`--ctx-size 32768`, Model-Only, `0` Swap)

| Milestone | Score | Agg. Decode | Median Decode | Accept | Total Wall | Long Context (`0` Swap) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **v1** (`oQ3e` + R3 MTP + LoRA `s=1.0`) | `205/240` (`85.4%`) | `~65 tok/s` | `~65–70 tok/s` | — | `3,321 s` (`1.00×`) | `150K` (`4/4` needles) |
| **v2.0.0** (`+ GDN Q5 + R5 MTP + DFlash2 M=8`) | `213/240` (`88.8%`) | `77.62 tok/s` | `75.86 tok/s` | `55.4%` | `1,863.9 s` (`1.78×`) | `150K` `4/4` w/ `--kv-q8`; `256K` verified |
| **v3.0.0** (`+ Sprint 1 Metal + On-Policy DFlash2 v3-R2`) | **`209/240` (`87.1%`, PASS)** | **`87.58 tok/s`** (`+12.8%`) | **`94.01 tok/s`** (`+23.9%`) | **`78.7%`** | **`1,723.1 s` (`1.93×`)** | **`150K` FP16 & `256K` Q8 (`0.00 MB` swap)** |

### 2. Sealed `fast_50` & One-Shot Unseen `public_unseen_v3`

| Suite | `v2.0.0` Baseline | **`v3.0.0` (`dflash2 v3-R2`)** | Delta |
| --- | --- | --- | --- |
| **`fast_50`** (`50` tasks) | `45/50` (`90.0%`), `med 71.10`, `acc 57.0%`, `374.3 s` | **`47/50` (`94.0%`, `b=0`)**, **`med 84.63`**, **`acc 77.6%`**, **`343.3 s`** (`tool_calling`: **`109.7 tok/s`**, `1.86×`) | `+2` pass, `+13.5 tok/s` med, `-31.0 s` |
| **One-Shot Sealed `public_unseen_v3`** (`90` tasks) | `66/90` (`73.3%`: HE+ `28/30`, AIME `20/30`, LCB `18/30`), `agg 70.79`, `med 90.55`, `acc 48.2%`, `2,465.6 s` | `62/90` (`68.9%`: HE+ **`28/30`**, AIME **`20/30`**, LCB `14/30`, `p=0.39`), **`agg 73.64`**, **`med 91.40`**, **`acc 73.6%`**, **`2,421.3 s`** | `+2.85 tok/s` agg, `+25.4 pp` accept, `-44.3 s` |

### 3. Killed Experiments (Falsified by Strict Gates — Not Shipped)
- **2-bit routed-expert QAT (`6.81 CU`):** `fast_50` fell `45/50 → 40/50` and wall-clock took **43% longer** (`2.11×` think bloat).
- **Counterfactual shorter-thinking LoRA (`7.24 CU`):** Collapsed to `31/50` (`code_trace 0/10`) on sealed `fast_50`.
- **Attention QAT (`N1_qsa_qo`):** Regressed `release_240` (`209 → 205/240`).
- **MoDES dynamic expert pruning (`--modes`):** Cut `M=8` `-4.5 to -8.4 ms`, but failed `fast_50` (`46 → 45/50` with `+15.2%` think bloat -> slower wall `342.2 → 361.3 s`). Kept opt-in, **OFF by default**.
- **FP16 prepacked prefill activations (`WS4`):** Exact parity (`cos=0.986`), `-108 ms/chunk` inside GEMM/MoE, **0.0% net 8K gain** (`512.5 → 512.2 tok/s`) due to prepack barriers. Reverted.
- **`M=10` / `M=12` fused verify kernels:** `M=10` verify measured `109.37 ms` vs. `51.04 ms` at `M=8`; `WS2-R2` empirical `R12` extrapolation (`6.52 < 7.2` break-even gate) confirmed `M=8` is the Pareto optimum on M3 Pro.
- **Local M3 Pro `max_seq=1600` ThinkPrune MLX LoRA (`WS1`):** Clean `0`-swap training (`20.3 GB` peak, `0 CU`), but `dev_hard val60` total think was `-0.7%` and `fast_50` dropped `46 → 44/50` (`-2` `code_trace`). Frozen `shorter_think_lora` retained.

## Requirements
- Apple Silicon Mac with **Metal 4** support (**macOS 26.0+**, tested on M3 Pro 36 GiB)
- Xcode / Command Line Tools (`clang++`, `cmake >= 3.24`)
- Python 3.10+ with `tiktoken` (for `--serve` chat template rendering) and `torch`/`mlx` (only if running adapter distillation/conversion scripts)

## Quick Start

### 1. Download Base Checkpoint & `v3` Drop-In Adapters (Including Distilled DFlash2)
```bash
# Base Apache 2.0 quantized checkpoint
hf download mlx-community/Qwen4-35B-A3B-oQ3e-mtp --local-dir ./Qwen4-35B-A3B-oQ3e-mtp

# Optional: preview first, then strip 333 unused vision tensors (-0.832 GiB, modifies shards in place)
python3 tools/strip_vision_mlx.py --model-dir ./Qwen4-35B-A3B-oQ3e-mtp --dry-run
python3 tools/strip_vision_mlx.py --model-dir ./Qwen4-35B-A3B-oQ3e-mtp

# Drop-in v1/v2/v3 adapters (Apache 2.0: 5-bit GDN overlay, R5 MTP, shorter-thinking LoRA, v3 on-policy DFlash2)
hf download fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters --local-dir ./adapters
```

### 2. Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 3. Serve Locally (`v3.0.0`, OpenAI API on `127.0.0.1:8000`)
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
  --dflash ./adapters/native/v3/dflash2 \
  --kv-q8
```
*(Omit `--dflash`, `--attn-override`, `--mtp-override`, `--lora`, or `--kv-q8` to run any subset or stock `oQ3e-mtp`. Pass `--deer-lambda 0.96` for optional transactional early exit during `<think>`.)*

### 4. Verify & Run Benchmarks
```bash
# Standalone unit tests (no model download required)
./build/test_lora
./build/test_prefix_cache_disk

# Hardware / checkpoint tests (set QWEN4_MODEL_DIR)
export QWEN4_MODEL_DIR=./Qwen4-35B-A3B-oQ3e-mtp
./build/test_metal_runtime
./build/test_safetensors
./build/test_moe
./build/test_qsa
./build/test_gdn
./build/test_hc_norm

# Sealed deterministic eval suites (fast_50 / release_240 / public_unseen_v3)
(cd evals && shasum -a 256 -c MANIFEST.sha256 && shasum -a 256 -c PUBLIC_MANIFEST.sha256)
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
- [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — Phase 1/2 engineering report (hardware roofline, Metal 4 hot path, LSQ+ MTP distillation, native MLX LoRA, and benchmark tables).
- [docs/HF_MODEL_CARD.md](docs/HF_MODEL_CARD.md) — Model card for all `v1`, `v2`, and `v3` drop-in weights (`native/v3/dflash2/`, `native/v2/gdn_z5_o5_g64.safetensors`, `native/v2/mtp_override.safetensors`, `lora_r16.safetensors`), SHA-256 checksums, and disclosures.
- [RESULTS_TURBO.md](RESULTS_TURBO.md) — Phase 1 engineering ledger.

## Attribution & License
- Licensed under **Apache 2.0** ([LICENSE](LICENSE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0).
- Quantized checkpoint format & base quant: [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp), quantized with [`oMLX`](https://github.com/jundot/omlx) v0.8.5 (`oQ` / `oQe`, Apache 2.0).
- Upstream DFlash2 block-diffusion architecture reference: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache 2.0).
