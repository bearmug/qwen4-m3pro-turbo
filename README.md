# qwen4-m3pro-turbo

A standalone **C++20 / Objective-C++ / Metal 4** inference runtime for **Qwen4-35B-A3B** (35B total / ~3B active MoE) tuned for **36 GiB Apple Silicon (M3 Pro, macOS 26+)**.

Zero MLX, PyTorch, or llama.cpp dependencies in the C++ runtime—links only `-framework Metal` and `-framework Foundation` (plus a tiny `tiktoken` chat-template helper in `--serve` mode).

## What It Does
- **Reclaimable low-RSS memory (`0 MiB` swap up to 150K context):** Maps safetensors weights read-only via zero-copy `mmap` (`newBufferWithBytesNoCopy` + `MTLResidencySet`) and streams the 20.48B 4-bit per-layer n-gram embedding (PLE) table on demand via a 64-thread `pread()` pool. Peak private RSS: **`687 MiB`** in server mode (`188 MiB` in the 150K benchmark, `4.08 GiB` FP16 KV allocation).
- **Single-command-buffer Metal 4 speculative decode:** `M=4` (`K=3` draft + 1 target) verify with GPU Top-32 lossless rejection sampling (`0.011 ms/round` host overhead) and optional drop-in `--mtp-override` distilled draft head (`75.94 tok/s` warm decode in `test_mtp_accept`, up to `85.22 tok/s` on reasoning; `67.8–70.2 tok/s` on Holdout v1).
- **150K sparse context verified on 36 GiB:** FP16 QSA/MTP KV + tiled block-key indexer (`8×` traffic reduction) + shared-KV GQA-8 sparse prefill (`qsa_sdpa_sparse_gqa8`) + cache-only MTP catch-up (`DraftOutput::None`) → `4/4` exact needle retrieval from 32K to 150K tokens (`69.35 tok/s` at 128K, `62.60 tok/s` at 150K, `0` swap growth).
- **Persistent hybrid-state SSD prefix cache (`Q4PC0001`):** Atomically snapshots and restores full GDN recurrent state + FP16 QSA KV + MTP KV + multi-turn tails across server restarts (`48.20 s → 0.96 s` / `50.0×` on a 22.4K-token agent prompt, byte-identical greedy output).
- **Zero-copy drop-in overrides & unmerged FP16 LoRA (`shaders/lora.metal`):** Supports `--mtp-override` (distilled draft head), `--attn-override` (replacement attention projections with mixed group sizes, fingerprinted into the disk prefix cache), and `--lora` (`r <= 64` FP16 adapters across all 40 attention layers without touching quantized `mmap` weights; `+1.10 ms` / `+2.6%` verify delta, `16/16` exact MLX-vs-Metal parity).
- **OpenAI-compatible loopback server:** Early Token-0 SSE (`TCP_NODELAY`, `-105–155 ms` TTFT), `reasoning_content` separation, `reasoning_effort`, and JSON Schema-aware Qwen4 `<tool_call>` parsing.

## Requirements
- Apple Silicon Mac with **Metal 4** support (**macOS 26.0+**, tested on M3 Pro 36 GiB)
- Xcode / Command Line Tools (`clang++`, `cmake >= 3.24`)
- Python 3.10+ with `tiktoken` (for `--serve` chat template rendering) and `mlx` (only if running `tools/strip_vision_mlx.py` or training a LoRA)

## Quick Start

### 1. Download Base Checkpoint & Strip Unused Vision Weights (Optional, Saves `0.83 GiB`)
Download [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (Apache 2.0, quantized from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) via `oMLX v0.8.5`), then optionally remove the unused vision tower:

```bash
# Dry run first
python3 tools/strip_vision_mlx.py --model-dir /path/to/Qwen4-35B-A3B-oQ3e-mtp --dry-run

# Strip 333 unused vision_tower.* tensors (-0.832 GiB)
python3 tools/strip_vision_mlx.py --model-dir /path/to/Qwen4-35B-A3B-oQ3e-mtp
```

### 2. Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 2b. Download Drop-In Adapters (Optional, `~54 MB`, Apache 2.0)
Pre-trained distilled MTP draft head (`31.5 MB`) and shorter-thinking LoRA (`22.6 MB`, plus pre-converted `oMLX` and `PEFT` exports) are published at [`fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters`](https://huggingface.co/fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters):

```bash
hf download fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters --local-dir ./adapters
```

### 3. Serve Locally (OpenAI API on `127.0.0.1:8000`)
```bash
./build/qwen4_engine \
  --model /path/to/Qwen4-35B-A3B-oQ3e-mtp \
  --model-id qwen4-35b-a3b-turbo \
  --serve --host 127.0.0.1 --port 8000 \
  --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --mtp-override ./adapters/native/mtp_override.safetensors \
  --lora ./adapters/native/lora_r16.safetensors \
  --lora-scale 1.0
```

*(Omit `--mtp-override` and/or `--lora` to run stock `oQ3e-mtp` weights.)*

### 4. Verify & Run Benchmarks
```bash
# Standalone tests (no model download required)
./build/test_lora
./build/test_prefix_cache_disk

# Tests that inspect the checkpoint (set QWEN4_MODEL_DIR)
export QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-oQ3e-mtp
./build/test_metal_runtime
./build/test_safetensors

# Sealed deterministic eval suites (fast_50 / release_240)
(cd evals && shasum -a 256 -c MANIFEST.sha256)
python3 evals/run_phase2_eval.py --suite fast --backend url \
  --url http://127.0.0.1:8000 --model-id qwen4-35b-a3b-turbo \
  --out results/my_fast50.jsonl
```

### 5. Export Shorter-Thinking LoRA for PEFT / `mlx-lm` / `oMLX`
```bash
python3 tools/shorter_think/export_hf_lora.py \
  --input ./adapters/native/lora_r16.safetensors \
  --out-dir ./exported_peft --format peft

python3 tools/shorter_think/export_hf_lora.py \
  --input ./adapters/native/lora_r16.safetensors \
  --out-dir ./exported_mlx --format mlx
```

## Results & Documentation
- [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — Complete engineering report: hardware roofline, Metal 4 hot path, `M=4/5/6` register cliff, LSQ+ MTP distillation, killed 2-bit QAT gate, native MLX LoRA, verified `oMLX` delta, and full `Holdout v1` / `fast_50` / `release_240` tables.
- [docs/HF_MODEL_CARD.md](docs/HF_MODEL_CARD.md) — Model card for the drop-in ~54 MB customizations (`mtp_override.safetensors` + `lora_r16.safetensors`), SHA-256 checksums, and PEFT/`mlx-lm` export instructions.
- [RESULTS_TURBO.md](RESULTS_TURBO.md) — Phase 1 engineering ledger (Turbo v1–v3, R1–R4 distill progression, 32K–150K needle suite).

## Attribution & License
- Licensed under **Apache 2.0** ([LICENSE](LICENSE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0).
- Quantized checkpoint format & base quant: [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp), quantized with [`oMLX`](https://github.com/jundot/omlx) v0.8.5 (`oQ` / `oQe`, Apache 2.0).
