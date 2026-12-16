# qwen4-m3pro-turbo

A standalone **C++20 / Objective-C++ / Metal 4** inference runtime for **Qwen4-35B-A3B** (35B total / ~3B active MoE) tuned for **36 GiB Apple Silicon (M3 Pro, macOS 26+)**.

Zero MLX, PyTorch, or llama.cpp dependencies in the C++ runtime—links only `-framework Metal` and `-framework Foundation` (plus a tiny `tiktoken` chat-template helper in `--serve` mode).

## What's New in `v4.0.0`
- **Multi-Sequence Batched Metal 4 Decode (`B=1..8`) + Live OpenAI `"n": 2..8` Serving:**
  - True batched Metal decode (`8` tightly allocated sequence slots, lazy init with `0` extra RAM when `n=1`, `2.44 GiB` FP16 on first `n>1`, `copy_batch_slot` 1× prefill clone, dynamic lane compaction, per-lane `top32` sampling, `0` swap).
  - Parallelized batched PLE gather (`gather_batch_lanes_sync` with `grain=2` + batch deduplication in `src/ple_prefetch.{h,mm}`) slashed `L=4096 B=8` CPU PLE latency **`25.3×`** (`13.365 → 0.528 ms`).
  - Measured M3 Pro scaling (`results/v4_trackb_batched_decode.json` & `results/v4_trackb_l4096_ple_fix.json`): `L=256` `B=1 38.67 → B=4 92.53 (2.39×) → B=8 131.94 tok/s (3.41×)`; `L=4096` `B=1 35.66 → B=4 86.75 (2.43×) → B=8 122.65 tok/s (3.44×)`. Live `:8000` OpenAI `"n"` wall-clock (`tools/bench_openai_batch_n.py`): `n=4` **`3.81×`** (`83.6 tok/s`), `n=8` **`3.66×`** (`120.2 tok/s` end-to-end vs. serial speculative `n=1`).
- **In-Memory Hybrid `RadixPrefixCache` DAG + Opt-In NEON Packed `FP16` GDN (`--radix-gdn-codec fp16`):**
  - Exact shared-prefix tree caching for branching agentic / tree-of-thought prompts (`15.8×–27.2×` warm branching TTFT, `50×` at 22.4K, byte-identical greedy output; unit-tested in `./build/test_prefix_cache_radix`).
  - Opt-in `--radix-gdn-codec fp16` halves per-checkpoint GDN recurrent state (`62.9 → 31.5 MiB`, `rel_frob=1.8e-4`, unpacks faster than FP32 `memcpy` via NEON), retaining `11/11` vs. `7/11` branches under `600 MiB` (`1.61×` faster continuation TTFT).
- **2-Hop Dependency-Closure Cold-Prefill Compressor (`tools/prefill_compress/`):**
  - Opt-in client/tool-side codebase compressor (`16.8–33.7 ms` CPU) evaluated on 24 real `qwen4-m3pro-turbo` queries (`12` Python + `12` C++/Metal, forced cold `cached_tokens=0`): `16K` `dep_q4` **`3.85×`** faster cold TTFT (`36.35 → 9.44 s`, `100%` evidence retention, `18/24` exact match vs. `18/24` full); `32K` `dep_q4` **`4.10×`** (`76.91 → 18.75 s`, `100%` retention, `0/24` true semantic regressions) and `dep_q8` **`8.28×`** (`76.91 → 9.28 s`, `1/24` true semantic regression).
- **In-Engine `0 ms` `</think>` Budget-Forcing (`--think-budget-reserve`, `--max-thinking-tokens`, OFF by default):**
  - Rescues reasoning-starvation cutoffs with zero overhead when enabled (`dev_val60`: `51/60 → 53/60` model-only, AIME `7/10 → 9/10`, `-12.2%` think tokens, `-10.1%` wall). Kept **OFF by default (`0`)** to preserve bit-exact baseline parity.
- **Strictly Separated `exec_certified` v4.1 Harness (`tools/exec_certified/v4_hard_solver.py`):**
  - Opt-in code/math verification wrapper (strictly separated from model-only scores): `dev_val60` `56/60` (`+5` wins, `0` losses, AIME `10/10`, MATH-500 `20/20`).
- **Graduated `v4.0.0` Model-Only Parity & Zero-Swap Verification (Same `v3` Adapter Weights, `0` New Weight Files Required):**
  - Sealed `release_240`: **`210/240` (`87.5%`, `+1` over `v3.0.0` `209/240`, `78.9%` accept)**.
  - One-shot sealed `public_unseen_v3` (`PUBLIC_MANIFEST.sha256: OK` before & after): **`62/90` (`68.9%`, exact per-category match: HE+ `28/30`, AIME `20/30`, LCB `14/30`, `med_dec 90.68`, `acc 73.8%`)**.
  - Long-context memory: **`0.00 MB` swap growth** at both **`150K`** (FP16 KV, `kv_alloc=3,822.1 MiB`, `peak_rss=253.2 MiB`) and **`256K`** (`--kv-q8`, `kv_alloc=4,043.0 MiB`, `peak_rss=265.7 MiB`).

## Previous Milestone (`v3.0.0`)
- **On-Policy `Q4_g64 + Q8` STE QAT `DFlash2` Drafter (`native/v3/dflash2/`, Apache 2.0):** Two-stage on-policy block-8 speculative drafter distilled directly against the live `oQ3e + gdn_z5_o5_g64 + shorter_think_lora` production stack (`2.05 CU` Round 1 on Colab L4 + `0.00 CU` Round 2 on local M3 Pro MPS across `650` diverse disjoint sequences / `136K` generated tokens). Lifted held-out `Q4_g64 + Q8` val acceptance `R_sel` from **`4.43 -> 5.25` (`+18.4%`)** and `k=7` survival from **`27.5% -> 41.5%` (`+14.0 pp`)**.
- **Clean-Room Metal 4 Decode & Sparse QSA Prefill Kernels:** `M=8` verify `54.90 -> 51.04 ms` (`-7.0%`) dense and `58.48 -> 54.10 ms` (`-7.5%`) sparse (`pos=8192`); zero-spill FP16 MMA sparse QSA prefill (`-37%` `t_qsa_sdpa`); transactional opt-in `DEER v2` (`--deer-lambda`, OFF by default); evaluation firewall (`dev_hard_200.json` + SHA-256-locked `public_unseen_v3.json`).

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
| **v3.0.0** (`+ Sprint 1 Metal + On-Policy DFlash2 v3-R2`) | `209/240` (`87.1%`, PASS) | **`87.58 tok/s`** (`+12.8%`) | **`94.01 tok/s`** (`+23.9%`) | `78.7%` | **`1,723.1 s` (`1.93×`)** | `150K` FP16 & `256K` Q8 (`0.00 MB` swap) |
| **v4.0.0** (`+ RadixPrefixCache, B=1..8 Batched Decode, OpenAI n=2..8`) | **`210/240` (`87.5%`, PASS)** | `68.96 tok/s`* | `77.75 tok/s`* | **`78.9%`** | `1,943.0 s`* | **`150K` FP16 (`253 MiB` RSS) & `256K` Q8 (`266 MiB` RSS), `0.00 MB` swap** |

*\*Note on `v4.0.0` `release_240` timing: the `v4.0.0` `release_240` pass ran during active desktop/browser GPU contention (`210/240`, `+1` over `v3.0.0`, `78.9%` accept); on an idle machine during `public_unseen_v3` (below), `v4.0.0` matches `v3.0.0` single-stream throughput (`HE+` median `123.33` vs. `120.13 tok/s`; overall `med_dec 90.68` vs. `91.40 tok/s`).*

### 2. Sealed `fast_50`, One-Shot Unseen `public_unseen_v3`, & `v4.0.0` Systems Multipliers

| Benchmark / Workload | Baseline | **`v4.0.0` Measured** | Speedup / Delta |
| --- | --- | --- | --- |
| **`fast_50`** (`50` dev tasks, model-only) | `v2.0.0`: `45/50` (`90.0%`), `med 71.10`, `374.3 s` | **`47/50` (`94.0%`, `b=0`)**, **`med 84.63`**, **`acc 77.6%`**, **`343.3 s`** (`tool_calling`: **`109.7 tok/s`**) | `+2` pass, `+13.5 tok/s`, `-31.0 s` |
| **One-Shot Sealed `public_unseen_v3`** (`90` unseen tasks, `PUBLIC_MANIFEST.sha256: OK`) | `v3.0.0`: `62/90` (`68.9%`: HE+ `28/30`, AIME `20/30`, LCB `14/30`), `agg 73.64`, `med 91.40`, `acc 73.6%`, `2,421.3 s` | **`62/90` (`68.9%`: HE+ `28/30`, AIME `20/30`, LCB `14/30`)**, **`agg 73.04`**, **`med 90.68`**, **`acc 73.8%`**, `2,491.1 s` | Exact `0`-regression parity across all 3 categories |
| **Batched Multi-Sequence Decode (`B=8`, `L=256` / `L=4096`, `0` swap)** | `B=1`: `38.67` (`L=256`) / `35.66 tok/s` (`L=4096`) | **`B=8`: `131.94 tok/s` (`L=256`) / `122.65 tok/s` (`L=4096`)**; live OpenAI `"n"=4` **`83.6 tok/s`**, `"n"=8` **`120.2 tok/s`** | **`3.41×–3.44×`** Metal / **`3.66×–3.81×`** live OpenAI `"n"` wall |
| **Warm Branching TTFT (`RadixPrefixCache` + `--radix-gdn-codec fp16`)** | Cold prefill (`16K` / `22.4K`) | `15.8×–27.2×` branching TTFT (`50.0×` at 22.4K), `11/11` vs. `7/11` branches retained under `600 MiB` | **`15.8×–50.0×`** warm TTFT (`1.61×` tighter-budget continuation) |
| **Cold Repo Prefill (`tools/prefill_compress/`, 24 real queries)** | Full cold prefill (`16K`: `36.35 s`; `32K`: `76.91 s`) | `16K dep_q4`: **`9.44 s`** (`100%` ret., `18/24`); `32K dep_q4`: **`18.75 s`** (`100%` ret., `0` sem. reg.); `32K dep_q8`: **`9.28 s`** (`1` sem. reg.) | **`3.85×–8.28×`** cold TTFT (`17–34 ms` CPU) |
| **Opt-In Budget-Forcing & `exec_certified` v4.1 (`dev_val60`, strictly separated)** | Model-only base: `51/60` (`AIME 7/10`, `1,136 s`) | Opt-in `--think-budget-reserve 1024`: **`53/60`** (`AIME 9/10`, `-10.1%` wall); `exec_certified` v4.1: **`56/60`** (`AIME 10/10`, `MATH-500 20/20`) | `+2` model-only / `+5` verified (`0` losses) |

### 3. Killed Experiments (Falsified by Strict Gates — Not Shipped)
- **Single-stream lossless decode saturation (all falsified at `0–0.71 CU`):**
  - **`DFlash2 v4` long-horizon + first-mismatch distillation (Colab T4 FP32, `0.71 CU`):** `R_sel` moved only `5.2307 -> 5.2494` (`+0.0187`, `R12_extrap=6.512 < 7.2`) — proves 5-layer `DFlash2 v3-R2` is at architectural capacity.
  - **MoE mass-adaptive Top-k pruning (`0 CU`):** Across `81,920` router distributions, `K=4` holds only `61.62%` mass and `tau=0.97` requires `mean_K = 7.998/8.0`.
  - **`oQ3e` weight Shannon entropy coding (`0 CU`):** Measured `H = 2.995/3.0 bits` (shared MLP, `1.002×`) and `H = 2.842/3.0 bits` (routed experts, `1.055×`), ruling out `DFloat11`-style entropy coding on `Q3`.
  - **`EVICT` calibrated stopping over `ADAPT=2` (`0 CU`):** 5-fold OOF cross-fit reached `+0.55%` (`85.61` vs. `85.15 tok/s`), failing the `+4.0%` gate.
  - **Mid-pass Layer-8 suffix eviction `M=8 → M=4` (`0 CU`):** On `ADAPT=2`-selected `M=8` rounds, `67.2%` accept all 8 tokens and `P(a <= 4 | M=8) = 18.2%` — even a 100% zero-overhead trajectory oracle caps out at **`+2.14%`** on our `v3/v4` `FAST` curve (`< +4.0%` gate).
  - **History draft reranking (`+3.6%`), blind CEGIS (`0/4`), and default thinking-mode structural FSM skipping (`4.24%` E2E upper bound across `192` structured tasks before state-update cost).**
- **On-policy `oQ3e` RLVR / SimPO / RFT LoRA (`0 CU` local MLX causal ablations):** Both SimPO (`pref_weight=0.4`) and pure Winner RFT (`pref_weight=0.0`) dropped `fast_50` `47 -> 45/50` (`code_trace 6–7/10`) due to stochastic `high`-effort winners vs. `low`-effort deployment; rank-32 interpolation scored `46/50`. Frozen `47/50` champion LoRA retained.
- **Earlier `v3` kills retained:** 2-bit routed-expert QAT (`6.81 CU`, `45 -> 40/50`, `2.11×` think bloat), counterfactual shorter-thinking LoRA (`7.24 CU`, `31/50`), `N1_qsa_qo` attention QAT (`209 -> 205/240`), `--modes` dynamic expert pruning (`46 -> 45/50`, kept opt-in OFF), `WS4` FP16 prepacked prefill (`0.0%` net 8K gain), `M=10`/`M=12` verify kernels (`109.37 ms` / `R12=6.52 < 7.2`), local `max_seq=1600` ThinkPrune LoRA (`46 -> 44/50`).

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

### 3. Serve Locally (`v4.0.0`, OpenAI API on `127.0.0.1:8000`)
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
*(Omit `--dflash`, `--attn-override`, `--mtp-override`, `--lora`, or `--kv-q8` to run any subset or stock `oQ3e-mtp`. Pass `--radix-gdn-codec fp16` for 2× tighter in-memory radix branch budgets, `--think-budget-reserve 1024` for opt-in `0 ms` `</think>` starvation rescue, or send `"n": 2..8` (`stream: false`) to `/v1/chat/completions` for batched multi-choice Metal decode. `--deer-lambda` and `--modes` remain opt-in and OFF by default.)*

### 4. Verify & Run Benchmarks
```bash
# Standalone unit tests (no model download required)
./build/test_lora
./build/test_prefix_cache_disk
./build/test_prefix_cache_radix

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
