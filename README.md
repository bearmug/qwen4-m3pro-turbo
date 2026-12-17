# qwen4-m3pro-turbo

A standalone **C++20 / Objective-C++ / Metal 4** inference runtime for **Qwen4-35B-A3B** (35B total / ~3B active MoE) engineered for **36 GiB Apple Silicon (M3 Pro, macOS 26+)**.

**Stock `oQ3e` model weights by default.** Zero MLX, PyTorch, or llama.cpp dependencies in the C++ runtime—links only `-framework Metal` and `-framework Foundation` (plus a tiny local `tiktoken` chat-template helper in `--serve` mode). Optional speculative acceleration (`DFlash2`), shorter-thinking adapters (`Fast Answers`), budget-aware reasoning rescue (`ThinkLoopGuard`), and multi-answer plurality early-stop (`Quorum`) are modular and strictly opt-in.

---

## Headline Numbers (36 GiB Apple M3 Pro, macOS 26+, `0.00 MB` Incremental Swap)

| Capability | Measured Result | Notes & Disclosures |
| --- | --- | --- |
| **Desktop Coexistence (32K serve)** | **`3.58–3.71 GiB`** dirty footprint (naked) / **`4.05 GiB`** (full stack) | **`4.4×–5.0×` smaller** than stock `oMLX v0.8.6` (`18 GB` / `17 GB` dirty) on the same `oQ3e` checkpoint; `metal_allocated` is `19.51–20.25 GiB` (`19,979–20,736 MiB`) via reclaimable zero-copy `mmap` |
| **3-Way E2E vs. Stock `oMLX v0.8.6`** *(60 public tasks: 30 HE+ + 30 BFCL v3)* | **`1.63×` faster wall** (`1.44×` outlier-trimmed) full stack; **`1.32×` (`1.16×` trimmed)** pure naked | `56/60` (`130.4 s`) full / `55/60` (`161.7 s`) naked vs. `52/60` (`212.8 s`) stock `oMLX` (Lightning MTP `d=3`); discloses `29.0 s` `HumanEval/10` outlier on `oMLX` |
| **High-Acceptance Single-Stream Decode** | **`115.0 tok/s`** med (`134.1` peak) on `HumanEval+` (164); **`104.4 tok/s`** med on `BFCL v3` (120) | `85.9%` / `88.6%` draft accept with `--dflash`; high-entropy prose runs at `~39–60 tok/s` on uncrowded RAM |
| **Batched Multi-Sequence Decode (`B=1..8`)** | **`131.9 tok/s`** (`B=8, L=256`, **`3.41×`**) / **`122.7 tok/s`** (`L=4096`, **`3.44×`**); **`113.4 tok/s`** live `"n": 8` (20-task public workload) | Lazy `+2.44 GiB` Metal only on first `n>1`, `0.00 MB` incremental swap; **`Quorum`** cuts another **`-8.4%` to `-20.8%`** wall with **zero plurality flips** |
| **Reasoning-Budget Rescue (`ThinkLoopGuard`)** | **`+4.21 pp`** blind accuracy (`296 → 312/380 = 82.11%`, `p = 0.00086`, **`+19/-3`**), **`-77%`** length fails (`39 → 9`) | One unified opt-in preset across 6 unseen suites (`GPQA70` `67.1% → 84.3%`, `18 → 0` length fails; `MATH60` `+1/-0` zero losses) |
| **Warm & Cold TTFT** | **`15.8×–27.2×`** warm branching (`RadixPrefixCache` + FP16 GDN); **`50.0×`** at `22.4K` (`48.20 → 0.96 s`) | Byte-identical warm reuse; opt-in 2-hop cold repo compressor reaches **`3.85×–8.28×`** cold TTFT at `16K–32K` |
| **Long Context (`0.00 MB` Incremental Swap)** | **`150K` FP16 KV** (`285 MiB` RSS, `6.19 GiB` footprint) & **`256K` `--kv-q8`** (`346 MiB` RSS, `6.60 GiB` footprint) | Verified `0.00 MB` incremental swap growth on the frozen `v4.1.0` binary; `4/4` verbatim needle retrieval validated through `150K` |

*Throughput and accuracy depend on workload and available RAM headroom. See [Honest Disclosures](#honest-disclosures--memory-accounting) below.*

---

## What's New in `v4.1.0`

All `v4.1.0` features are additive, backward-compatible, and run on the existing `oQ3e` checkpoint (and optional `v1`–`v3` adapters) with **zero new weight files**. All generation-affecting features (`ThinkLoopGuard` and `Quorum`) are **OFF by default** in the raw OpenAI-compatible HTTP API (`choices[i].confidence` is read-only local metadata included on batched `n > 1` responses):

1. **Windowed, Math-Safe `ThinkLoopGuard` + Cap-Aware Reserve (`src/think_guard.h`, OFF by default):**
   - Shared zero-allocation C++ guard wired into both single-stream speculative decode (`src/engine.mm`) and batched `n=2..8` serving (`src/server.mm`).
   - **Cap-aware reserve (`--think-budget-reserve`):** Automatically scales down on short `max_tokens` caps (`effective_reserve = min(reserve, max_tokens / 4)`) so short completions retain answer budget without starving `<think>`.
   - **Rolling-window 12-gram loop detection (`--think-loop-min-tokens`, `--think-loop-repeat-12gram`, `--think-loop-window` bounded `<= 65536`, `--think-loop-min-span`):** Uses a rolling token window (default `512`) so distant mathematical setup never falsely latches, plus a minimum span (`span=10`) to ignore legitimate short algebraic repetitions.
   - Tested with a Release-safe C++ unit + 24,000-case fuzz suite (`./build/test_think_guard`).
2. **Batched Irreversible Plurality `Quorum` Early-Stop (`src/batch_quorum.h`, OFF by default):**
   - For batched OpenAI `"n": 3..8` voting calls, pass `"quorum_mode": "auto" | "mcq" | "boxed"` (optionally `"quorum_min_agree"`).
   - Cancels remaining unfinished lanes the moment the parsed plurality winner cannot be overtaken (`c1 > c2 + active`), including canonical integer normalization (`019 → 19`).
   - Verified on blind `B=4` (`41/50 → 41/50`, **`+0/-0` zero flips**, `-8.4%` overall / `-12.5%` on `MATH-500`) and `B=8` (`28/30 → 28/30`, `-20.8%` wall). Unit-tested in `./build/test_batch_quorum`.
3. **Strictly Local Per-Lane `DeepConf` Confidence Stats (`choices[i].confidence` on `n > 1`):**
   - Computes local Top-32 log-probability confidence metrics (`conf_mean`, `conf_min_win64`, `conf_min_win256`, `conf_tail128`, `sampled_prob_mean`, excluding forced `</think>` tokens) and returns them inside the loopback HTTP JSON response (`127.0.0.1` only; zero outbound network calls).
   - Online `DeepConf` pruning/weighted voting was explicitly **deferred** after pre-registered blind evaluation scored `40/50` vs. `41/50` unweighted `Maj@4`.
4. **Stock-Weights-First Presets & Project-Disjoint Blind Validation (`tools/bench_blind_uncontaminated.py`):**
   - Defaults and Quick Start now lead with **stock `oQ3e` weights** (zero lossy adapter edits), framing `lora_r16 + gdn_z5_o5` honestly as an optional **Fast Answers** preset.
   - Adds a reproducible 380-task project-disjoint blind validation harness (`MBPP+ 60`, `BBH 60`, `GPQA 70`, `MMLU-Pro 70`, `IFEval 60`, `MATH-500 L4–5 60`; `75/75` pytest) and an opaque 3-way E2E runtime comparison harness (`tools/bench_e2e_3way_headline.py`).

---

## Architecture Overview

- **Bare-metal Metal 4 single-command-buffer decode (`src/metal_ctx.mm`, `src/engine.mm`):** Encodes an entire 40-layer pass into one `MTL4CommandBuffer` via `MTL4CommandQueue`, reusable `MTL4CommandAllocator`, `MTL4ArgumentTable` (64-bit GPU virtual addresses), persistent `MTLResidencySet`, and intra-encoder `MTLStageDispatch` barriers.
- **Zero-copy `mmap` + 64-thread `pread()` PLE (`src/safetensors.cpp`, `src/ple_prefetch.mm`):** Maps trunk weights read-only (`PROT_READ, MAP_PRIVATE`) into reclaimable GPU buffers (`newBufferWithBytesNoCopy`) and demand-loads the 20.48B 4-bit per-layer n-gram embedding (PLE) table over raw FDs overlapped with GPU Layer 0 (with parallel deduplicated gather for batched `B=2..8`).
- **Dual speculative engines:** Built-in `M=4` (`K=3`) lossless GPU Top-32 sampled MTP (`0.011 ms/round` host overhead) and optional `M=8` (`K=7`) `DFlash2` block-diffusion drafter (`--dflash`, `QWEN4_DFLASH_ADAPT=2`) plus SAMD prompt lookup.
- **Hybrid `RadixPrefixCache` DAG + Atomic SSD Persistence (`Q4PC0001`):** Caches full GDN recurrent state + QSA KV (`FP16` or `--kv-q8`) + MTP KV across branching agent trajectories (`--radix-gdn-codec fp16` halves per-branch GDN RAM `62.9 → 31.5 MiB` via NEON) and persists full state across server restarts.
- **True Multi-Sequence Batched Metal 4 Decode (`B=1..8`):** Lazy slot allocation (`0` extra RAM for `n=1`, `2.44 GiB` on first `n>1`), `copy_batch_slot` 1× prefill cloning, dynamic lane compaction, per-lane `ThinkLoopGuard`, and optional irreversible `Quorum` early-stop.
- **Strict loopback OpenAI API (`src/server.mm`):** Hard-enforced `127.0.0.1` (`INADDR_LOOPBACK`) binding with zero outbound telemetry in `src/`, early Token-0 SSE (`TCP_NODELAY`), `reasoning_content` separation, `reasoning_effort`, and JSON Schema-aware `<tool_call>` parsing.

---

## Requirements

- Apple Silicon Mac with **Metal 4** support (**macOS 26.0+**, tuned for 36 GiB M3 Pro)
- Xcode / Command Line Tools (`clang++`, `cmake >= 3.24`)
- Python 3.9+ with `tiktoken` (for `--serve` chat-template rendering; `torch`/`mlx` only if running optional distillation scripts)

---

## Quick Start & Recommended Presets

### 1. Download Base Checkpoint (and Optional Adapters)
```bash
# Base Apache 2.0 quantized checkpoint (stock weights — all you need for default serving)
hf download mlx-community/Qwen4-35B-A3B-oQ3e-mtp --local-dir ./Qwen4-35B-A3B-oQ3e-mtp

# Optional: preview first, then strip 333 unused vision tensors (-0.832 GiB in place)
python3 tools/strip_vision_mlx.py --model-dir ./Qwen4-35B-A3B-oQ3e-mtp --dry-run
python3 tools/strip_vision_mlx.py --model-dir ./Qwen4-35B-A3B-oQ3e-mtp

# Optional: download Apache 2.0 drop-in drafter (DFlash2 + R5 MTP) & Fast-Answers adapters
hf download fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters --local-dir ./adapters
```

### 2. Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 3. Choose a Serving Preset (`127.0.0.1:8000`)

#### Preset A — Stock `oQ3e` Default (Faithful Target Weights, Lowest Footprint)
Zero weight modifications, `~3.58–3.71 GiB` dirty footprint, built-in `M=4` MTP speculative decoding:
```bash
./build/qwen4_engine \
  --model ./Qwen4-35B-A3B-oQ3e-mtp \
  --model-id qwen4-35b-a3b-oq3e \
  --serve --host 127.0.0.1 --port 8000 \
  --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --kv-q8
```

#### Preset B — Stock `oQ3e` + `DFlash2` Speculative Acceleration *(Recommended When RAM Headroom Is Available)*
Same stock target weights, adding the `M=8` on-policy `DFlash2` drafter and distilled `R5` MTP head for up to `104–134 tok/s` on high-acceptance code/tool workloads:
```bash
./build/qwen4_engine \
  --model ./Qwen4-35B-A3B-oQ3e-mtp \
  --model-id qwen4-35b-a3b-turbo \
  --serve --host 127.0.0.1 --port 8000 \
  --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --mtp-override ./adapters/native/v2/mtp_override.safetensors \
  --dflash ./adapters/native/v3/dflash2 \
  --kv-q8
```

#### Preset C — Optional "Fast Answers" Preset *(Adds Shorter-Thinking LoRA + 5-bit GDN QAT)*
Opt-in lossy adapters that trim `<think>` length (`-12%` to `-29%`) and GDN weight reads (`-180 MiB`/step) for faster wall-clock answers when you accept a small workload-dependent quality trade-off:
```bash
./build/qwen4_engine \
  --model ./Qwen4-35B-A3B-oQ3e-mtp \
  --model-id qwen4-35b-a3b-fast \
  --serve --host 127.0.0.1 --port 8000 \
  --max-seq 65536 \
  --prefix-cache-dir ~/.cache/qwen4-prefix \
  --attn-override ./adapters/native/v2/gdn_z5_o5_g64.safetensors \
  --mtp-override ./adapters/native/v2/mtp_override.safetensors \
  --lora ./adapters/native/lora_r16.safetensors --lora-scale 1.0 \
  --dflash ./adapters/native/v3/dflash2 \
  --kv-q8
```

#### Opt-In `v4.1.0` Runtime Flags & Per-Request OpenAI JSON Options
- **Unified Safe `ThinkLoopGuard` (CLI or per-request JSON, OFF by default):**
  ```bash
  --think-budget-reserve 1024 \
  --think-loop-min-tokens 1024 \
  --think-loop-repeat-12gram 3 \
  --think-loop-window 512 \
  --think-loop-min-span 10
  ```
  *(Or pass `think_budget_reserve`, `think_loop_min_tokens`, `think_loop_repeat_12gram`, `think_loop_window`, `think_loop_min_span`, `max_thinking_tokens` per request in `/v1/chat/completions` JSON. Both mechanisms force `</think>` internally and report `think_budget_forced`.)*
- **Batched Multi-Answer Voting (`"n": 3..8`, `stream: false`, OFF by default):**
  Pass `"n": 4, "temperature": 0.6, "quorum_mode": "auto"` (`off | mcq | boxed | auto`) to cancel redundant straggler lanes once the parsed plurality winner is mathematically irreversible. Only use for majority-voting tasks (not `pass@k` or creative sampling).
- **Tighter Radix Prefix Branches:** Pass `--radix-gdn-codec fp16` for 2× tighter in-memory GDN branch budgets (`11/11` vs. `7/11` under `600 MiB`).

---

## Verified Benchmarks

### 1. Opaque 3-Way E2E Runtime Comparison vs. Stock `oMLX v0.8.6` (`60` Public Tasks)
Identical `oQ3e` base checkpoint, identical SSE client (`tools/bench_e2e_3way_headline.py`), exclusive GPU/RAM, `30` `HumanEval+` + `30` `BFCL v3` tasks:

| Runtime Configuration | Score (`60`) | Total Wall | Wall Speedup (Raw / Trimmed*) | `HE+` Med / Agg `tok/s` | `BFCL` Med / Agg `tok/s` | Dirty Footprint (`phys_footprint`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock `oMLX v0.8.6rc1`** *(Lightning MTP `d=3`)* | `52/60` (`86.7%`) | `212.8 s` | `1.00×` / `1.00×` | `83.3` / `79.9` | `71.7` / `74.5` | `~18 GB` (`~17 GB` dirty) |
| **`qwen4-m3pro-turbo` Naked** *(Stock `oQ3e`, `0` adapters)* | `55/60` (`91.7%`) | `161.7 s` | **`1.32×`** / **`1.16×`** | `105.0` / `95.6` | `87.8` / `85.8`† (`106.8` raw client) | **`3.58 GiB`** (`4.7×` smaller) |
| **`qwen4-m3pro-turbo` Full Stack** *(+ `DFlash2` + Fast Answers)* | **`56/60` (`93.3%`)** | **`130.4 s`** | **`1.63×`** / **`1.44×`** | **`115.5` / `109.4`** | **`106.3` / `106.6`** | **`4.05 GiB`** (`4.4×` smaller) |

*\*Outlier disclosure: stock `oMLX` hit a `29.04 s` (`2,048`-token) length cap on `HumanEval/10` (`2.87 s` on our naked engine); trimmed speedups exclude that single item. †BFCL aggregate TPS: `85.8 tok/s` is server-side aggregate decode (`85.84 tok/s`); raw client SSE aggregate logged `106.83 tok/s` because one buffered `<tool_call>` burst (`bfcl_multiple_12`) recorded `197,545.8 tok/s` client-side (`oMLX` `74.49` client / `74.47` server; full stack `106.60` client / `106.59` server). On full `164`-task `HumanEval+` and `120`-task `BFCL v3`, `qwen4-m3pro-turbo` + `DFlash2` measured **`115.02 tok/s` med** (`134.1` peak, `85.9%` accept) and **`104.41 tok/s` med** (`107/120 = 89.2%`, `88.6%` accept), respectively, with `0.00 MB` incremental swap.*

### 2. Project-Disjoint Blind Validation (`blind_380`, `temperature = 0.0`, `--no-cache`)
Frozen 380-task suite (`tools/bench_blind_uncontaminated.py`, verified `0` ID overlap and `0` normalized prompt-text SHA-256 overlap against all 10 prior corpora/evals, including two brand-new families `MBPP+` and `BBH`; note this checks project-disjointness, not base-model pretraining exposure):

| Suite (`n`) | Arm 1: Stock Naked `oQ3e` (`0` adapters, `0` DFlash2) | Arm 2: Full Stack (Guards OFF) | Arm 3: Full Stack + Unified Safe Guard | Arm 3 vs. Arm 2 (`+W/-L`, `p`) |
| --- | ---: | ---: | ---: | ---: |
| **`mbpp60`** *(brand-new)* | **`83.33%` (`50/60`)** | `76.67%` (`46/60`) | `78.33%` (`47/60`) | `+1.67 pp` (`+2/-1`, `p=1.000`) |
| **`bbh60`** *(brand-new)* | `93.33%` (`56/60`) | `93.33%` (`56/60`) | `93.33%` (`56/60`) | `+0.00 pp` (`+0/-0`, `p=1.000`) |
| **`gpqa70`** *(unseen)* | `68.57%` (`48/70`, `18` lf) | `67.14%` (`47/70`, `18` lf) | **`84.29%` (`59/70`, `0` lf)** | **`+17.14 pp` (`+13/-1`, `p=0.0018`)** |
| **`mmlu70`** *(unseen)* | `81.43%` (`57/70`) | `78.57%` (`55/70`) | **`81.43%` (`57/70`)** | `+2.86 pp` (`+2/-0`, `p=0.500`) |
| **`ifeval60`** *(unseen)* | `65.00%` (`39/60`) | `66.67%` (`40/60`) | **`66.67%` (`40/60`)** | `+0.00 pp` (`+1/-1`, `p=1.000`) |
| **`math60`** *(unseen L4–5)* | `88.33%` (`53/60`) | `86.67%` (`52/60`) | **`88.33%` (`53/60`)** | `+1.67 pp` (`+1/-0`, `p=1.000`) |
| **OVERALL (`380`)** | **`79.74%` (`303/380`)** | `77.89%` (`296/380`) | **`82.11%` (`312/380`)** | **`+4.21 pp` (`+19/-3`, `p=0.00086`)** |

- **Length-exhaustion failures (`finish_reason == "length"`):** `44` (Arm 1) → `39` (Arm 2) → **`9`** (Arm 3, **`-77%`**; `gpqa70` drove `12/16` net gains via starvation rescue, not universal intelligence lift).
- **Why stock `oQ3e` is the default:** Arm 2 vs. Arm 1 (`-1.84 pp`, `95% CI [-5.00, +1.32]`, `p=0.324`, `+15/-22`, confounded by drafter difference) is inconclusive rather than proof of equivalence, while on `public180` (`reasoning_effort="low"`) the adapters delivered `141/180` vs. `139/180` (`p=0.832`) at `1.25×` faster wall (`-28.7%` think tokens). Keeping stock weights default and Fast Answers opt-in gives users explicit control.

### 3. Blind Batched `B=4` Quorum & `B=8` Multi-Sequence Scaling (`0.00 MB` Incremental Swap)
- **Blind `B=4` Quorum (`n = 50`: `gpqa35 + math15`, `temp = 0.6`, Unified Safe Guard, aligned extractor):**
  - `Maj@4`: **`41/50 (82.00%) → 41/50 (82.00%)`** (**`+0/-0` zero flips**), wall `4,195.0 → 3,844.9 s` (**`1.09×`, `-8.4%`** overall; `math15` **`1.14×`, `-12.5%`**, `13/15` triggers), `39/50` triggers, `0` length fails, **`83.63 tok/s`** med batched decode, `+0.00 MB` incremental swap.
  - Pre-registered `DeepConf top50_min64` scored `40/50` (`-1` vs. unweighted `Maj@4`), confirming our decision to defer online `DeepConf` pruning.
- **Batched `B=8` Quorum (`GPQA-30`):** `28/30 → 28/30` (`+0/-0`), wall `2,809.4 → 2,224.1 s` (**`1.26×`, `-20.8%`**), `29/30` stops, `82` straggler lanes cancelled.
- **Pure Batched Metal 4 Throughput (`B=1..8`, `0.00 MB` incremental swap):** `L=256`: `38.67 → 92.53 (B=4) → 131.94 tok/s (B=8, 3.41×)`; `L=4096`: `35.66 → 86.75 (B=4) → 122.65 tok/s (B=8, 3.44×)` (after `25.3×` parallel PLE gather optimization); synthetic live OpenAI `"n"=4` `83.6 tok/s`, `"n"=8` `120.2 tok/s` (`113.4 tok/s` on the 20-task real public `"n"=8` workload).

### 4. Sealed Regression Suites & Systems Multipliers
- **`release_240` progression (`--ctx-size 32768`, `0` swap):** `v1` `205/240` (`3,321 s`) → `v2.0.0` `213/240` (`1,863.9 s`, `75.9` med) → `v3.0.0` `209/240` (`1,723.1 s`, **`94.0` med / `87.6` agg**) → `v4.0.0` **`210/240`** (`78.9%` accept).
- **`fast_50` on frozen `v4.1.0` binary:** **`47/50` (`94.0%`)**, **`84.64 tok/s`** med decode, `341.8 s` (exact parity with `v4.0.0`: `47/50`, `84.63 tok/s`, `343.3 s`).
- **One-shot sealed `public_unseen_v3` (`PUBLIC_MANIFEST.sha256: OK`, untouched):** **`62/90` (`68.9%`: HE+ `28/30`, AIME `20/30`, LCB `14/30`)**, `med 90.68 tok/s`, `accept 73.8%`.
- **Warm & Cold TTFT Multipliers:** `RadixPrefixCache` + `--radix-gdn-codec fp16` **`15.8×–27.2×`** warm branching TTFT (`50.0×` at `22.4K`, `48.20 → 0.96 s`, byte-identical); 2-hop cold repo prefill compressor (`tools/prefill_compress/`) **`3.85×–8.28×`** cold TTFT on `16K–32K` real queries (`17–34 ms` CPU).

---

## Honest Disclosures & Memory Accounting

1. **Full `/health` Memory Triple (Never RSS Alone):**
   - We report all three macOS counters: process `rss_mib` (`~175–346 MiB`), dirty non-reclaimable `phys_footprint_mib` (`3.58–3.71 GiB` naked / `4.05 GiB` full stack at 32K; `6.19–6.60 GiB` at `150K–256K`), and `metal_allocated_mib` (`19.51–20.25 GiB` / `19,979–20,736 MiB` including read-only reclaimable zero-copy `mmap` weights). All `0.00 MB` swap claims measure **incremental swap growth** during the run, distinct from pre-existing macOS system swap.
   - **36 GiB RAM-Headroom Note:** Because weights are reclaimable `mmap`, if heavy desktop apps (e.g., Docker/OrbStack + IDEs pushing system wired RAM past `~23 GiB`) crowd a 36 GiB Mac, `mmap`'d PLE pages can incur SSD page-ins and temporarily reduce prose TPS (with `0.00 MB` incremental swap and identical accuracy). Running stock naked `oQ3e` (`-757 MiB` lower Metal allocation than the full stack) provides extra headroom.
2. **Speculative Parity & Determinism:**
   - Built-in `M=4` MTP is verified `256/256` greedy parity (`TV = 0.0010` stochastic). Small score deltas between runs with identical target weights reflect FP32 near-tie greedy trajectory variance (`McNemar p > 0.34`), and historical `DFlash2` parity runs showed minor greedy divergence (`169/256`, plausible FP accumulation-order drift); `DFlash2` remains opt-in (`--dflash`).
3. **Privacy & Local-Only Execution:**
   - `src/server.mm` binds strictly to `127.0.0.1` (`INADDR_LOOPBACK`) and contains zero outbound sockets or telemetry. `choices[i].confidence` is purely local HTTP JSON. Note that the upstream `Qwen4` checkpoint tokenizer loaded by `tools/qwen4_chat_helper.py` executes checkpoint-provided Python encoding code (`encoding_qwen4.py`).
4. **Killed Experiments (Falsified by Strict Gates — Not Shipped):**
   - **5L & 8L prose-retrained `DFlash2` (`v4.1.0` pilot, `2.62 CU`):** Disjoint 260-prompt prose traces + zero-init residual 5→8 layer expansion yielded `gain = +0.0000` (`R_sel 4.5715 → 4.5653`, `prose_val 4.0692 → 4.0532`), indicating high-entropy prose acceptance is bounded by the target model rather than drafter capacity.
   - **Online `DeepConf` pruning/weighted voting:** Scored `40/50` vs. `41/50` unweighted `Maj@4` on blind `B=4`. Deferred.
   - **Unconditional prompt-only self-cascade (`tools/research_v5/self_cascade_code.py`):** `4/70` (`5.7%`) false certifications on blind code checks. Killed.
   - **Earlier `v3`/`v4` kills retained:** `DFlash2 v4` long-horizon (`+0.0187`), MoE Top-k mass pruning (`mean_K=7.998/8`), `oQ3e` Shannon entropy coding (`H=2.84–2.995/3.0`), `EVICT` (`+0.55%`), Layer-8 suffix eviction (`+2.14%` oracle ceiling), default thinking-mode FSM skipping (`4.24%` ceiling), on-policy RLVR/SimPO/RFT LoRA (`47 → 45/50`), 2-bit routed QAT (`45 → 40/50`), counterfactual LoRA (`31/50`), `N1_qsa_qo` QAT (`209 → 205/240`), `--modes` default (`46 → 45/50`, opt-in OFF).

---

## Verify & Run Tests

```bash
# Standalone C++ unit & fuzz tests (no model download required)
./build/test_think_guard
./build/test_batch_quorum
./build/test_lora
./build/test_prefix_cache_disk
./build/test_prefix_cache_radix

# Offline Python harness unit tests
pytest tools/test_bench_smooth_public.py tools/test_bench_blind_uncontaminated.py tools/research_v5/test_self_cascade_code.py

# Hardware / checkpoint tests (requires downloaded model dir;
# test_safetensors expects the vision-stripped checkpoint via tools/strip_vision_mlx.py,
# and test_moe/test_qsa/test_gdn/test_hc_norm additionally require ./golden_ref/ via tools/dump_golden.py)
export QWEN4_MODEL_DIR=./Qwen4-35B-A3B-oQ3e-mtp
./build/test_metal_runtime
./build/test_safetensors
./build/test_moe
./build/test_qsa
./build/test_gdn
./build/test_hc_norm

# Sealed eval manifest integrity
(cd evals && shasum -a 256 -c MANIFEST.sha256 && shasum -a 256 -c PUBLIC_MANIFEST.sha256)
```

### Export Shorter-Thinking LoRA for PEFT / `oMLX`
```bash
python3 tools/shorter_think/export_hf_lora.py \
  --input ./adapters/native/lora_r16.safetensors \
  --out-dir ./exported_peft --format peft

python3 tools/shorter_think/export_hf_lora.py \
  --input ./adapters/native/lora_r16.safetensors \
  --out-dir ./exported_mlx --format mlx
```

---

## Documentation
- [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — Complete `v1–v4.1.0` engineering report (hardware roofline, Metal 4 hot path, batched decode, `RadixPrefixCache`, `DFlash2` distillation, `ThinkLoopGuard`, `Quorum`, blind validation, memory accounting, and full falsification ledger).
- [docs/HF_MODEL_CARD.md](docs/HF_MODEL_CARD.md) — Model card for all optional `v1`–`v3` drop-in weights (`native/v3/dflash2/`, `native/v2/gdn_z5_o5_g64.safetensors`, `native/v2/mtp_override.safetensors`, `lora_r16.safetensors`), SHA-256 checksums, and usage presets.
- [RESULTS_TURBO.md](RESULTS_TURBO.md) — Phase 1 engineering ledger.

## Attribution & License
- Licensed under **Apache 2.0** ([LICENSE](LICENSE)).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0).
- Quantized checkpoint format & base quant: [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp), quantized with [`oMLX`](https://github.com/jundot/omlx) v0.8.5 (`oQ` / `oQe`, Apache 2.0).
- Upstream DFlash2 block-diffusion architecture reference: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (Apache 2.0).
- Local per-lane confidence metrics follow DeepConf (`arXiv:2508.15260`).
