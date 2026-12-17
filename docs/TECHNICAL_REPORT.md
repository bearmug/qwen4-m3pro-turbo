# Technical Report: `qwen4-m3pro-turbo` (`v1`–`v4.1.0`) on Apple M3 Pro (36 GiB)

This report documents the systems architecture, Metal 4 runtime, quantization, speculative distillation, batched decode, prefix caching, reasoning-budget guards, batched plurality quorum, blind validation, and falsification gates behind `qwen4-m3pro-turbo` running **Qwen4-35B-A3B** on a **36 GiB Apple M3 Pro** (12-core CPU, 18-core GPU, 150 GB/s nominal / `124.8–131.5 GB/s` sustained unified LPDDR5, macOS 26+).

---

## 1. Model, Checkpoint & Hardware Roofline

### Base Checkpoint (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`)
- **Upstream model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0), quantized with [`oMLX`](https://github.com/jundot/omlx) v0.8.5 (`oQ` / `oQe`, Apache 2.0).
- **Topology (`src/model_config.h`):** 40 trunk layers (`30` Gated DeltaNet linear-attention layers + `10` sparse block-512 QSA full-attention layers at `3, 7, ..., 39`), `hidden_size = 2048`, 4-stream hyper-connections (`hc_count = 4`, `hc_lowrank = 256`), `vocab_size = 248,320`, 256 routed experts (top-8 + gated shared expert, `inter = 512`), 20.48B 4-bit per-layer n-gram embedding (PLE) table (`16` heads × `10M` × `128`), and a 1-layer hybrid QSA+MoE MTP draft head.
- **Storage & quantization:** `3.808` effective bpw language backbone (`35.038B` logical weights, `15.531 GiB`: `32.212B` routed experts at affine 3-bit/g64, dense/attention/shared layers at 4–8 bit and BF16), `11.921 GiB` for the 20.48B 4-bit/g32 PLE n-gram table on SSD, and `0.452 GiB` for the MTP head.
- **Vision stripping (`tools/strip_vision_mlx.py`):** Removes 333 unused `vision_tower.*` tensors (`-0.832 GiB`) and pops `"vision_config"`, leaving `2,927` tensors across 7 shards (`29.96 GB` total payload).

### Measured Roofline & Single-Stream Saturation
- Sustained LPDDR5 bandwidth: **`124.8–131.5 GB/s`**.
- **Single-token decode (`M = 1`):** Hard bandwidth ceiling around **`~44 tok/s`** (`B=1` measured `38.67 tok/s` at `L=256`, `35.66 tok/s` at `L=4096`).
- **Speculative 4-token verify (`M = 4`, `K = 3` drafts + 1 target):** Reads dense, GDN, QSA, and `lm_head` weights once across 4 tokens and shares overlapping routed experts (~19–22 unique experts instead of 32), lifting practical throughput to **`~75–101 tok/s`**.
- **Block-8 speculative verify (`M = 8`, `K = 7` `DFlash2` drafts + 1 target):** `51.04 ms` dense / `54.10 ms` sparse (`pos=8192`) after `v3` Metal 4 kernel tuning, reaching **`104–115 tok/s` median** (`134.1 tok/s` peak) on high-acceptance code/tool workloads and `~39–60 tok/s` on high-entropy prose.

---

## 2. Bare-Metal C++20 / Metal 4 Runtime

### Core Execution Path
- **Zero ML framework dependencies:** Standalone C++20 / Objective-C++ (`src/`) + Metal 4 shaders (`shaders/`), linking only `-framework Metal` and `-framework Foundation`. (`--serve` spawns a lightweight local Python helper `tools/qwen4_chat_helper.py` importing `tiktoken` + the checkpoint's `encoding_qwen4.py` for chat-template rendering; token decoding and all C++ unit tests run natively.)
- **Single-command-buffer Metal 4 decode (`src/metal_ctx.mm`, `src/engine.mm`):** Encodes an entire 40-layer pass (1,000+ dispatches) into a **single `MTL4CommandBuffer`** using `MTL4CommandQueue`, reusable `MTL4CommandAllocator`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable` (64-bit GPU virtual addresses with in-shader unaligned offset handling), persistent `MTLResidencySet` (capacity `4096`), and explicit intra-encoder `MTLStageDispatch` barriers.
- **Zero-copy `mmap` + 64-thread `pread()` PLE (`src/safetensors.cpp`, `src/ple_prefetch.mm`):**
  - Non-PLE spans are mapped read-only (`PROT_READ, MAP_PRIVATE`, `MADV_RANDOM`) and wrapped zero-copy with `newBufferWithBytesNoCopy` + `MTLResidencySet`.
  - The 128 PLE shards are never wrapped as `MTLBuffer`s; `PlePrefetcher` opens raw FDs (`F_RDAHEAD = 0`), deduplicates/sorts rows, and reads via a persistent 64-thread `pread()` IoPool overlapped with GPU Layer 0 (and double-buffered across prefill chunks).
- **GPU Top-32 Lossless Sampled MTP (`shaders/mtp_verify.metal`, `src/mtp.mm`):** All `K` draft steps + two-stage bitonic Top-32 extraction + 32-lane single-simdgroup sampling execute in one command buffer. Host reads back only 32 `TopKItem` entries for exact lossless rejection `min(1, p(d)/q(d))` and residual resampling: **`0.011 ms/round`** host overhead, `TV = 0.0010` over 50k draws, `256/256` greedy parity.
- **Unmerged FP16 LoRA (`shaders/lora.metal`, `src/engine.mm`):** Loads `r <= 64` FP16 adapters into one 16-byte-packed `MTLBuffer` across all 40 attention layers without touching quantized `mmap` weights. Overhead: **`+1.10 ms`** on `M=4` verify, `+6.1 MiB` RSS, `16/16` exact MLX-vs-Metal token parity, `64/64` zero-B FP32 parity.

### Full Memory Accounting (`/health` Triple & Desktop Coexistence)
Reporting process `RSS` alone is misleading for unified-memory `mmap` runtimes. `qwen4_engine` exposes all three macOS counters via `/health` (`src/server.mm`, `src/engine.h`):

| Configuration | `rss_mib` (Process Private) | `phys_footprint_mib` (`TASK_VM_INFO`, Non-Reclaimable Dirty) | `metal_allocated_mib` (`MTLDevice`, Includes Reclaimable `mmap`) | Incremental Swap |
| --- | ---: | ---: | ---: | ---: |
| **Stock `oMLX v0.8.6rc1`** *(32K serve)* | — | `~17–18 GiB` (`IOAccelerator` dirty) | `~18+ GiB` | `0.00 MB` |
| **`qwen4-m3pro-turbo` Naked `oQ3e`** *(32K serve)* | **`175 MiB`** | **`3.58–3.71 GiB`** (**`4.7×` smaller**) | `19.51 GiB` (`19,979 MiB`, reclaimable `mmap`) | **`0.00 MB`** |
| **`qwen4-m3pro-turbo` Full Stack** *(32K serve)* | `343 MiB` | **`4.05 GiB`** (**`4.4×` smaller**) | `20.25 GiB` (`20,736 MiB`, reclaimable `mmap`) | **`0.00 MB`** |
| **Long Context `150K` (FP16 KV, `v4.1.0`)** | `285 MiB` | `6.19 GiB` (`kv_alloc = 3.73 GiB`) | `~22.7 GiB` (`~23.2 GB`) | **`0.00 MB`** |
| **Long Context `256K` (`--kv-q8`, `v4.1.0`)** | `346 MiB` | `6.60 GiB` (`kv_alloc = 3.95 GiB`) | `~22.7 GiB` (`~23.2 GB`) | **`0.00 MB`** |

*(All `0.00 MB` figures report **incremental swap growth** during the run, distinct from pre-existing macOS system swap.)*

**36 GiB Headroom Note:** When heavy background apps (such as container VMs + IDEs pushing macOS wired RAM above `~23 GiB`) contend for physical RAM on a 36 GiB machine, the extra `~757 MiB` Metal allocation of the full adapter+`DFlash2` stack can cause macOS to evict clean `mmap` pages, inducing random 16 KB SSD page-ins (`~243/s` observed via `iostat`) and temporarily halving prose decode throughput without triggering swap or altering greedy accuracy. Running stock naked `oQ3e` retains maximum RAM headroom.

---

## 3. Systems Multipliers (`v3`–`v4.1.0`)

### A. Multi-Sequence Batched Metal 4 Decode (`B=1..8`) & Live OpenAI `"n": 2..8`
- **Architecture:** `8` tightly allocated sequence slots with lazy init (`0` extra RAM when `n=1`, `+2.44 GiB` FP16 on first `n>1`), `copy_batch_slot` 1× prefill cloning, dynamic active-lane compaction, and per-lane Top-32 sampling.
- **Parallel Batched PLE Gather (`src/ple_prefetch.{h,mm}`):** `gather_batch_lanes_sync` with `grain=2` and batch deduplication reduced `L=4096, B=8` CPU PLE gather latency **`25.3×`** (`13.365 → 0.528 ms`).
- **Measured Scaling (`0.00 MB` swap):**
  - `L=256`: `B=1` `38.67` → `B=4` `92.53` (`2.39×`) → **`B=8` `131.94 tok/s` (`3.41×`)**.
  - `L=4096`: `B=1` `35.66` → `B=4` `86.75` (`2.43×`) → **`B=8` `122.65 tok/s` (`3.44×`)**.
  - Live OpenAI `"n"`: `n=4` **`83.6 tok/s`** (`3.81×`), `n=8` **`120.2 tok/s`** (`3.66×`); real public 20-task workload (`10` `GPQA` + `10` tricky `HE+`) reached **`113.4 tok/s`** at `n=8`.

### B. Hybrid `RadixPrefixCache` DAG, NEON `FP16` GDN & Atomic SSD Cache (`Q4PC0001`)
- **In-memory Radix DAG (`src/prefix_cache_radix.{h,cpp}`):** Exact shared-prefix tree caching for branching agentic / tree-of-thought prompts delivers **`15.8×–27.2×`** warm branching TTFT with byte-identical greedy output.
- **Opt-in NEON Packed `FP16` GDN (`--radix-gdn-codec fp16`):** Halves per-checkpoint GDN recurrent state (`62.9 → 31.5 MiB`, `rel_frob = 1.8e-4`, unpacks faster than FP32 `memcpy` via NEON), retaining `11/11` vs. `7/11` branches under `600 MiB` (`1.61×` faster continuation TTFT).
- **Atomic Cross-Restart SSD Cache (`Q4PC0001`, `src/prefix_cache_disk.{h,cpp}`):** Persists full trunk GDN + QSA KV + MTP KV + multi-turn tails (`tmp` + `fsync` + `rename`, streaming payload hash): **`48.204 s → 0.964 s` (`50.0×`)** at `22.4K` (`22,446 / 22,471` tokens) across full process kill/restart, byte-identical.
- **2-Hop Cold-Prefill Compressor (`tools/prefill_compress/`):** Opt-in tool-side dependency-closure compressor (`16.8–33.7 ms` CPU) evaluated on 24 real queries (`cached_tokens=0`): `16K dep_q4` **`3.85×`** (`36.35 → 9.44 s`, `100%` retention, `18/24` exact match vs. `18/24` full); `32K dep_q4` **`4.10×`** (`76.91 → 18.75 s`, `0/24` true semantic regressions); `32K dep_q8` **`8.28×`** (`9.28 s`, `1/24` true semantic regression; raw automated exact-match flagged 3 verbose formatting diffs on 32K, reported transparently alongside semantic grading).

### C. Windowed, Math-Safe `ThinkLoopGuard` & Cap-Aware Reserve (`v4.1.0`, `src/think_guard.h`)
- **Motivation:** On `v4.0.0`'s sealed `public_unseen_v3` run, `16` length-exhaustion failures (`finish_reason == "length"`) consumed `~1,545` of `2,491` seconds (**`62%` of total wall time**) while scoring **`0/16`**.
- **Design (strictly OFF by default):**
  - **Cap-aware reserve (`--think-budget-reserve`):** `effective_reserve(max_tokens, reserve) = min(reserve, max(1, max_tokens / 4))`, ensuring short `max_tokens` requests preserve answer space without premature `<think>` cutoffs.
  - **Rolling-window 12-gram loop guard (`--think-loop-min-tokens`, `--think-loop-repeat-12gram`, `--think-loop-window` `<= 65536`, `--think-loop-min-span`):** Counts repeated 12-gram hashes inside a rolling window (default `512` tokens, fixing historical false-latching on long valid proofs) and enforces a minimum span (`span=10` tokens) so short algebraic repetitions do not false-trigger.
  - **Zero-allocation preview (`preview_force_row`)** wired identically across `B=1` speculative verify (`src/engine.mm`) and `B=2..8` batched decode (`src/server.mm`). Verified by Release-safe unit + 24,000-case randomized fuzz tests (`tests/test_think_guard.cpp`).

### D. Irreversible Plurality `Quorum` Early-Stop & Local `DeepConf` Stats (`v4.1.0`, `src/batch_quorum.h`)
- **Mathematical contract (strictly OFF by default):** Given `total_n >= 3` lanes and `active` unfinished lanes, once the parsed canonical answer counts satisfy `c1 > c2 + active` (and `c1 >= quorum_min_agree` if set), the unweighted plurality winner is **mathematically irreversible** regardless of what any unfinished lane produces; remaining lanes are cancelled immediately.
- **Modes:** `off` (default), `mcq`, `boxed` (with leading-zero integer canonicalization `019 → 19`), and `auto`. Non-voting outputs (empty/tool-call/unclosed-think) are excluded from voting counts.
- **Local `DeepConf` stats (`arXiv:2508.15260`):** Each batched choice emits strictly local Top-32 softmax confidence stats (`conf_mean`, `conf_min_win64`, `conf_min_win256`, `conf_tail128`, `sampled_prob_mean`; at greedy `temperature=0`, `sampled_prob_mean` is `1.0000` while the Top-32 confidence metrics remain full-distribution). Forced `</think>` tokens are excluded. Returned only over `127.0.0.1` HTTP JSON; zero outbound network calls exist in `src/`.

---

## 4. Optional Model Customizations (`fiale-plus/Qwen4-35B-A3B-oQ3e-turbo-adapters`)

All runtime features above run natively on **stock `oQ3e` weights**. The following optional Apache 2.0 weight overlays are distributed separately:

1. **On-Policy `Q4_g64 + Q8` STE QAT `DFlash2` Block-8 Drafter (`native/v3/dflash2/`, `790.33 MB`):** 5-layer parallel block-8 drafter distilled on-policy in two stages (`2.05 CU` Colab L4 + `0.00 CU` M3 Pro MPS across `650` disjoint sequences / `136,139` generated tokens, depth-stratified anchor sampling, affine `Q4_g64` + per-row `Q8` STE). Lifted held-out `R_sel` from **`4.43 → 5.25` (`+18.4%`)** and `k=7` survival from **`27.5% → 41.5%`**. Target weights are untouched; note historical greedy parity logged `169/256` (`19/32` cached, plausible FP accumulation-order drift), so `--dflash` remains opt-in.
2. **Scale-Preserving LSQ+ Distilled MTP Draft Head (`native/v2/mtp_override.safetensors`, `31.54 MB`):** `62` dense MTP tensors trained locally (`0 CU`) with learnable clipped-affine `(scale, bias)` initialization (`h_out cos = 0.9999983`). Changes drafting only, never the target distribution.
3. **Optional "Fast Answers" Lossy Adapters (OFF by default):**
   - **5-bit/g64 GDN Gate QAT (`native/v2/gdn_z5_o5_g64.safetensors`, `346.05 MB`, `0.51 CU`):** Replaces **8-bit** GDN `in_proj_z` + `out_proj` across 30 layers with 5-bit QAT, saving `~180 MiB` of per-step weight reads (`release_240` `205 → 209/240` with LoRA already present).
   - **Shorter-Thinking LoRA (`native/lora_r16.safetensors`, `22.64 MB`, `0 CU`):** Native M3 Pro MLX QLoRA (`r=16`, `100` attention projections, `149` self-generated compact traces, zero third-party teachers). Reduces `<think>` tokens (`-28.7%` on `public180` at `reasoning_effort="low"`, `1.25×` faster wall; `-11.8%` on `blind_380`), at `+1.10 ms` per `M=4` step and a statistically inconclusive directional accuracy delta (`-1.84 pp`, `p=0.324` on `blind_380`). Shipped strictly opt-in.

---

## 5. Complete Verified Benchmark Tables

### A. Opaque 3-Way E2E Headline vs. Stock `oMLX v0.8.6` (`60` Public Tasks, `30` HE+ + `30` BFCL v3)

| Runtime | Score | Wall | Speedup (Raw / Trimmed*) | `HE+` Med / Agg `tok/s` | `BFCL` Med / Agg `tok/s` | Total Tokens | Dirty Footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `oMLX v0.8.6rc1` (Lightning MTP `d=3`) | `52/60` (`86.7%`) | `212.8 s` | `1.00×` / `1.00×` | `83.3` / `79.9` | `71.7` / `74.5` | `12,780` | `~18 GB` |
| `qwen4-m3pro-turbo` Naked (`0` adapters) | `55/60` (`91.7%`) | `161.7 s` | `1.32×` / `1.16×` | `105.0` / `95.6` | `87.8` / `85.8`† (`106.8` client) | `10,529` | **`3.58 GiB`** |
| `qwen4-m3pro-turbo` Full Stack (`v3` adapters) | **`56/60` (`93.3%`)** | **`130.4 s`** | **`1.63×` / `1.44×`** | **`115.5` / `109.4`** | **`106.3` / `106.6`** | `8,922` | **`4.05 GiB`** |

*\*Trimmed speedup excludes `HumanEval/10`, where stock `oMLX` burned `29.04 s` hitting the `2,048`-token cap (`2.87 s` on our naked engine). †For Naked BFCL, `85.8 tok/s` is server-side aggregate decode (`85.84 tok/s`); raw client SSE aggregate logged `106.83 tok/s` due to one buffered `<tool_call>` burst (`bfcl_multiple_12` at `197,545.77 tok/s` client-side). `oMLX` logged `74.49` client / `74.47` server and Full Stack logged `106.60` client / `106.59` server. Note `oMLX` also logged skipping exact hybrid projections under Lightning MTP verification, contributing to token-trajectory differences.*

### B. Project-Disjoint Blind Validation (`blind_380`, `temperature = 0.0`, `--no-cache`)
Verified `0` ID overlap and `0` normalized prompt-text SHA-256 overlap across `2,430` IDs and `5,255` hashes from all 10 prior project corpora/evals (`tools/bench_blind_uncontaminated.py`, `75/75` pytest, `60/60` canonical MBPP+ solutions verified in macOS `sandbox-exec`):

| Suite (`n`) | Arm 1: Stock Naked `oQ3e` | Arm 2: Full Stack (Guards OFF) | Arm 3: Full Stack + Unified Safe Guard | Arm 2 vs. Arm 1 (`+W/-L`, `p`) | Arm 3 vs. Arm 2 (`+W/-L`, `p`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mbpp60` (`60`) | `83.33%` (`50/60`) | `76.67%` (`46/60`) | `78.33%` (`47/60`) | `-6.67 pp` (`+3/-7`, `0.344`) | `+1.67 pp` (`+2/-1`, `1.000`) |
| `bbh60` (`60`) | `93.33%` (`56/60`) | `93.33%` (`56/60`) | `93.33%` (`56/60`) | `+0.00 pp` (`+1/-1`, `1.000`) | `+0.00 pp` (`+0/-0`, `1.000`) |
| `gpqa70` (`70`) | `68.57%` (`48/70`) | `67.14%` (`47/70`) | **`84.29%` (`59/70`)** | `-1.43 pp` (`+3/-4`, `1.000`) | **`+17.14 pp` (`+13/-1`, `0.0018`)** |
| `mmlu70` (`70`) | `81.43%` (`57/70`) | `78.57%` (`55/70`) | **`81.43%` (`57/70`)** | `-2.86 pp` (`+2/-4`, `0.688`) | `+2.86 pp` (`+2/-0`, `0.500`) |
| `ifeval60` (`60`) | `65.00%` (`39/60`) | `66.67%` (`40/60`) | **`66.67%` (`40/60`)** | `+1.67 pp` (`+4/-3`, `1.000`) | `+0.00 pp` (`+1/-1`, `1.000`) |
| `math60` (`60`) | `88.33%` (`53/60`) | `86.67%` (`52/60`) | **`88.33%` (`53/60`)** | `-1.67 pp` (`+2/-3`, `1.000`) | `+1.67 pp` (`+1/-0`, `1.000`) |
| **OVERALL (`380`)** | **`79.74%` (`303/380`)** | `77.89%` (`296/380`) | **`82.11%` (`312/380`)** | `-1.84 pp` (`+15/-22`, `0.324`) | **`+4.21 pp` (`+19/-3`, `0.00086`)** |

- **Length failures:** `44` (Arm 1: `gpqa70 18`, `ifeval60 12`, `math60 5`, `mbpp60 4`, `mmlu70 4`, `bbh60 1`) → `39` (Arm 2: `gpqa70 18`, `ifeval60 11`, `math60 4`, `mbpp60 3`, `mmlu70 3`) → **`9`** (Arm 3, `-77%` vs. Arm 2: `gpqa70 18 → 0`, `mmlu70 3 → 0`, `math60 4 → 1`, `mbpp60 3 → 1`, `ifeval60 11 → 7`).
- **Observed wall time:** `7,858.8 s` (Arm 1) vs. `9,515.3 s` (Arm 2, affected by concurrent desktop/VM wired-RAM PLE paging) vs. `7,859.3 s` (Arm 3, `1.21×` faster observed wall vs. Arm 2; greedy accuracy unaffected).

### C. Blind Batched `B=4` Quorum & Pre-Registered `DeepConf` Audit (`n = 50`, `temp = 0.6`, `0.00 MB` Swap)

| Blind Slice (`n`) | `Maj@4` OFF → ON (`+W/-L`) | Wall OFF → ON | Quorum Stops | `DeepConf top50_min64` | Lane-0 `pass@1` OFF → ON |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gpqa35` (`35`) | `27/35 (77.1%) → 27/35 (77.1%)` (`+0/-0`) | `2,986.3 → 2,786.8 s` (`-6.7%`) | `26/35` | `26/35` (`-1`) | `26/35 → 22/35` |
| `math15` (`15`) | `14/15 (93.3%) → 14/15 (93.3%)` (`+0/-0`) | `1,208.7 → 1,058.1 s` (`-12.5%`) | `13/15` | `14/15` (`0`) | `14/15 → 9/15` |
| **OVERALL (`50`)** | **`41/50 (82.0%) → 41/50 (82.0%)` (`+0/-0`)** | **`4,195.0 → 3,844.9 s` (`1.09×`, `-8.4%`)** | **`39/50`** | `40/50` (`-1`) | `40/50 → 31/50` |

*Lane-0 `pass@1` drops as expected because Quorum cancels straggler lanes once the majority winner is locked—confirming why Quorum is strictly opt-in for majority-voting workloads.*

### D. Sealed Regression Suites & Long-Context Needle Verification

| Suite / Milestone | Score / Pass | Decode TPS | Wall / TTFT | Memory & Swap |
| --- | --- | --- | --- | --- |
| **`release_240` (`v1 → v2 → v3 → v4.0`)** | `205 → 213 → 209 → 210/240` (`87.5%`) | `v3` `87.6` agg / `94.0` med (`78.9%` acc) | `3,321 → 1,723 s` (`1.93×`) | `0.00 MB` swap |
| **`fast_50` (frozen `v4.1.0` binary)** | **`47/50` (`94.0%`)** | **`84.64 tok/s`** med | `341.8 s` | `0.00 MB` swap |
| **One-shot sealed `public_unseen_v3` (`90`)** | **`62/90` (`68.9%`)** (`HE+ 28`, `AIME 20`, `LCB 14`) | `73.04` agg / `90.68` med (`73.8%` acc) | `2,491.1 s` | `0.00 MB` swap |
| **Full `HumanEval+` (`164`) / `BFCL v3` (`120`)** | `BFCL 107/120` (`89.2%`) | `HE+ 115.0` med (`134.1` pk) / `BFCL 104.4` | `85.9%` / `88.6%` acc | `0.00 MB` swap |
| **150K Needle (`4/4` pass, FP16 KV)** | `32K / 64K / 128K / 150K`: **`4/4` PASS** | `54.7–69.4 tok/s` (`81.9–89.2%` acc) | `376.6–400.2 tok/s` prefill | `285 MiB` RSS, `6.19 GiB` foot, `0` swap |
| **256K Feasibility (`--kv-q8`)** | Verified end-to-end | — | — | `346 MiB` RSS, `6.60 GiB` foot, `0` swap |

---

## 6. Falsification Ledger (Killed Optimizations — Not Shipped)

Every single-stream micro-optimization below was measured against strict kill gates (`0–7.24 CU`) and cleanly rejected:

| Killed Hypothesis | Compute Cost | Measured Outcome | Takeaway |
| --- | ---: | --- | --- |
| **Prose-corpus 5L & 8L `DFlash2` QAT (`v4.1.0`)** | `2.62 CU` | 5L `R_sel 4.5715→4.5582`, 8L `4.5715→4.5653` (`prose_val 4.069→4.053`, `gain=+0.0000`) | High-entropy prose acceptance is target-entropy bounded, not drafter-capacity bounded |
| **Online `DeepConf` pruning / weighted voting** | `0 CU` | Blind `B=4` `40/50` vs. `41/50` unweighted `Maj@4` | Deferred; unweighted irreversible plurality dominates on blind tests |
| **Unconditional prompt-only self-cascade** | `0 CU` | `4/70` (`5.7%`) false certifications | Unsafe without strong hidden/property test oracles |
| **`DFlash2 v4` long-horizon + first-mismatch** | `0.71 CU` | `R_sel 5.2307→5.2494` (`+0.0187`, `R12_extrap=6.51 < 7.2`) | 5L `DFlash2 v3-R2` is at architectural capacity |
| **MoE mass-adaptive Top-k pruning** | `0 CU` | `K=4` holds `61.62%` mass; `tau=0.97` needs `mean_K=7.998/8` | Router entropy is too flat to drop experts safely |
| **`oQ3e` Shannon entropy coding (`DFloat11`-style)** | `0 CU` | `H = 2.995/3.0` (shared) & `2.842/3.0` (routed, `1.055×`) | Affine 3-bit weights are nearly incompressible |
| **`EVICT` calibrated stopping over `ADAPT=2`** | `0 CU` | `+0.55%` 5-fold OOF (`85.61` vs. `85.15 tok/s`, `< +4%` gate) | `ADAPT=2` already captures the stop-length margin |
| **Mid-pass Layer-8 suffix eviction (`M=8→M=4`)** | `0 CU` | `+2.14%` zero-overhead oracle ceiling (`< +4%` gate) | `67.2%` of `ADAPT=2` `M=8` rounds accept all 8 tokens |
| **Default thinking-mode structural FSM skipping** | `0 CU` | `4.24%` E2E upper bound across `192` structured tasks | Insufficient margin before state-update cost |
| **On-policy `oQ3e` RLVR / SimPO / RFT LoRA** | `0 CU` | `fast_50 47 → 45/50` (`code_trace 6–7/10`) | Stochastic high-effort winners degraded greedy low-effort deployment |
| **`2-bit / g64` routed-expert QAT** | `6.81 CU` | `fast_50 45 → 40/50`, `2.11×` think bloat, `0.70×` wall | Higher raw TPS destroyed by reasoning-length explosion |
| **Counterfactual LoRA / `N1` QSA QAT / `M=10..12`** | `7.24+ CU` | `31/50` / `209→205/240` / `109.4 ms` (`R12 < 7.2`) | Violated quality or register-occupancy ceilings |
