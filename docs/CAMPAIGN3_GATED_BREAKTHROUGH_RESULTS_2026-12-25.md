# Campaign #3 — Gated 3-Stage Breakthrough Research on Qwen4-35B-A3B (2026-12-25)

- **Date:** 2026-12-25 (UTC)
- **Compute & Cleanup:** Single Colab Pro+ NVIDIA L4 (`23,034 MiB` VRAM, `rsi-stage1`), **`36.76 CU`** total (`903.36 -> 866.60 CU`, vs. `140 CU` gated authorization). Runtime unconditionally stopped (`Active assignments: 0`, `0.00/hr`).
- **Blind Dual Peer Review:** Independently peer-reviewed (blind to each other) by **`gpt-6.3-astra`** and **`grok-4.7`** (subscription CLI, `$0` API spend).
- **Models & Artifacts:**
  - PyTorch 40-layer `oQ3e` trunk (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp@95e250a45e26...`) for Exp B, Exp C, Exp D Pure-KL, Shuffled-Pairing Negative Control, and Bet 4 Ephemeral TTT.
  - `llama-server b13603 -np 8 -c 65536` (`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q3_K_XL`, `--reasoning-budget 2600`, `max_tokens=4096`) for Bet 1 (`N=60` disjoint LCB-v6 Hard) and Bet 3 (`31x7 = 217` paired frontier-intervention arms).
  - Raw JSON summaries & frozen zero-leakage manifest: `tools/rsi_structural_dsl/*_2026-12-25.json`.

---

## Executive Verdict (Independent Convergence of `gpt-6.3-astra` & `grok-4.7`)

1. **Strongest Verified Local Capability Win (Bet 1):** Exact parallel sibling search (`B=8`) with **public-only** execution verification lifted unseen strictly disjoint LiveCodeBench v6 Hard accuracy from **`10/60 (16.7%)` to `19/60 (31.7%)`** (**`+15.0 pp`, `9–0` paired exact McNemar `p = 0.00391`**, capturing `95.0%` of `oracle@8 = 20/60`, replicated identically at `+15.0 pp` on both `dev_20` and `sealed_40`). **Key caveat:** public-verifier precision was **`19/31 (61.3%)`** (`54.2%` on `sealed_40`, `12` public passes failed hidden stress tests), proving public test suites alone are insufficient for autonomous acceptance without adversarial/differential test hardening.
2. **Strongest Verified Frontier-Escalation Win (Bet 3):** On `31` fresh stuck checkpoints (`7` paired arms = `217` evaluations, `5.23 CU`), **`astra_600`** (`465.4w` mean algorithmic diagnosis, no full code) solved **`14/31 (45.2%)`** vs `local_retry` **`4/31 (12.9%)`** (**`+32.3 pp`, `10–0` McNemar `p = 0.00195`**, surviving 6-arm Bonferroni `α=0.0083`) and beat a length-matched cross-problem active placebo (`6/31 = 19.4%`, `10–2`, `p = 0.0386`). In post-hoc stratification on the **`n=25` `B=8`-unresolved residuals**, `local_retry` scored **`0/25 (0.0%)`**, `placebo` **`1/25 (4.0%)`**, `astra_48` **`0/25`**, `grok_128` **`0/25`**, `astra_128` **`4/25 (16.0%)`**, and **`astra_600` `9/25 (36.0%)`** (`9–0`, `p = 0.00391`).
3. **Critical Negative Falsification (Exp D + NegCtrl + Bet 4):** Code-only SFT on QSA-only Q/V rank-4 LoRA (`512K` params, `2.06 MB`, 30 GDN + 256 MoE frozen) **failed causal transfer** even after **Pure-KL replay (`kl=1.0`, zero replay CE)** cut replay drift `8.6×` (`0.1869 -> 0.0218`). A naive `0/12 -> 2/12` holdout flip at `think_cap=768` was **100% reproduced (`2/12` on the exact same two problems + `2/6` regression)** by a cyclically mismatched Shuffled-Pairing Negative Control and collapsed to `1/2 vs 1/2` under a `B=2` batch-size re-audit. On untruncated fresh `lcb_medium` (Bet 4), both genuine (`1/12` at `s=16`, `2/12` at `s=32`) and shuffled (`2/12`) code-only LoRA **regressed below frozen `base_zero_shot` (`3/12`)** and induced `<think>`-amputation (`904->442->0`, `219->132->38`, `4/12` at `think=0` in negctrl). Both blind reviewers independently pinpointed the mechanism: **KL state-distribution mismatch** — anchoring KL solely on code-only prefixes leaves `<think>` initiation/continuation/termination unconstrained.

---

## 1. Stage 1A — Exact Sibling Expert Batching (`Exp C` + `Bet 1`)

### 1A.1 Systems & Exactness (`Exp C`, 40-layer PyTorch `oQ3e` on L4)
- `B=1×8` sequential: `3.69 tok/s` (`208.26s`, `768` tok)
- `B=4×2` batched: `11.55 tok/s` (`3.13×`, `1.776×` mean-of-ratios expert reuse)
- `B=8×1` batched: **`18.99 tok/s` (`5.146×` end-to-end)**, mean unique experts **`28.22 / 64`** (**`2.268×` ratio-of-means / `2.555×` mean-of-ratios reuse**).
- Step-0 max abs logit diff **`0.0`**, matched-RNG prefix length `36` tokens.
- Deep-divergence reuse (`1,280` tokens, 3 full LCB-Hard tasks): **`2.034×`** (`arc195_e`), **`1.937×`** (`abc398_f`), **`1.812×`** (`abc388_g`).
- **Reviewer caveats:** `5.15×` is a single-run PyTorch point estimate that includes host-dispatch amortization (not pure memory-bandwidth scaling and not measured on Apple Silicon / GGUF). Exp C's `think_cap=768` intelligence gate failed (`0/12`, `oracle@8=1/12`), making its offline DeepConf `0`-loss pass vacuous.

### 1A.2 60-Task Strictly Disjoint LCB-v6 Hard Parallel Bench (`Bet 1`, `8.65 CU`)
Manifest `lcb_v6_fresh_manifest_2026-12-25.json` excludes all 34 prior Campaign #1/#2 tasks. Calibration (`--limit 1`) caught all 8 lanes exhausting `4096` tokens inside `<think>` with empty `content` without `--reasoning-budget`; setting `--reasoning-budget 2600` (`max_tokens=4096`) yielded `8.0/8.0` unique normalized code hashes on all 60 tasks at `145.16 tok/s` aggregate.

| Split | N | `B=1` | `B=2` (pub-sel) | `B=4` (pub-sel) | `B=8` (pub-sel) | `oracle@8` | `B8 - B1` | Public Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fresh_hard_dev_20` | 20 | 3/20 (15.0%) | 5/20 (25.0%) | 6/20 (30.0%) | 6/20 (30.0%) | 7/20 (35.0%) | +15.0 pp | 6/7 (85.7%) |
| `fresh_hard_sealed_40` | 40 | 7/40 (17.5%) | 9/40 (22.5%) | 11/40 (27.5%) | 13/40 (32.5%) | 13/40 (32.5%) | +15.0 pp | 13/24 (54.2%) |
| **Combined Disjoint** | **60** | **10/60 (16.7%)** | **14/60 (23.3%)** | **17/60 (28.3%)** | **19/60 (31.7%)** | **20/60 (33.3%)** | **+15.0 pp** | **19/31 (61.3%)** |

- Paired exact two-sided McNemar vs `B=1`: `B=2` (`4–0`, `p=0.125`), `B=4` (`7–0`, `p=0.0156`), **`B=8` (`9–0`, `p=0.00391`)** (sealed-only `6–0`, `p=0.03125`).
- Caveats noted by reviewers: `B=8` uses more generated tokens than `B=1` (compute-matched sequential/longer-budget comparison remains future work), and PyTorch reuse + GGUF accuracy were measured on separate backends.

---

## 2. Stage 1B — Pure-KL QSA-Only LoRA & Triple-Falsification Control (`Exp B`, `Exp D`, `NegCtrl`)

All 20 QSA Q/V rank-4 adapters (`512,000` params = `0.0015%` of 35B, `2.06 MB`) kept all 30 GDN + 256 MoE layers 100% frozen (pre/post SHA256 digest `005aacc7dca14940`, zero-B diff `0.00000000`).

| Run (`lr=3e-4`, step 32) | Replay Objective | `rescue_CE` (drop) | `replay_KL` | Eff. Rank (mean/min) | `B=6` Holdout (12) | `B=6` Reg (6) | `B=2` Audit (2 flipped) |
|---|---|---:|---:|---:|---:|---:|---:|
| Base (`lora=False`) | — | 0.6931 (0.0) | 0.0 | — | 0 / 12 | 1 / 6 | **1 / 2** (`3744` PASS) |
| `Exp B` Standard Replay | `1.0×CE + 0.1×KL` | 0.4179 (-0.2752) | `0.18690` (FAIL) | n/a | skipped | skipped | — |
| `Exp D` Pure-KL Genuine | `0×CE + 1.0×KL` | 0.4159 (-0.2773) | **`0.02175`** (PASS) | `3.26 / 1.91` | 2 / 12 (`abc388_g`, `3744`) | 1 / 6 | **1 / 2** (`3744` PASS) |
| `NegCtrl` Shuffled Pairing (`code[(i+1)%8]`) | `0×CE + 1.0×KL` | 0.6606 (-0.3266) | `0.02647` | `3.12 / 2.12` | **2 / 12** (exact same 2!) | **2 / 6** | — |

- **Verdict:** Shuffled pairing destroys causal attribution to algorithmic rescue content, and the `B=2` re-audit confirms BF16 batch-size sensitivity. Pure-KL drift reduction (`8.6×`, replicated in Bet 4) is a narrow optimization observation on 8 code-only anchors, not global behavioral preservation.

---

## 3. Stage 2 — Minimal Frontier Intervention & Provider Diversity (`Bet 3`, `5.23 CU`)

`31` fresh disjoint stuck checkpoints (`16` `dev_20` + `15` `sealed_40` where lane 0 failed `check_public`) evaluated concurrently across `7` paired arms (`217` runs) on `llama-server -np 8`, graded offline on `check_hidden`:

| Arm | Mean Words | All 31 | Post-`B8` Unresolved (n=25, post-hoc) | `R` vs `600w` | McNemar vs `local` | McNemar vs `placebo` |
|---|---:|---:|---:|---:|---:|---:|
| `local_retry` | 0.0 | 4/31 (12.9%) | **0/25 (0.0%)** | — | — | — |
| `placebo_other_invariant` | ~103 | 6/31 (19.4%) | 1/25 (4.0%) | 0.20 | 3–1 (`p=0.625`) | — |
| `astra_48` | 30.0 | 4/31 (12.9%) | 0/25 (0.0%) | 0.00 | 1–1 (`p=1.000`) | 1–3 (`p=0.625`) |
| `astra_128` | 103.0 | 10/31 (32.3%) | 4/25 (16.0%) | 0.60 | 6–0 (`p=0.0313`) | 4–0 (`p=0.125`) |
| `astra_128_rep` | 103.7 | 8/31 (25.8%) | 4/25 (16.0%) | 0.40 | 4–0 (`p=0.125`) | — |
| **`astra_600`** | **465.4** | **14/31 (45.2%)** | **9/25 (36.0%)** | **1.00** | **10–0 (`p=0.00195`)** | **10–2 (`p=0.0386`)** |
| `grok_128` (`grok-4.7` low) | 98.9 | 3/31 (9.7%) | 0/25 (0.0%) | -0.10 | 1–2 (`p=1.000`) | 1–4 (`p=0.375`) |

- **Multiplicity & protocol caveats:** Across 6 non-local arms vs `local_retry` (Bonferroni `α=0.0083`), only **`astra_600` (`p=0.00195`)** survives strictly; `astra_128` (`R=0.60`, `p=0.0313`) is exploratory and missed the preregistered `R>=0.75` gate. `grok_128` ran at `--reasoning-effort low` with a `150s` cap (`3/31` AtCoder ARC timeouts -> `0` unique recoveries over `astra_128`/`astra_128_rep`, `3/28 = 10.7%` on non-timeouts); this is a protocol result, not an unconditional provider ranking. Post-`B8` residual stratification (`n=25`) is exploratory post-hoc analysis motivating preregistered `N>=80–100` confirmation.

---

## 4. Stage 3 — Ephemeral Pure-KL TTT vs. In-Context Retrieval (`Bet 4`, `~8 CU`)

Trained on `8` fresh non-repeated Bet 1 on-policy verified solutions (`4` AtCoder + `4` LeetCode, code-only targets) + `8` Pure-KL replay anchors; evaluated on `12` strictly disjoint unseen fresh `lcb_medium` tasks (`6` AtCoder + `6` LeetCode, `think_cap=1024`, `max_new=1536`).
- Pure-KL training replicated cleanly: `ephemeral_ttt s=16` (`drop=+0.1157`, `replay_KL=0.0132`, `erank=3.61/2.94`), `s=32` (`drop=+0.2625`, `replay_KL=0.0288`, `erank=3.21/2.29`), `ephemeral_negctrl s=32` (`drop=+0.2916`, `replay_KL=0.0301`, `erank=3.12/2.07`).

| Arm | Eval Batch | Solved / 12 | Rate | Mean `<think>` Toks | Mean Prompt Toks | Notes |
|---|---:|---:|---:|---:|---:|---|
| `base_zero_shot` | B=4 | 3 / 12 | 25.0% | 607.2 | 674.5 | Solved `abc397_b`, `3720`, `3791` |
| `ephemeral_ttt_s16` | B=4 | 1 / 12 | 8.3% | 492.9 | 674.5 | `-2` regressions (`abc397_b`, `3720`) |
| `ephemeral_ttt_s32` | B=4 | 2 / 12 | 16.7% | 624.3 | 674.5 | `+1` (`3750`), `-2` regressions; `abc392_d` `904→442→0`, `abc397_b` `219→132→38` |
| `ephemeral_negctrl_s32` | B=4 | 2 / 12 | 16.7% | 484.4 | 674.5 | Tied `ttt_s32`; **4/12 tasks at `think=0`** |
| `in_context_retrieval` (`k=2`) | **B=2** | **4 / 12** | **33.3%** | **635.2** | **1757.5** | `+1` (`arc195_a`), `0` regressions (directional only: `B=2` vs `B=4` to avoid 23 GiB prefill OOM) |

---

## 5. Ship-Now Architecture & Preregistered Next Experiments

- **Ship now on 36 GB M3 Pro:** Frozen quantized Qwen4 with adaptive parallel sampling (`B=2 -> 4 -> 8`, benchmark sustainable M3 Pro concurrency first) + isolated execution verifier hardened with generated adversarial/differential tests + escalate **only residual unresolved tasks** to a single ~600-word frontier algorithmic diagnosis (`astra_600`) -> local regeneration & re-verification. **Do not ship** code-only LoRA TTT, `<=48w` hints, or low-effort Grok hint routing.
- **Next Cloud Experiments (preregistered):**
  1. **Post-`B8` Escalation Study (`N >= 80–100` fresh `B8`-unresolved tasks):** Paired comparison of compute-matched local search vs. cross-problem placebo vs. `128w` vs. `600w` across two frontier providers at **matched reasoning effort**, multiplicity-controlled.
  2. **2×2 Thinking-Support LoRA Ablation:** Target format (`code-only` vs. verified `<think>+code` trajectories) × KL anchor distribution (`code-only` vs. frozen-base thinking rollouts, oversampling `<think>` entry/termination), 3 seeds, fixed eval batch size.
