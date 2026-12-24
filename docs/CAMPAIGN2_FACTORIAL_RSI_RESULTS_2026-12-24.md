# Cloud Research Campaign #2 — Preregistered `2×2` Factorial Local-RSI Study (2026-12-24)

**Hardware:** Colab NVIDIA Tesla T4 (`--high-mem`, 15 GiB VRAM, SM75, `act_dtype = torch.bfloat16`) · **Total Campaign #2 Spend:** `11.13 CU` (`914.49 -> 903.36 CU`, strictly under preregistered `20 CU` cap; `0` active Colab assignments, `0.00/hr`) · **Proposal Model:** Pure local `Qwen4-35B-A3B-UD-Q3_K_XL` (`llama-server -np 3 --reasoning-budget 512`) · **Preregistration & Peer Reviewer:** OpenAI `gpt-6.3-astra`.

**Overall Verdict (`gpt-6.3-astra`):** **MIXED — Strong mechanistic behavioral result, negative primary held-out performance result, preliminary multistep artifact-improvement evidence.** Campaign #2 completed **Experiment A** (`n = 10` paired seeds `100..109`, `600` Qwen4 proposals + evaluation-matched `Arm E` + fixed-reference `Arm T` + `128` 40-pair `sealed_v2` confirmations) and staged syntax- and unit-tested harnesses for **Experiments B and C** (deferred because Colab BF16 pools `L4`, `A100`, and `G4` timed out cleanly at 65s with `0` active sessions).

> **Approved framing (`gpt-6.3-astra`):** In a paired `2×2` factorial experiment, neutral operator descriptions substantially increased the behavioral effect of per-seed empirical operator summaries on subsequent proposal generation (`N × C` interaction: `-62.3 pp` on `uint32_aligned` adoption, `p = 0.00195`; `+31.2 pp` on prospective negative-evidence abandonment, `9/10` seeds, `p = 0.0117`, paired 95% CI `[+11.7, +50.6] pp`). However, these behavioral changes did **not** produce statistically supported improvements in held-out execution speed (`sealed_v2`: all five Holm-adjusted `NC` superiority comparisons `p_holm = 1.000`; `NC` mean `1.1735×` vs `E 1.2098×` and fixed `T 1.2125×`). Behavioral responsiveness to empirical feedback and transferable optimization competence are separable capabilities.

---

## 1. Harness & Artifacts

- Warm persistent GPU evaluator daemon (mutually-exclusive lazy `dev` / `sealed_v2` allocators, 8 fresh unseen `sealed_v2` workloads): [`../tools/rsi_structural_dsl/dsl_gpu_daemon.py`](../tools/rsi_structural_dsl/dsl_gpu_daemon.py)
- Standalone `2×2` factorial runner (`PH / NH / PC / NC + E + T`): [`../tools/rsi_structural_dsl/run_factorial_2x2_rsi.py`](../tools/rsi_structural_dsl/run_factorial_2x2_rsi.py)
- Raw Experiment A summary JSON (`n = 10` paired seeds `100..109`): [`../tools/rsi_structural_dsl/factorial_2x2_t4_summary_2026-12-24.json`](../tools/rsi_structural_dsl/factorial_2x2_t4_summary_2026-12-24.json)
- Staged Experiment B BF16 harness (Loop 2 QSA-only Q/V rank-4 LoRA `0 -> 64` AdamW learnability curve): [`../tools/rsi_structural_dsl/run_loop2_learnability_curve.py`](../tools/rsi_structural_dsl/run_loop2_learnability_curve.py)
- Staged Experiment C BF16 harness (Exact Sibling Expert Batching `B=1×8 / 4×2 / 8×1` + 12 `lcb_hard` public-only AtCoder+LeetCode smoke selector + offline DeepConf): [`../tools/rsi_structural_dsl/run_exact_sibling_batch_bench.py`](../tools/rsi_structural_dsl/run_exact_sibling_batch_bench.py)

---

## 2. Experiment A — Preregistered `2×2` Factorial Design & Scorecard

### 2.1 Factors & Controls
- **Factor 1 — Prompt Framing (`P` vs `N`):**
  - **`P` (Promotional):** Verbatim Dec 24 `DSL_SYSTEM_PROMPT` (including theoretical descriptions of `uint32_aligned` and `expert_grouped`).
  - **`N` (Neutral):** Identical objective, grammar, constraints, proposal count, output schema, and ordering, with every operator description replaced strictly by its literal identifier and legal enum values (zero performance adjectives, architectural hints, examples, or implied rankings).
- **Factor 2 — Feedback Structure (`H` vs `C`):**
  - **`H` (Raw History):** Prior round candidate records & geomeans.
  - **`C` (Empirical Operator Summary JSON):** Strict per-cell-seed JSON summarizing only that cell-seed's completed valid prior trials (lexicographic, 6 decimals, empty initial history, zero cross-seed or sealed information).
- **Controls:**
  - **`Arm E` (evaluation-matched per seed):** Uniform legal mutation of incumbent, `15` evaluations/seed (`n = 10`, `0` LLM tokens).
  - **`Arm T` (fixed unequal-budget reference):** Single 60-trial Optuna TPE reference run on the fixed baseline skeleton (`1.2125×` on `sealed_v2`). Repeating `Arm T` across 10 paired rows compares each seed against that fixed measured reference and does **not** estimate TPE search variability.
- **Sealed Confirmation (`sealed_v2`):** 40 interleaved L2-flushed A/B pairs across 8 fresh unseen workloads (`V2_B1`/`V2_B5` gate+down Zipf + 4 unseen shapes `U1..U4`, seeds `91001..91008`). **`sealed_v2` is now consumed for future hypothesis development**; any selection changes informed by `sealed_v2` diagnostics require a fresh `sealed_v3` suite.

### 2.2 Preregistered Pass/Fail Scorecard (Verbatim Registered Thresholds)

| # | Preregistered Criterion | Observed Result | Verdict |
|---|---|---|---|
| 1 | `NC` prospective negative-evidence abandonment `>= 70%` and `>= 20 pp` above `PH` | `NC` `93.61%` pooled (`93.43%` seed mean) vs `PH` `42.29%` pooled (`44.68%` seed mean); `+51.3 pp` pooled / `+48.8 pp` seed mean (`10/10` seeds, `p_raw = 0.000977`, `p_holm = 0.00293`) | **PASS** |
| 2 | `NC` canonical diversity `>= 80%` (report normalized leaf entropy) | `NC` canonical diversity `97.33%`; mean normalized leaf entropy `0.5953` (vs `NH 0.8316`, `PH 0.6946`, `PC 0.6799`) | **PASS** |
| 3 | `NC` `>= 2%` `sealed_v2` geometric-mean advantage over each comparator, all 5 one-sided paired exact permutation tests Holm-adjusted `p < 0.05` | `NC` `1.1735×` vs `PH 1.1760×`, `NH 1.1638×`, `PC 1.1810×`, `E 1.2098×`, `T 1.2125×`; all 5 `p_holm = 1.000` | **FAIL** |
| 4 | `>= 5/10` `NC` seeds achieve two consecutive independently confirmed `>= 1%` sealed improvements | **`2/10` seeds** (Seeds 101 and 109; 95% Wilson CI `5.7%–51.0%`) vs `0/10` in `PH`, `NH`, `PC` | **FAIL** |

---

## 3. Complete Quantitative Results (`n = 10` Paired Seeds `100..109`)

### 3.1 Arm-Level Summary

| Arm | Valid Yield | R2–R5 `uint32_aligned` | R2–R5 `expert_grouped` | Pooled Abandonment (`omitted/elig`) | Mean Norm Leaf Entropy | Canonical Diversity | Dev Mean (`beat base`) | `sealed_v2` Mean | `sealed_v2` Median | `sealed_v2` `[Min, Max]` | 2-Step Sealed Record Seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PH** | `150/150 (100.0%)` | `100.0% (120/120)` | `90.8%` | `42.3% (85/201)` | `0.6946` | `0.9933` | `1.0930× (0/10)` | `1.1760×` | `1.1744×` | `[1.1639×, 1.1863×]` | `0/10` |
| **PC** | `150/150 (100.0%)` | `100.0% (120/120)` | `96.7%` | `58.1% (150/258)` | `0.6799` | `0.9867` | `1.0930× (0/10)` | `1.1810×` | `1.1816×` | `[1.1755×, 1.1848×]` | `0/10` |
| **NH** | `148/150 (98.7%)` | `72.9%` (mean `72.5%`) | `32.2%` | `46.2% (285/617)` | `0.8316` | `0.9867` | `1.1381× (7/10)` | `1.1638×` | `1.1759×` | `[1.0857×, 1.2144×]` | `0/10` |
| **NC** | `141/150 (94.0%)` | `10.8% (12/111; mean 10.2%)` | `2.7%` | `93.6% (425/454; mean 93.4%)` | `0.5953` | `0.9733` | `1.1530× (9/10)` | `1.1735×` | `1.1888×` | `[0.9774×, 1.2601×]` | `2/10` |
| **E** (matched 15/seed) | `150/150` | — | — | — | — | — | `1.1813× (10/10)` | `1.2098×` | `1.2016×` | `[1.1845×, 1.2471×]` | — |
| **T** (fixed 60-trial ref) | `60/60` | — | — | — | — | — | `1.1884×` | `1.2125×` | `1.2125×` | `[1.2125×, 1.2125×]` | — |

### 3.2 `2×2` Factorial Decomposition (Exact Two-Sided Paired Sign-Flip Permutation, `n = 10`, min `p = 2/1024 = 0.001953`)

| Endpoint | `C` Effect under `P` (`PC - PH`) | `C` Effect under `N` (`NC - NH`) | Main Effect `N - P` (raw `p`) | Main Effect `C - H` (raw `p`) | `N × C` Interaction (raw `p`) |
|---|---:|---:|---:|---:|---:|
| R2–R5 `uint32_aligned` rate | `0.0 pp` | `-62.3 pp` | `-58.6 pp (0.00195)` | `-31.1 pp (0.00195)` | **`-62.3 pp (0.00195)`** |
| R2–R5 `expert_grouped` rate | `+5.9 pp` | `-29.3 pp` | `-76.4 pp (0.00195)` | `-11.8 pp (0.0117)` | **`-35.2 pp (0.00391)`** |
| Negative-evidence abandonment (seed mean) | `+15.6 pp` | `+46.8 pp` | `+18.2 pp (0.00195)` | `+30.6 pp (0.00195)` | **`+31.2 pp (0.0117)`** |
| Normalized leaf entropy | `-0.015` | `-0.236` | `+0.026 (0.199)` | `-0.126 (0.00195)` | **`-0.222 (0.00195)`** |
| `dev` geomean speedup | `0.0000×` | `+0.0149×` | `+0.0526× (0.00195)` | `+0.0075× (0.436)` | `+0.0149× (0.436)` |
| `sealed_v2` geomean speedup | `+0.0050×` | `+0.0097×` | `-0.0099× (0.574)` | `+0.0073× (0.588)` | `+0.0047× (0.863)` |

*Multiplicity note (`gpt-6.3-astra`):* Interaction `p`-values above are endpoint-wise. Independently reproduced abandonment difference-in-differences = `+31.15 pp`, positive in `9/10` seeds, approximate paired 95% t-CI `[+11.7, +50.6] pp`. If all 18 factorial contrasts are treated as one family, `+31.2 pp` (`p = 0.0117`) would not survive simple Bonferroni correction, whereas the `-62.3 pp` `uint32_aligned` and `-0.222` entropy interactions (`p = 0.00195`) are at the exact `n = 10` sign-flip floor.

### 3.3 Preregistered `sealed_v2` Contrasts & Descriptive Paired 95% CIs
- **One-sided paired exact permutation tests (`NC > X` on `sealed_v2`):** `NC > PH` `p_raw = 0.531`, `NC > NH` `p_raw = 0.363`, `NC > PC` `p_raw = 0.577`, `NC > E` `p_raw = 0.896`, `NC > T` `p_raw = 0.949` → **all five `p_holm = 1.000`**.
- **Descriptive paired 95% t-intervals (`gpt-6.3-astra`):**
  - `NC - PH` on `sealed_v2`: **`-0.0026×`**, 95% CI **`[-0.0580, +0.0528]`** (`NC` beat `PH` on `7/10` seeds, yet trailed slightly on mean because of downside regressions on Seeds 100 and 104).
  - `NC - E` on `sealed_v2`: **`-0.0364×`**, 95% CI **`[-0.0971, +0.0244]`**.

### 3.4 Diagnostic Lineage & Generalization Audit
- **Seed 100 (plausible selection-induced workload overfitting):** Dev climbed monotonically across 4 steps (`1.0930 -> 1.1456 -> 1.1536 -> 1.1610 -> 1.1840×`), while `sealed_v2` lineage measured `[1.1843, 1.1324, 1.1872, 1.2230, 1.0629]` (primary final measurement `0.9774×`). Step 3 used root `M < 32` (`1.2230×` sealed); Step 4 replaced the root with `M_x_N < 65536`, improving dev by `+2.0%` while routing unseen high-`M`/low-`N` `sealed_v2` shapes (`V2_B5_down` `M=40,N=512`, `V2_U2` `M=56,N=640`, `V2_U4` `M=72,N=896`) into `split_k_4` (`0.784×`, `0.664×`, `0.826×`).
- **Seeds 101 and 109 (qualifying 2-step sealed record transitions under the implemented rule):**
  - **Seed 101:** baseline `1.1794×` → record 1 `1.2080×` → record 2 `1.2219×` (`+3.60%`; final step `1.2095×` primary / `1.2160×` lineage did not retain the step-3 peak).
  - **Seed 109:** baseline `1.1815×` → record 1 `1.2014×` → record 2 `1.2368×` (`+4.68%`; primary final `1.2319×`, clean 4-leaf `N < 1024 × K < 1024` tree).
  - *Caveat (`gpt-6.3-astra`):* Both are retrospectively identified record increments within statistically dependent lineages that skip intervening regressions; `2/10` has a wide 95% Wilson CI (`5.7%–51.0%`), and the `1%` threshold is smaller than some observed repeat-measurement discrepancies. This constitutes preliminary evidence of multistep artifact improvement under frozen-model feedback-driven search, not recursive improvement of model capability.
- **Seed 102 (repeat-measurement discrepancy):** Primary `sealed_v2` measurement was `1.2601×` (highest single primary measurement across all 60 runs), while the separate lineage remeasurement of the identical tree and `(block_n=64, num_warps=2)` config measured `1.1847×` (`6.0%` discrepancy, concentrated on small `V2_B1` kernels).

---

## 4. Mandatory Methodological Disclosures (`gpt-6.3-astra`)

1. **Hardware dtype & stratum:** Measurements were obtained on Colab Tesla T4 (SM75, which lacks native BF16 Tensor Cores) using the recorded `torch.bfloat16` activation configuration across all 6 arms identically. Native BF16 GPU (L4/A100/G4) and Apple M3 Pro (Metal) must be treated as separate hardware strata.
2. **Repeat-measurement uncertainty:** Identical trees remeasured in the separate lineage pass agreed tightly on Seed 101 (`1.2095×` vs `1.2160×`, `0.5%`) and Seed 109 (`1.2319×` vs `1.2368×`, `0.4%`), and identical baseline trees across `PH`/`PC` spanned `1.1639×–1.1863×` (`1.9%`), whereas Seed 100 (`0.9774×` vs `1.0629×`) and Seed 102 (`1.2601×` vs `1.1847×`) showed `6–8%` repeat-measurement discrepancies. Without clock/temperature telemetry, we do not attribute these discrepancies specifically to thermal throttling or clock drift; they require a controlled frozen-candidate replication before trusting `1%` deltas.
3. **Abandonment as a behavioral proxy:** Negative-evidence abandonment measures omission of operators empirically associated with inferior prior measurements (confounded with tree structure, co-occurring operators, and launch configs); it does not prove causal identification of intrinsically slow operators.
4. **Valid yield vs tree depth in `NC`:** All `600/600` LLM responses parsed as valid JSON; `NC` recorded `141/150` (`94.0%`) valid yield (`8` depth-3 trees + `1` schema reject) versus `150/150` (`100.0%`) in `PH`/`PC` as `NC` attempted to grow deeper branches beyond the frozen `max_depth <= 2` cap.
5. **Claims explicitly forbidden:** Do **not** claim local-model RSI is solved, that operator lock-in is solved globally, that `NC` significantly improves or is equivalent to `PH`/`E`/`T` on sealed speed, that Seed 102 establishes a reproducible `1.2601×` record, or that Campaign #2 completed Experiments B and C.

---

## 5. Next Highest-Leverage Steps (`gpt-6.3-astra`)

1. **Priority 1 — Frozen-candidate replication + `sealed_v3` selection-generalization study:** Rebenchmark the shared baseline, Seeds 100/102 disputed trees, Seeds 101/109 record transitions, and representative `E`/`T` winners under randomized order, repeated timing blocks, identical-program negative controls (measuring the empirical false-positive rate of the `1%` rule), and clock/temperature telemetry; then test workload-stratified dev validation and regression-sensitive selection for both `NC` and matched `E` on a fresh `sealed_v3` suite.
2. **Priority 2 — Execute staged Experiment B (`run_loop2_learnability_curve.py`) on BF16 GPU:** Run the QSA-only Q/V rank-4 LoRA learnability curve (`0 -> 64` AdamW steps, `lr ∈ {1e-4, 3e-4}`, `0.1×KL` replay anchor, frozen-weight SHA256 verification, gated holdout eval only if `rescue_CE drop >= 0.20` and `replay_KL <= 0.05`) to test whether weight-level absorption can internalize rescued trajectories without GDN/MoE drift.
3. **Priority 3 — Execute staged Experiment C (`run_exact_sibling_batch_bench.py`) on BF16 GPU / M3 Pro Metal:** Measure end-to-end throughput (`B=1×8` vs `B=4×2` vs `B=8×1`, `0` KL), exact expert reuse, numerical equivalence, public-only `lcb_hard` smoke selection (`12/12` AtCoder+LeetCode public extractors verified), and offline DeepConf token savings.
