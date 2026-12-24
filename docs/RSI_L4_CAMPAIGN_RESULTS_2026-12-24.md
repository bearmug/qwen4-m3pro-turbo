# Local Open-Weight RSI & `oQ3e` L4 BF16 Experimental Campaign (2026-12-24)

**Hardware:** Colab NVIDIA L4 (`23,034 MiB` VRAM, BF16, `triton 3.8.0`) · **Total Campaign Spend:** `10.95 CU` (`925.44 -> 914.49 CU`, `0` active sessions, `0.00/hr`) · **Models:** Local `Qwen4-35B-A3B-UD-Q3_K_XL` (`llama-server -np 3 --reasoning-budget 512`) and exact stock `mlx-community/Qwen4-35B-A3B-oQ3e-mtp@95e250a45e26` · **Independent Peer Reviewer:** OpenAI `gpt-6.3-astra`.

**Bottom-line verdict (`gpt-6.3-astra`):** Scientifically productive, operationally sobering. Across all three experiments, **no recursive self-improvement (RSI) was established**. Experiment 1 solved the Triton syntax-failure bottleneck (`98.75%` executable & FP32-exact LLM proposals) and exposed a deeper separation between syntactic competence, empirical adaptation, and recursive improvement. Experiment 2 validated **exact sibling expert batching (`2.470×` mean-of-ratios / `1.92×` ratio-of-means reuse at `B=8`, `0` KL)** as the highest-priority M3 Pro production optimization while rejecting approximate `XShare`/`SERE` for production. Experiment 3 confirmed bit-exact Zero-B initialization (`0.00000000`) and minimal replay drift (`KL = 0.00515`) on frozen-GDN/MoE QSA-only LoRA, but was under-stepped (4 AdamW steps) and therefore **inconclusive** on absorption learnability.

---

## 1. Experiment 1 — Preregistered 8-Seed × 5-Arm Structural Triton Evolution (`U / E / F / R / T`)

**Harness & artifacts:**
- Frozen DSL grammar & deterministic Triton compiler: [`../tools/rsi_structural_dsl/structural_triton_dsl.py`](../tools/rsi_structural_dsl/structural_triton_dsl.py)
- Warm GPU evaluator & 40-pair sealed confirmation worker: [`../tools/rsi_structural_dsl/dsl_gpu_worker.py`](../tools/rsi_structural_dsl/dsl_gpu_worker.py)
- 8-seed × 5-arm orchestrator & statistical tests: [`../tools/rsi_structural_dsl/run_structural_triton_rsi.py`](../tools/rsi_structural_dsl/run_structural_triton_rsi.py)
- Raw final JSON summary: [`../tools/rsi_structural_dsl/structural_triton_l4_summary_2026-12-24.json`](../tools/rsi_structural_dsl/structural_triton_l4_summary_2026-12-24.json)

### 1.1 Exact Evaluation Accounting
- **Pilot Gate (pre-study):** `100` uniform legal structural programs → **`100 / 100` (`100.0%`)** compiled & FP32-parity exact on L4 BF16 (**PASS**, grammar frozen).
- **Main evolutionary arms (`U`, `E`, `F`, `R`):** `8` paired seeds × `5` rounds × `3` proposals × `4` arms = **`480` structural evaluations** (each inner-autotuned over 4 launch configs `[(16,2), (32,4), (64,2), (64,4)]`, outlier-robust median across L2-flushed interleaved CUDA-event pairs).
- **Arm `T` (launch-only autotuner on fixed baseline skeleton):** **`60` launch trials** (best: `block_n=32, num_warps=2, num_stages=3`).
- **Total structural/launch trials:** `640` (`100` pilot + `480` `U/E/F/R` + `60` `T`).
- **Sealed confirmation gate:** **40 interleaved L2-flushed A/B pairs × 8 unseen workloads** (including skewed Zipf routing + unseen `768×1536` and `1536×768` shapes) across all 33 finalists (`T` + `8 × {U, E, F, R}`) plus every promoted `R` lineage step.

### 1.2 Arm Summary (Sealed Confirmation Gate, `n = 8` paired seeds)

| Arm | Description | Valid Yield | Duplicates | Mean Sealed Geomean | Median Sealed | Range `[Min, Max]` | Total LLM Tokens (In / Out) | LLM Wall |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **T** | Launch-only autotuner (60 trials, fixed baseline) | `60/60` | — | `1.0664×` | `1.0664×` | `[1.0664×, 1.0664×]` | `0` | `0s` |
| **U** | Uniform legal DSL sampling (0 LLM) | `120/120 (100.0%)` | — | `1.0501×` | `1.0631×` | `[0.9645×, 1.0710×]` | `0` | `0s` |
| **E** | Uniform legal mutation of incumbent (0 LLM) | `120/120 (100.0%)` | — | `1.0564×` | `1.0412×` | `[1.0334×, 1.1075×]` | `0` | `0s` |
| **F** | Pure Qwen4 + measurement history (no parent) | `117/120 (97.5%)` | `1` | `1.0633×` | `1.0628×` | `[1.0583×, 1.0702×]` | `130,258 / 107,155` | `2,992.9s` |
| **R** | Pure Qwen4 + incumbent + feedback (recursive) | `120/120 (100.0%)` | `1` | `1.0671×` | `1.0614×` | `[1.0586×, 1.1078×]` | `159,286 / 106,723` | `2,982.0s` |

### 1.3 Preregistered Hypothesis Tests & Recursive-Depth Audit
- **Exact paired one-sided permutation tests (Holm-Bonferroni adjusted across 5 tests):**
  - `R > U`: `p_raw = 0.1523`, **`p_holm = 0.7617`** (NULL)
  - `R > E`: `p_raw = 0.2305`, **`p_holm = 0.9219`** (NULL)
  - `R > F`: `p_raw = 0.3477`, **`p_holm = 1.0000`** (NULL)
  - `E > U`: `p_raw = 0.4180`, **`p_holm = 1.0000`** (NULL)
  - `R > T`: `p_raw = 0.5000`, **`p_holm = 1.0000`** (NULL)
- **Independent recursive-depth audit (`>=2` successive `>=+1%` sealed improvements):** **`0 / 8` seeds** (only Seed 3 had `1` promoted step: `[1.0688× -> 1.1099×]`; Seeds `0,1,2,4,5,6,7` had `0` steps and fell back to baseline).
- **Verdict:** **ACCEPT** representation result (`237/240 = 98.75%` executable & FP32-exact LLM proposals, though the historical `4.9%` unrestricted Triton comparison is not a same-session controlled ablation); **REJECT** demonstrated RSI (`R` exceeded `T` by only `+0.0007×` arithmetic mean; `0/8` 2-step recursive depth).

### 1.4 Mechanistic Audit of Proposal Concentration & Dev-to-Sealed Generalization
- **Proposal concentration across all 237 valid Qwen4 proposals:**
  - **Arm `F` (`117/120` valid):** selected `uint32_aligned` in **`117 / 117` (`100.0%`)** and `expert_grouped` in **`117 / 117` (`100.0%`)**; `pure_direct_byte = 0 / 117` → `0 / 117` beat dev baseline (median `0.3368×`, max `0.4890×`).
  - **Arm `R` (`120/120` valid):** selected `uint32_aligned` in **`119 / 120` (`99.2%`)** and `expert_grouped` in **`108 / 120` (`90.0%`)**; `pure_direct_byte = 1 / 120` (`s3_R_r3_c3`).
  - **The single escape (`s3_R_r3_c3`):** When Arm `R` dropped both expensive ops (`if M_x_N < 8192: direct+byte+split_k_4+unroll=2+stages=3+evict_first+grid_2d_mn else direct+byte+serial+grid_2d_nm`), it jumped to **`1.1335×` dev / `1.1078×` sealed** (`1.184×` `S_B1_gate`, `1.190×` `S_B8_gate`, `1.145×` `S_B4_down`, `1.075×` unseen `S_U2_1536x768_M48`), beating Arm `T` (`1.0664×`) on `6 / 8` sealed workloads and independently converging to the same structural optimum discovered by `Arm E` Seed 6 (`1.1075×` sealed).
- **Dev-to-sealed regression on `Arm E`:** Although `Arm E` beat `Arm U` on `8 / 8` seeds on the 6 dev workloads (`1.0444×–1.1465×`), `6 / 8` `E` seeds regressed from dev to sealed by `-0.004×` to `-0.080×` (`mean 1.0564×`, `median 1.0412×`), with only Seed 6 (`1.1075×`) and Seed 7 (`1.0860×`) exceeding Arm `T` (`1.0664×`).

### 1.5 Mandatory `gpt-6.3-astra` Methodological Disclosures
1. **Prompt-induced bias confound:** `DSL_SYSTEM_PROMPT` described theoretical benefits of `uint32_aligned` ("6 coalesced 32-bit loads") and `expert_grouped` ("reads shared weights once"). Therefore, Qwen4's `236/237` persistence cannot be attributed solely to pretrained priors without a neutral-description control (see Astra's recommended `2 × 2` factorial follow-up: Promotional vs Neutral descriptions × Raw history vs Explicit operator-level counterexamples).
2. **Baseline identity & normalization reconciliation:** All speedups are normalized against the fixed un-autotuned reference kernel (`BASELINE_PROGRAM` at `BLOCK_N=32, num_warps=4, num_stages=1`). The inner-autotuned baseline fallback (`BASELINE_PROGRAM` at `BLOCK_N=64, num_warps=2`) measured `1.0377×` across the 6 dev workloads and `~1.063×` (`1.0583×–1.0702×`) across the 8 sealed workloads (reflecting larger `M`/unseen shapes where `bn=64, nw=2` outperforms `bn=32, nw=4` more strongly).
3. **Selection-induced overfitting vs workload shift:** `Arm E`'s dev-to-sealed drop is consistent with selection-induced overfitting on 6 dev shapes, workload distribution shift (Zipf routing + unseen `768×1536` / `1536×768`), or both.
4. **Mechanistic uncertainty:** Register pressure and sorting launch overhead for `uint32_aligned` / `expert_grouped` remain unprofiled hypotheses without Nsight/PTX occupancy profiling; `1.1078×` is best-observed, not a proven global optimum.
5. **Statistical power:** With `n = 8` seeds, nonsignificance rejects demonstrated RSI under our preregistered criteria, not equivalence between arms.

---

## 2. Experiment 2 — Live 40-Layer `oQ3e` Batch Expert Sharing KL Screen (`XShare` / `SERE`)

Full tables & disclosures are merged into [`META_10X_EMPIRICAL_RESULTS_2026-12-22.md`](META_10X_EMPIRICAL_RESULTS_2026-12-22.md) Section 2 ([`../tools/batch_expert_share/exp2_batch_expert_share_2026-12-24.json`](../tools/batch_expert_share/exp2_batch_expert_share_2026-12-24.json)):
- **Exact sibling sharing (`0` KL):** `B=2: 12.53/16 (1.373×)`, `B=4: 20.31/32 (1.787×)`, **`B=8: 33.28/64 (2.470× mean-of-ratios / 1.92× ratio-of-means)`** → **GO (highest priority for M3 Pro Metal benchmarking)**.
- **Approximate `XShare`/`SERE` (64 live steps, unrelated prompts):** `XShare` beats `SERE` at matched budgets (`B=8 xshare_f80 KL=0.0385` vs `sere_f80 KL=0.0526`), but even `xshare_f90` exhibits `max_KL = 2.3293` at `B=8` → **NO-GO for production integration**.

---

## 3. Experiment 3 — Loop 2 Rescue-to-Absorption Diagnostic Pilot (QSA-Only Q/V Rank-4 LoRA)

**Harness & artifacts:**
- Runner: [`../tools/rsi_structural_dsl/run_loop2_absorption_lora.py`](../tools/rsi_structural_dsl/run_loop2_absorption_lora.py)
- Summary JSON: [`../tools/rsi_structural_dsl/loop2_lora_summary_2026-12-24.json`](../tools/rsi_structural_dsl/loop2_lora_summary_2026-12-24.json)

### 3.1 Protocol & Observed Results (Exact 40-Layer `oQ3e`, 30 GDN Layers + 256 MoE Experts 100% Frozen)
- **Adapters:** `20` rank-4 (`alpha=8`, `dropout=0.05`) LoRA adapters ONLY on the 10 QSA layers' `q_proj` and `v_proj` (`512,000` trainable parameters).
- **Zero-leakage split:** `8` verified rescued coding wins + `8` verified Qwen-solo replay anchors (`16` train items); `12` disjoint unseen LiveCodeBench-Hard holdout tasks; `6` disjoint unseen LiveCodeBench-Medium regression tasks.
- **Training:** `1` epoch, `grad_accum=4` (`4` AdamW steps total), `lr=2e-5`, `weight_decay=0.01`, `grad_clip=1.0`, assistant CE + `0.1 × KL(base || adapted)` on replay anchors.
- **Pre-flight Zero-B identity gate:** `max_abs_diff = 0.00000000` (**PASS**).
- **Post-train diagnostics:**
  - `rescue_CE`: `0.69313` (base) → `0.69456` (adapted), `delta = +0.00143` (effectively zero learning after 4 updates).
  - `replay_KL_post`: `0.005154`; `max_lora_B_norm = 0.010123`.
- **Paired greedy evaluation under `ThinkGuard(cap=512, reserve=512, max_new=1024)`:**
  - **Holdout (`12` LCB-Hard):** Base `1 / 12` (`lcb_hard_3744`) → Adapted `1 / 12` (`lcb_hard_3744`), `0` wins / `0` losses (`12/12` hit `cap=512` forced close in both arms).
  - **Regression (`6` LCB-Medium):** Base `1 / 6` (`lcb_medium_abc395_c`) → Adapted `1 / 6` (`lcb_medium_abc395_c`), `0` regressions (`4/6` base and `5/6` adapted hit `cap=512` forced close).
  - **Median think ratio:** `1.000` (note: capped by `ThinkGuard(cap=512)` on holdout).

### 3.2 `gpt-6.3-astra` Verdict
- **INCONCLUSIVE (failed to demonstrate learning):** 4 AdamW steps at `lr=2e-5` did not reduce `rescue_CE`, so unchanged holdout/regression pass rates neither confirm nor refute QSA-only absorption. Before any future holdout evaluation, run a narrowly scoped **learnability diagnostic** (deliberately overfit the 8 rescues with checkpointed CE and replay KL to verify that QSA-only Q/V rank-4 can actually absorb the rescue signal without GDN/MoE drift).

---

## 4. Meta-Level Takeaway & M3 Pro Engineering Decision Matrix

**Core scientific takeaway:** **Syntactic competence, empirical adaptation, and recursive improvement are separable capabilities.** Fixing syntax (`98.75%` executable DSL yield) did not produce self-improvement because Qwen4 exhibited severe proposal concentration under feedback while non-LLM evolution generalized inconsistently across unseen shapes.

| Workstream | M3 Pro Decision | Rationale / Gate |
| --- | --- | --- |
| **Exact sibling expert batching (`B=2/4/8`, `0` KL)** | **GO — highest priority** | `1.92×` ratio-of-means (`2.47×` mean-of-ratios) routing reuse at `B=8`; benchmark end-to-end Metal tok/s, latency, peak RAM, and parity vs stock MLX |
| **Approximate `XShare` / `SERE` rerouting** | **NO-GO** | `max_KL = 2.33` at `B=8` even for `f90`; unsafe for long-horizon reasoning without full reasoning-quality eval |
| **QSA-only LoRA deployment** | **NO-GO** | Inconclusive pilot (under-stepped at 4 AdamW updates; zero learning demonstrated) |
| **QSA-only learnability diagnostic** | **GO — narrowly scoped** | First prove rescue CE reduction + bounded replay KL via controlled overfit check before spending another holdout eval |
| **Local RSI (`2×2` factorial follow-up)** | **Research only (unconfirmed)** | Promotional vs neutral DSL descriptions × raw history vs explicit operator-level counterexamples, higher seed power, fresh sealed shapes |
