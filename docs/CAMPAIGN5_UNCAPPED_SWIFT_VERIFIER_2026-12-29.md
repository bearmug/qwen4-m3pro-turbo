# Campaign #5: Uncapped Budget Decomposition, `Swift-Qwen4-oQ3e` & `k=16` Eq. 4 Audit, and Double-Oracle Replenishment (2026-12-29)

- **Date:** 2026-12-29
- **Target Hardware:** Apple M3 Pro (36 GiB unified memory, `0 MiB` swap gate)
- **Cloud Execution Hardware:** Google Colab Pro+ `Tesla T4 --high-mem` (`14.6 GiB` VRAM, `51 GiB` RAM, `2.17 CU/hr`), cached FP16+dequant PyTorch trunk (`tools/counterfactual_lora/qwen4_cuda_trunk.py` + `tools/pareto_2bit_mech/cached_decoder.py`)
- **Cloud Spend:** **`25.31 CU`** total (`806.33 CU -> 781.02 CU` remaining; `0` active sessions, `0.00/hr`)
- **Immutable Fresh Manifest:** `tools/rsi_structural_dsl/c5_fresh_manifest_2026-12-29.json` (`splits_sha256=f11ca5b1d0641224`, 100% disjoint from all 226+ Campaign #1–#4 task IDs)
- **Blind Peer Reviews:** Independent adversarial reviews from `gpt-6.3-astra` and `grok-4.7` (blind to each other; both design audit pre-run and results audit post-run)

---

## Executive Verdicts (Peer-Review Hardened)

1. **Operational Default — Keep `Stock` (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp@1aec04a401ea`) as the ONLY default.**
   - Do **not** promote `Swift-Qwen4-35B-A3B-oQ3e-mtp@3d41fae0211b` to default or co-champion yet.
   - On the 24-task non-LCB ISO+OOD Overfit Grill (`2048/4096`), `swift_k8` tied `stock_k8` at **`21/24`** (exact McNemar `+1/-1, p=1.0`), reducing mean `<think>` tokens by `-37.23%` (`492.2 -> 309.0`, paired Wilcoxon `p=0.0106`, uncorrected) — **however**, the mean drop is tail-driven (`iso4_twin` `2048 -> 62`, paired median delta `-25.0` tokens), `config.json['quantization']` differs on **`326/759`** per-layer adaptive `oQ3e` entries (`250` `hyper_connection` tensors at 8-bit in Swift vs 4/5/6-bit in Stock; `69` attention projections higher in Stock), T4 offload differed (`LOW_VRAM_OFFLOAD_FROM=12` for Stock `5.57 tok/s` vs `10` for Swift `5.28 tok/s`), and on untouched LCB Easy (`N=12, K=2`) Stock achieved higher throughput (`12.81` vs `11.36` S-solves/hr at an identical `7/12` pass rate).
   - **Action:** Treat `Swift-Qwen4-35B-A3B-oQ3e-mtp` strictly as a **high-priority efficiency candidate** for matched-runtime native Apple9 M3 Pro evaluation (`5C` sibling batching + `2K/4K/8K` Medium/Hard ladder).
2. **`k=16` Eq. 4 Alpha (`topk=16, topk_norm_k=8`, `sum(top_8)` denominator) — Retired Operationally.**
   - Scored **`17/24`** (`+1/-5`, exact McNemar `p=0.2188`, OOD Engineering `3/4 -> 0/4`), slowed decode to `3.81 tok/s` (mixed with offload `10`), and dropped verified throughput to **`13.62 solves/hr` (`-28.0%`)**.
   - **Mechanistic qualification:** Across `684,080` token-layer forward passes (clustered across 24 tasks, not independent replicates), Qwen4's flat 256-expert router (`H = 5.404–5.407` vs `ln(256) = 5.545` nats) placed `61.8%` as much probability mass on experts 9–16 as 1–8 (`mean_mass_ratio = 1.61779`). This proves a `1.62x` **routing-weight sum** under Eq. 4 alpha (not directly measured residual-vector L2 norm, since expert outputs can differ in norm and direction). Premature termination is a plausible hypothesis consistent with `14`- and `27`-token `<think>` collapses on OOD Engineering, but this operational kill does **not** statistically rule out standard `sum(top_16)` renormalization (`k16_norm16`), which remains a single optional low-priority diagnostic before any `k=10/12` sweep.
3. **5A Budget Decomposition — `2048` Is a Censoring Point on Untouched LCB Hard.**
   - Raising code reserve from `768/1280` to `768/2816` lifted syntactic completeness (`executable_complete`) from **`12.5% -> 87.5%`** (and `100.0%` at `2048/4096` for Stock), confirming output-budget truncation at `768/1280`.
   - Yet at `2048/4096` with the fixed `task.materialize(ws)` grader, **100% (`4/4` fixed-graded; `8/8` Pass 2A telemetry)** of untouched sealed LCB v6 Hard tasks still saturated `think_cap=2048` (`think_forced=True`) with **`0/4`** public/hidden solves for both Stock (`exec=100%`) and Swift (`exec=75%`).
   - Because `2048` is a censoring point (and the 95% upper bound on a `0/4` pass rate is `~0.53`), this establishes **output-budget truncation and reasoning-cap saturation**, NOT that Hard tasks are unsolvable or that additional reasoning guarantees correct algorithms.
4. **5B Candidate-Blind Double-Oracle Replenishment — Coverage Fixed, Functional Probe Discrimination Unproven.**
   - `--double-oracle-replenish-retries 2` lifted `valid_bfs=2` coverage from `6/8 -> 8/8 (100%)` on Stock and `5/7 -> 7/7 (100%)` on Swift (`2/2` stranded tasks rescued: `abc390_b` in `+125.0s`, `3799` in `+94.2s`, `+9.7%`–`+11.5%` oracle wall).
   - **However**, selected hidden solves `S` did not change (`7 -> 7`), `0/2` false positives were caught on Stock's single FP task (`3705`), and `3/6` functional-mode tasks (`3811`, `3799`, `3773`) produced **`0` agreed adversarial probes** (vs `2/2 = 100%` stdin tasks producing `6/6` agreed probes).
   - One-sided Clopper-Pearson upper bounds on TP false rejections (`0/13`, UB `0.2058`; pooled with Campaign #4 `0/23`, UB `0.1221`, with rollouts clustered by task rather than i.i.d.) do **not** establish verifier safety or FP detection effectiveness.
   - **Required engineering fix before scaling 5B on M3 Pro:** Replace free-form JSON functional probe synthesis with **schema-constrained, boundary-directed differential fuzzing** derived from materialized function signatures and public examples, using `3705` as a retrospective regression test.

---

## 0. Experimental Controls & Forensic Disclosures

### 0.1 Checkpoint Parity Audit (`Stock` vs `Swift`)

| Field | `Stock` (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`) | `Swift` (`mlx-community/Swift-Qwen4-35B-A3B-oQ3e-mtp`) | Match? |
| --- | --- | --- | --- |
| Pinned commit | `1aec04a401ea` | `3d41fae0211b` | Pinned |
| Disk footprint | `28.76 GiB` | `28.77 GiB` | Matched (`+0.01 GiB`) |
| `encoding_qwen4.py` SHA | `65b904c11960` | `65b904c11960` | Byte-identical |
| `generation_config.json` SHA | `fd7aeda4b1c5` | `fd7aeda4b1c5` | Byte-identical |
| `text_config` architecture | 40L, 256 experts, topk=8 | 40L, 256 experts, topk=8 | Byte-identical |
| `config.json['quantization']` | `759` entries (`config_sha=8bba34b6e1de`) | `759` entries | **DIFFERS on `326/759` entries** |

**Exact breakdown of the `326/759` per-layer `oQ3e` quantization differences:**
- **`hyper_connection` (`250` tensors):** Swift uses `8-bit` where Stock uses `6-bit` (`157`), `5-bit` (`85`), or `4-bit` (`8`).
- **`attn` (`74` tensors):** Stock uses higher precision on `69` projections (`8->6` × 31, `6->5` × 18, `5->4` × 17, `8->5` × 2, `6->4` × 1), while Swift uses higher precision on `5` (`6->8`).
- **`other` (`2` tensors):** Stock `5-bit` vs Swift `4-bit`.
- **`moe` experts (`0` tensors):** Zero quantization differences across MoE expert weights.

**Interpretation:** Campaign #5D compares the two **published `oQ3e-mtp` release artifacts** at equal disk footprint, NOT a weight-only BF16 ablation. Behavioral differences cannot be attributed purely to Swift's weights without a matched-quantization control.

### 0.2 Mid-Campaign LCB Grader Bug Disclosure & Clean Re-Run

During initial Pass 2 execution (`c5a_pilot_hard_8`, `N=8`), `eval_lcb_public_only` invoked `test_pub.py` without first calling `task.materialize(ws)`, causing `FileNotFoundError: public_cases.json` on LCB tasks.
- **Unaffected:** Pass 1 (24-task Overfit Grill) uses `grade_grill_task` and was 100% unaffected.
- **Fix & regression guard:** Updated `eval_lcb_public_only` and `eval_lcb_hidden_grade` in `tools/rsi_structural_dsl/run_c5_campaign.py` to call `task.materialize(ws)` + `task.check_public(ws)` / `task.check_hidden(ws)`, added `test_eval_lcb_public_and_hidden_materialize` to `tools/rsi_structural_dsl/test_c5_campaign.py` (`6/6 OK`), and re-ran all LCB evaluations cleanly in `pass2_fixed` (`5D_easy_stock`, `5D_easy_swift`, `5B_double_oracle`, `5A_hard4_stock`, `5A_hard4_swift`).
- **Reporting discipline:** Pre-fix Pass 2A (`c5a_budget_summary_2026-12-29.json`, `N=8`) is cited **strictly** for grading-independent generation/truncation telemetry (`hit_cap`, `executable_complete`, `think_med`, `code_mean`); all graded LCB scores come exclusively from `pass2_fixed`.

---

## 1. Track 5D Primary — 24-Task Non-LCB ISO+OOD Overfit Grill (`2048/4096`)

Source JSON: `tools/rsi_structural_dsl/c5d_grill_summary_2026-12-29.json`. Paired greedy decoding (`think_cap=2048, max_new=4096`). Note: these 24 tasks were previously evaluated in Campaign #4 at `1024/1600`, so they test non-LCB generalization and head-to-head artifact parity rather than independent pretraining-clean confirmation (and `21/24` should not be claimed as a controlled gain over Campaign #4's `19/24` because token budgets differ).

| Arm | T4 Offload (`LOW_VRAM`) | Pass /24 | ISO /12 (cons, `iso3_twin`) | OOD /12 (Math / Logic / Eng) | Hit Cap | Think Mean / Med | Wall (s) | tok/s | Solves/hr | Router `mass_ratio` | Router `H` (nats) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `stock_k8` | `12` | `21/24` | `10/12` (`5/5`, `False`) | `11/12` (`4/4`, `4/4`, `3/4`) | `1/24` (`4.2%`) | `492.2 / 331.0` | `3998.6` | `5.57` | `18.91` | `1.00000` (`top8=0.09394`) | `5.40722` |
| `swift_k8` | `10` | `21/24` | `10/12` (`4/6`, `True`) | `11/12` (`4/4`, `4/4`, `3/4`) | `0/24` (`0.0%`) | `309.0 / 208.0` | `3044.1` | `5.28` | `24.83` (`+31.3%`*) | `1.00000` (`top8=0.09359`) | `5.40673` |
| `stock_k16_eq4` (`k=16, norm_k=8`) | `10` | **`17/24`** | `9/12` (`3/6`, `True`) | **`8/12`** (`4/4`, `4/4`, **`0/4`**) | `0/24` (`0.0%`) | `292.0 / 230.5` | `4494.1` | `3.81` | **`13.62`** (`-28.0%`*) | **`1.61779`** (`top8=0.09447`, `top16=0.15071`) | `5.40398` |

*\*Wall-clock and `solves/hr` reflect T4 offload (`12` for Stock vs `10` for Swift and `k16_eq4`) and shorter trace length on T4, plus the `326/759` `oQ3e` quant-map difference; they do NOT extrapolate directly to native Apple9 M3 Pro.*

### Per-Task Discordant Outcomes (All 7 Tasks Where Arms Differed)

| Task ID | `stock_k8` | `swift_k8` | `stock_k16_eq4` |
| --- | --- | --- | --- |
| `iso3_twin_mountain_ridge_neg1` | `FAIL` (`219t`) | `PASS` (`18t`) | `PASS` (`33t`) |
| `iso4_twin_bookbinding_volumes` | `PASS` (`2048t`, `hit_cap=True`) | `PASS` (`62t`) | `FAIL` (`727t`) |
| `iso6_orig_dijkstra_one_coupon` | `PASS` (`717t`) | `FAIL` (`698t`) | `PASS` (`691t`) |
| `iso6_twin_drone_turbo_boost` | `PASS` (`1264t`) | `PASS` (`526t`) | `FAIL` (`564t`) |
| `ood_eng_2_merge_intervals` | `PASS` (`528t`) | `PASS` (`1069t`) | `FAIL` (`244t`) |
| `ood_eng_3_rpn_eval` | `PASS` (`778t`) | `PASS` (`725t`) | `FAIL` (`795t`) |
| `ood_eng_4_topo_sort_lex` | `PASS` (`412t`) | `PASS` (`385t`) | `FAIL` (`27t`) |

- **`swift_k8` vs `stock_k8`:** Exact McNemar `+1/-1, p=1.0` (negligible power for noninferiority). Paired Wilcoxon on `think_tokens`: mean `-37.23%` (`492.2 -> 309.0`, tail-driven by `iso4_twin` `2048 -> 62`), paired median delta `-25.0` tokens (`p=0.0106`, uncorrected).
- **`stock_k16_eq4` vs `stock_k8`:** Exact McNemar `+1/-5, net=-4, p=0.2188`. Paired Wilcoxon on `think_tokens`: mean `-40.68%`, paired median delta `-36.0` tokens (`p=0.000465`, uncorrected). OOD Engineering fell `3/4 -> 0/4` (`ood_eng_1` had `14` think tokens, `ood_eng_4` had `27` think tokens), and `iso3_orig` became syntactically non-parseable.

---

## 2. Track 5D Secondary — Untouched LCB v6 Easy Calibration (`c5_easy_calib_12`, Fixed Grader)

Source JSON: `tools/rsi_structural_dsl/c5d_easy_calib_summary_2026-12-29.json` (`N=12`, `K=2`, `think_cap=1024, max_new=2048`, fixed `task.materialize` grader).

| Arm | `pass@1` | `G` (`oracle@2`) | `S` (`first_pub@2`) | `E = G - S` | Pub-Pass Tasks (FPs) | Hit Cap | Think Mean / Med | Distinct ASTs | Wall (s) | tok/s | S-Solves/hr | Router `H` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `stock_k8` | `7/12` | `7/12` | `7/12` | `0` | `8` (`1` FP: `3705`) | `0.0%` | `151.1 / 106.5` | `1.42` | `1967.7` | `4.45` | **`12.81`** | `5.4088` |
| `swift_k8` | `7/12` | `7/12` | `7/12` | `0` | `7` (`0` FPs) | `4.2%` (`1/24`) | `185.9 / 94.5` | `1.50` | `2219.0` | `4.37` | `11.36` | `5.4123` |

On brief Easy tasks, both models tie on hidden solves (`7/12`), while Stock delivered higher S-solves/hr (`12.81` vs `11.36`) and lower mean think tokens (`151.1` vs `185.9`, because 1/24 Swift rollouts hit `think_cap=1024`, though Swift's median think was slightly lower at `94.5` vs `106.5`). Swift's `0` FPs vs Stock's `1` FP rests on a single task (`3705`) where Swift did not pass public tests.

---

## 3. Track 5A — Uncapped Budget Decomposition on Untouched Sealed LCB v6 Hard

### 3.1 Pass 2A Truncation Telemetry (`c5a_pilot_hard_8`, `N=8`, Grading-Independent Metrics Only)

Source JSON: `tools/rsi_structural_dsl/c5a_budget_summary_2026-12-29.json` (plus Colab Swift `N=8` telemetry; pre-fix `pub`/`hid` counts omitted per Section 0.2).

| Arm & Budget (`think_cap/max_new`) | `N` | Hit Cap | `executable_complete` | Think Med | Code Mean | Wall (s) | tok/s |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `Stock 768/1280` | `8` | `8/8 (100%)` | `12.5%` | `768.0` | `478.8` | `1589.5` | `6.28` |
| `Stock 768/2816` | `8` | `8/8 (100%)` | `87.5%` | `768.0` | `1057.5` | `2582.0` | `5.66` |
| `Stock 2048/4096` | `8` | `8/8 (100%)` | `100.0%` | `2048.0` | `939.5` | `3805.2` | `6.28` |
| `Swift 2048/4096` | `8` | `8/8 (100%)` | `87.5%` | `2048.0` | `1049.4` | `3943.2` | `6.07` |

### 3.2 Pass 2-Fixed Graded LCB Hard (`c5a_pilot_hard_8[:4]`, Fixed `task.materialize` Grader)

Source JSONs: `tools/rsi_structural_dsl/c5a_hard4_stock_fixed_2026-12-29.json` and `tools/rsi_structural_dsl/c5a_hard4_swift_fixed_2026-12-29.json`. Tasks: `arc190_d`, `arc193_d`, `abc394_g`, `arc192_e`.

| Arm & Budget (`think_cap/max_new`) | Pub Pass | Hid Pass | Hit Cap (`think_forced`) | `finish_reason=stop` | `executable_complete` | Think Med | Code Mean | Wall (s) | tok/s |
| --- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `Stock 768/1280` | `0/4` | `0/4` | `4/4 (100%)` | `0/4` (`4/4` length) | `0.0%` | `768.0` | `511.0` | `830.2` | `6.17` |
| `Stock 2048/4096` | `0/4` | `0/4` | `4/4 (100%)` | `4/4` | `100.0%` | `2048.0` | `1071.8` | `1984.2` | `6.29` |
| `Swift 2048/4096` | `0/4` | `0/4` | `4/4 (100%)` | `4/4` | `75.0%` (`arc192_e` syntax fail) | `2048.0` | `1233.2` | `2203.7` | `5.96` |

**Key takeaway:** Increasing code reserve eliminates code truncation (`0%–12.5% -> 87.5%–100%` syntax-valid Python), but **`think_cap=2048` remains a 100% censoring wall for BOTH Stock and Swift on untouched sealed LCB Hard**. With `N=4`, a `0/4` score still has a 95% upper bound of `~0.53`; do not rank Stock vs Swift or declare Hard unsolvable until evaluated at uncapped budgets (`4K–8K`) natively on M3 Pro.

---

## 4. Track 5B — Candidate-Blind Double-Oracle Replenishment (`retries=0` vs `retries=2`)

Source JSON: `tools/rsi_structural_dsl/c5b_double_oracle_summary_2026-12-29.json`. Evaluated across all 8 public-passing tasks from `c5_easy_calib_12` pools (6 functional, 2 stdin) using Swift as the candidate-blind brute-force/probe generator.

| Pool | Mode | `valid_bfs=2` Coverage | `FP_caught` | `TP_false_rej` (one-sided 95% UB*) | Selected `S` | Oracle Wall (s) |
| --- | --- | :---: | :---: | :---: | :---: | ---: |
| `c5d_pool_stock_k8` (`8` pub tasks, `13` TP, `2` FP) | `retries=0` | `6/8 (75.0%)` | `0/2` | `0/13` (`0.2058`) | `7 -> 7` | `2249.6` |
| `c5d_pool_stock_k8` | `retries=2` | **`8/8 (100.0%)`** | `0/2` | `0/13` (`0.2058`) | `7 -> 7` | `2468.8` (`+9.7%`) |
| `c5d_pool_swift_k8` (`7` pub tasks, `13` TP, `0` FP) | `retries=0` | `5/7 (71.4%)` | `0/0` | `0/13` (`0.2058`) | `7 -> 7` | `1913.3` |
| `c5d_pool_swift_k8` | `retries=2` | **`7/7 (100.0%)`** | `0/0` | `0/13` (`0.2058`) | `7 -> 7` | `2132.5` (`+11.5%`) |

*\*One-sided Clopper-Pearson upper bounds treat rollouts as binomial trials; because rollouts are clustered by task (up to `K=2` per task), both `0/13` (`UB=0.2058`) and pooled Campaign #4+#5 `0/23` (`UB=0.1221`) are descriptive summaries, not i.i.d. safety proofs.*

### Per-Task Oracle & Probe Breakdown (Exposing the Functional-Mode Bottleneck)

| Task ID | Mode | `valid_bfs` (`r0 -> r2`) | Agreed Probes (`r0 -> r2`) | Wall (`base + repl`) | Diagnostic |
| --- | --- | :---: | :---: | ---: | --- |
| `abc399_a` | `stdin` | `2 -> 2` | `6 -> 6` | `199.9s + 0.0s` | Full stdin agreement |
| `abc390_b` | `stdin` | **`1 -> 2`** | **`0 -> 6`** | `298.1s + 125.0s` | Rescued by `retries=2` |
| `3753` | `functional` | `2 -> 2` | `4 -> 4` | `351.4s + 0.0s` | Partial functional probes |
| `3736` | `functional` | `2 -> 2` | `6 -> 6` | `300.2s + 0.0s` | Full functional agreement |
| `3705` (Stock FP) | `functional` | `2 -> 2` | `6 -> 6` | `336.2s + 0.0s` | 6 small probes missed hidden edge (`0/2` FPs caught) |
| `3811` | `functional` | `2 -> 2` | **`0 -> 0`** | `158.5s + 0.0s` | `0` valid JSON arg probes parsed |
| `3799` | `functional` | **`1 -> 2`** | **`0 -> 0`** | `321.9s + 94.2s` | Rescued bf2, but `0` agreed functional probes |
| `3773` | `functional` | `2 -> 2` | **`0 -> 0`** | `283.4s + 0.0s` | `6` probes emitted, `0` agreed (type/schema errors) |

**Engineering diagnosis:** Stdin tasks agreed `6/6` on `2/2 (100%)` tasks because stdin has no structured argument schema. Half (`3/6`) of functional tasks produced `0` agreed probes despite having `2/2` valid brute-force oracles, and on `3705` the 6 small agreed probes did not reach the hidden failure edge. Unconstrained probe retries will not fix this — the required next step is **schema-constrained, boundary-directed differential fuzzing** (synthesizing typed argument lists strictly from the materialized function signature and examples, filtering any arg list that type-errors an oracle, and enforcing a boundary stratum of empty, off-by-one, duplicate, and limit values, with `3705` as a retrospective regression test).

---

## 5. Blind Dual Peer-Review Synthesis (`gpt-6.3-astra` & `grok-4.7`)

Both independent reviewers reviewed the complete Campaign #5 numbers blindly (neither saw the other's report) and converged on five decisive directives:
1. **Default model:** Keep `Stock` (`Qwen4-35B-A3B-oQ3e-mtp`) as the sole operational default (Astra: provisional co-champion only after native validation; Grok: keep Stock as the only default, no co-champion label). We adopt the stricter conservative rule: **Stock remains the sole default; Swift is an A/B efficiency candidate.**
2. **`k=16` Eq. 4 alpha:** Retire operationally immediately. Qualify `1.618x` as routing-weight sum (not proven residual L2 norm), and treat standard `sum(top_16)` renormalization (`k16_norm16`) as the only optional mechanistic follow-up before any `k=10/12` grid.
3. **Native M3 Pro 5A budget ladder (unified Astra + Grok protocol):** Paired greedy decoding, identical native runtime settings, fixed `task.materialize` grader, `0 MiB` swap gate:
   - **Stage 1 (Baseline):** `8` fresh Medium + `8` fresh Hard (drawn from `c5d_lcb_hard_16`; keep `c5b_confirm_hard_8` untouched) at `2048/4096`.
   - **Stage 2 (Expansion):** Same 16 tasks at `4096/6144` (or `4096/8192`).
   - **Stage 3 (Escalation):** Escalate qualifying strata to `8192/10240` (or `8192/12288`) only if `>=1` net hidden solve appears at 4K OR (`hit_cap >= 75%` and `exec >= 75%`).
   - **Stop / Confirmation gate:** Stop escalation after 8K if neither arm gains a hidden solve over baseline; freeze and run confirmation on reserved `c5b_confirm_hard_8` only once `hit_cap < 25%` and `>=1` hidden solve appears.
4. **5B Functional Probe Fix:** Replace free-form functional JSON probe generation with schema-constrained, boundary-directed differential fuzzing derived from materialized signatures and examples, using `3705` as a regression test.
5. **Claims explicitly scrubbed from this report & Obsidian vault:** No "Swift wins / new default / co-champion / faster model / M3 speedup"; no "same quantization / controlled weight ablation"; no "k=16 significantly hurts accuracy" or killing standard `sum(top_16)` renorm; no "Hard is unsolvable" or "extra thinking guarantees solves"; no "oracle is safe / FP detection works"; no claiming `21/24` beats Campaign #4's `19/24`.

---

## 6. Deliverables & Verification

- **Code & Infrastructure:**
  - `tools/counterfactual_lora/qwen4_cuda_trunk.py`: `topk_norm_k` Eq. 4 alpha support in `TrunkConfig` / `MoeBlock.routed`.
  - `tools/pareto_2bit_mech/cached_decoder.py`: Eq. 4 alpha + router mass/entropy telemetry + `generate_sample_batch()` shared-prefill paired sampling.
  - `tools/rsi_structural_dsl/run_c5_campaign.py`: Turnkey `5A/5B/5C/5D` harness with fixed `task.materialize(ws)` LCB grading, stdin + functional 5B probe execution, router telemetry, and macOS swap abort gate.
  - `tools/rsi_structural_dsl/c5_fresh_manifest_2026-12-29.json`: Immutable disjoint splits (`splits_sha256=f11ca5b1d0641224`).
  - `tools/rsi_structural_dsl/test_c5_campaign.py`: `6/6` unit tests passing (including `test_eval_lcb_public_and_hidden_materialize` and mock SSE `5C` bench).
  - `tools/run_m3pro_c5.sh`: 1-command Apple M3 Pro `5C` runner with `0 MiB` swap gate and `tg-notify` completion alert.
  - `.agents/skills/qwen4-research-orchestrator/SKILL.md`: Reusable research orchestration methodology skill.
- **Verified Local Test Suite:**
  - `python3 -m unittest tools/rsi_structural_dsl/test_c5_campaign.py -v` -> **`6/6 OK`**
  - `python3 tools/rsi_structural_dsl/run_c5_campaign.py --self-test` -> **`C5_SELF_TEST_OK`**
  - `python3 tools/rsi_structural_dsl/run_c4_overfit_grill.py --self-test` -> **`ALL_24_GRILL_ORACLES_VERIFIED_OK`**
  - `python3 -m unittest discover -s tools/exec_certified -p 'test_*.py'` -> **`49/49 OK`**
- **Raw Campaign #5 Result JSONs Committed:**
  - `tools/rsi_structural_dsl/c5d_grill_summary_2026-12-29.json`
  - `tools/rsi_structural_dsl/c5d_easy_calib_summary_2026-12-29.json`
  - `tools/rsi_structural_dsl/c5a_budget_summary_2026-12-29.json` *(Pass 2A N=8 truncation telemetry)*
  - `tools/rsi_structural_dsl/c5a_hard4_stock_fixed_2026-12-29.json`
  - `tools/rsi_structural_dsl/c5a_hard4_swift_fixed_2026-12-29.json`
  - `tools/rsi_structural_dsl/c5b_double_oracle_summary_2026-12-29.json`
