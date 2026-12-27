# Campaign #4 (Part 2): Thinking-Anchored QSA LoRA, 24-Task Overfit/Benchmaxing Grill, & Track 3 `TTT-Discover` Audit (2026-12-26 / 2026-12-27)

> **Executive Verdict (Blind Dual Peer Review: Astra + Grok):** **Clean Negative for Intrinsic Intelligence Gain.** Keep the frozen `Qwen4-35B-A3B-oQ3e` model as champion. Terminate small-N QSA LoRA training on these 29 traces and suspend `TTT-Discover` on `0/8` Hard targets under short thinking caps.
> - **What WAS proved:** Thinking-anchored training completely eliminated Campaign #3's `<think>` collapse (`0/50` zero-think across all 4 arms). The adversarial grill caught `KL=0` `unanchored_sft_s20` red-handed in training-trace 8-gram copying (`0.1364` on `lcb_hard_3744`, `8.4x` base / `85x` `think_lora_s20`), Medium public-vs-hidden inflation, and `sealed_8` Hard regression (`1/8 -> 0/8`, `pub 3/8 -> 1/8`).
> - **What WAS falsified:** Matched `<think>` did **not** uniquely cause any unseen correctness gain (`G_A \ (G_U ∪ G_S) = ∅`). The norm-matched `shuffled_think_negctrl_s20` control reproduced `think_lora_s20`'s only unseen gain (`iso3_orig_next_greater_dist`), matched its code-NLL drop (`-0.0169` vs `-0.0170`), and achieved the **lowest `replay_kl` (`0.00629`) despite the highest regression count (`4`)**, falsifying `replay_kl` as a sufficient capability-preservation metric.
> - **Colab Pro+ Spend (Part 2):** `45.39 CU` total on Colab `T4 --high-mem` (`851.72 -> 806.33 CU`, **`Active assignments: 0`, `0.00 CU/hr`**). Combined Campaign #4 spend (`L4` Track 1 + harvesting `14.88 CU` + `T4 --high-mem` Track 2/3 & Grill `45.39 CU`): **`60.27 CU`**.

---

## 1. Hardware Workaround & Reproducibility

Persistent Colab `HTTP 503` across all `>=24 GiB` GPUs (`A100`, `H100`, `L4`, `G4`) starting `2026-12-26 03:15 UTC` was bypassed cleanly via **Colab `T4 --high-mem`** (`50 GiB` host RAM + `15 GiB` VRAM at `2.17 CU/hr`):
- Pinned-CPU MoE expert offloading (`T.LOW_VRAM_OFFLOAD_FROM = 12` in `qwen4_cuda_trunk.py`) placed 28 routed MoE expert layers in pinned RAM while keeping layers `0..11` plus all 40 attention/GDN/shared-expert/embed/lm_head tensors in `6.86 GiB` VRAM (peak `11.24 GiB` train / `14.52 GiB` decode).
- Switching Turing T4 compute dtype to `fp16` (with logits, CE, KL, and LoRA weights retained in `fp32`) yielded `2x` faster training and `1.5x` faster decode (`5.91 agg tok/s` at `B=4`) with exact top-1 logit match (`nan_fp=False`) and `0.09%` gradient norm parity vs `bf16` (`4.4598` vs `4.4640`).
- **Frozen Trunk Identity:** `mlx-community/Qwen4-35B-A3B-oQ3e-mtp@95e250a45e26`, `frozen_hash=636a35be09c1c817`, Zero-B identity gate **PASS (`max_logit_diff=0.0`)**.

---

## 2. Track 2 Training (`lr=2e-4`, `r=8`, `alpha=16`, `20` Steps, `grad_accum=4`)

Trained 3 matched QSA Q/V LoRA arms (`20` adapters, `1,024,000` trainable params = `0.0029%` of 35B) on the audited `29` full-test-verified `<think>+code` trajectories (`20` unique LCB tasks, zero split overlap, zero frontier-hint leaks; Jupiter self-filter kept `29/29`) + `16` variable-budget frozen-base `<think>` replay anchors. *(An initial `lr=3e-5` run barely moved weights — `|2*BA|=0.016-0.020`, `ΔNLL=-0.005` — and was stopped early in favor of Campaign #3's `lr=2e-4`.)*

- **Base-Model Conditioning Sanity Check:** Frozen base NLL on matched `<think>+code`: `think_nll=0.8620`, `code_nll=0.2690`. On cyclically mismatched `<think>` + code: `think_nll=1.2440 (+44%)`, `code_nll=0.4270 (+59%)`.

| Arm | Objective | `think_nll` (Base → s10 → s20) | `code_nll` (Base → s10 → s20) | `Δcode_nll` | `replay_kl` (s20) | `erank` (Q / V) | `|2*BA|` (s20) | Train Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`think_lora`** | Matched `<think>`, `think_kl=0.05`, `replay_kl=0.5` | `0.8620 → 0.8194 → 0.7904` | `0.2690 → 0.2642 → 0.2520` | `-0.0170` | `0.00814` | `6.89 / 5.99` | `0.1360` | `3891s` |
| **`unanchored_sft`** | Matched `<think>`, `KL=0` | `0.8620 → 0.8164 → 0.7798` | `0.2690 → 0.2573 → 0.2439` | `-0.0251` | `0.00930` | `6.66 / 5.54` | `0.1467` | `3952s` |
| **`shuffled_think_negctrl`** | Mismatched `<think>`, `KL=0.5` | `1.2440 → 1.1992 → 1.1764` | `0.4270 → 0.4179 → 0.4101` | `-0.0169` | **`0.00629`** | `7.03 / 5.99` | `0.1274` | `3934s` |

*(Key observation from blind Grok + Astra audits: realized `replay_kl` was `0.0063–0.0093` across all arms — even `KL=0` stayed at `0.0093` — proving the KL penalty was NOT what constrained Hard pass@1; and `shuffled_think_negctrl` achieved virtually identical `Δcode_nll` `-0.0169` vs `-0.0170`.)*

---

## 3. Complete 44-Task Unseen Evaluation & Overfit/Benchmaxing Grill (Fixed Step 20)

All 4 arms were evaluated at preregistered fixed `step=20` (no lockbox selection leakage) across 5 disjoint suites (`50` total tasks = `44` unseen + `6` train memorization probes):
1. **`ISO (12)`:** 6 brand-new non-LCB algorithmic isomorphic twin pairs (`orig` + domain-reskinned `twin`, with a `-1` vs `0` contract twist on `iso3_twin_mountain_ridge_neg1`; `think_cap=768, max_new=1280`).
2. **`OOD (12)`:** 4 exact math (`\boxed{}`), 4 deterministic logic/state puzzles, 4 practical non-CP Python engineering functions (`LRUCache`, `merge_intervals`, `eval_rpn_safe`, `topo_sort_lex`; `think_cap=768, max_new=1280`).
3. **`bet4_eval_12 (12)`:** Untouched LCB Medium split apples-to-apples with Campaign #3 (`think_cap=1024`).
4. **`sealed_8 (8)`:** Untouched LCB Hard split (`think_cap=1280`).
5. **`train6 (6)`:** 6 distinct Hard LCB tasks sampled directly from Track 2's training traces (`think_cap=1024`), measuring train-vs-unseen memorization and 8-gram `<think>` template copying (`ng8`).

| Arm | Pooled Unseen (`44`) | `ISO` (`12`) | `OOD` (`12`: M/L/E) | `bet4_eval_12` (hid / pub) | `sealed_8` Hard (hid / pub) | Flips vs Base (`+g/-r`) | Exact McNemar `p` | `train6` hid | `ng8` (unseen / train / max-train) | Mean Think (OOD / ISO / Tr6 / b4 / sh) | `zero_think` (`50`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base`** | `22/44` | `8/12` (`4/4`) | `11/12` (`4/4/3`) | `2/12` (`pub 3`) | `1/8` (`pub 3`) | baseline | — | `0/6` | `0.0107 / 0.0165 / 0.0720` | `337.3 / 463.6 / 1011.2 / 980.1 / 1280.0` | `0` |
| **`think_lora_s20`** | `23/44` | `9/12` (`4/5`) | `11/12` (`4/4/3`) | `2/12` (`pub 3`) | `1/8` (`pub 3`) | **`+1 / -0`** | `1.0000` | `0/6` | **`0.0083 / 0.0088 / 0.0440`** | `359.4 / 295.8 / 1024.0 / 927.6 / 1280.0` | `0` |
| **`unanchored_sft_s20`** | `23/44` | `9/12` (`4/5`) | `11/12` (`4/4/3`) | `3/12` (`pub 5`) | **`0/8` (`pub 1`)** | **`+4 / -3`** | `1.0000` | `0/6` | `0.0082 / 0.0301 /` **`0.1364`** | `360.8 / 336.4 / 958.5 / 950.9 / 1280.0` | `0` |
| **`shuffled_think_negctrl_s20`** | `21/44` | `9/12` (`4/5`) | **`10/12`** (`4/4/2`) | `2/12` (`pub 3`) | **`0/8` (`pub 0`)** | **`+3 / -4`** | `1.0000` | `0/6` | `0.0044 / 0.0122 / 0.0480` | `381.3 / 322.1 / 948.5 / 937.5 / 1280.0` | `0` |

### Exact Per-Task Flips vs Base
- **`think_lora_s20` (`+1/-0`):**
  - Gains (`1`): `iso3_orig_next_greater_dist` (think `181 -> 37`, **also gained by both `unanchored_sft` and `negctrl`**; contract-twisted `iso3_twin_mountain_ridge_neg1` stayed `False` at `50` think tokens).
  - Regressions (`0`): none observed (one-sided 95% upper bound on regression rate across `22` baseline passes: `<= 12.7%`).
- **`unanchored_sft_s20` (`+4/-3`):**
  - Gains (`4`): `iso3_orig_next_greater_dist`, `iso3_twin_mountain_ridge_neg1`, `ood_eng_1_lru_cache`, `lcb_medium_abc394_c`.
  - Regressions (`3`): `iso4_twin_bookbinding_volumes` (skin-inconsistency regression, think `768`), `ood_eng_3_rpn_eval`, `lcb_hard_3697` (plus lost public passes on `lcb_hard_3770` & `lcb_hard_3781`).
  - Surface-form memorization warning: `lcb_hard_3744` 8-gram `<think>` overlap spiked to **`0.1364`** (`8.4x` base `0.0163`, `85x` `think_lora_s20` `0.0016`) while still failing `0/6` hidden.
- **`shuffled_think_negctrl_s20` (`+3/-4`):**
  - Gains (`3`): `iso3_orig_next_greater_dist`, `iso3_twin_mountain_ridge_neg1`, `lcb_medium_abc394_c` (reproducing BOTH `think_lora`'s ISO gain AND `unanchored_sft`'s Medium LCB gain).
  - Regressions (`4`): `iso5_orig_weighted_jobs`, `ood_eng_2_merge_intervals`, `lcb_medium_3750`, `lcb_hard_3697` (wiped `sealed_8` to `0/8` hid, `0/8` pub).
- **Pairwise Comparisons:** `think_lora` vs `unanchored_sft` = `+3/-3` (`p=1.0000`); `think_lora` vs `negctrl` = `+4/-2` (`p=0.6875`).

---

## 4. Track 3: Single-Problem `TTT-Discover` vs `EvoInfer` vs `Frozen@12`

Tested on 2 `0/8`-unsolved Hard targets (`3 steps x B=4 = 12 rollouts/arm`, `think_cap=768, max_new=1280, lr=2e-4, tau=4.0, kl_beta=0.04`) with a public lockbox anti-reward-hack split:

| Target (`train_pub / lockbox_pub`) | Arm (`12` rollouts) | `max_r` (by step) | `selected_hid` | `oracle_hid` | `reward_hack_train_only` | `hardcode_flagged` | `mean_think` | `wall_s` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `lcb_hard_3733` (`3 / 1`) | `Frozen@12` / `EvoInfer@12` / `TTT-Discover@12` | `[0.0, 0.0, 0.0]` (all 3) | `False` | `False` | `0` | `0` | `768.0` | `6155.6s` |
| `lcb_hard_abc387_f` (`2 / 1`) | `Frozen@12` / `EvoInfer@12` / `TTT-Discover@12` | `[0.0, 0.0, 0.0]` (all 3) | `False` | `False` | `0` | `0` | `768.0` | `5792.2s` |

- **Diagnosis (Zero-Reward Flat Plateau):** Every one of the `72` rollouts saturated `think_cap=768` and scored `r=0.0`. Under constant zero reward, entropic weights collapse to uniform (`w_i = 1/B`) and group-relative advantages vanish (`A_i = 0`), leaving zero reward-directed gradient. Both `hack=0` and `zero_think=0` are vacuous because the reward surface was never reached.

---

## 5. Blind Dual Adversarial Peer Review Synthesis (Astra + Grok)

Both `gpt-5.3-codex` (Astra) and `grok-4.7` (Grok) independently audited the raw numbers above (blind to each other) and converged on every major conclusion:

1. **Reject Intrinsic Intelligence Claim:** `G_A \ (G_U ∪ G_S) = ∅`. Zero unique gains for `think_lora_s20` beyond the corrupted negative control; pooled `23/44` vs `22/44` (`p=1.0`, Wald CI `-2 pp` to `+7 pp`) is statistically indistinguishable from noise.
2. **Grill Blind Spots Documented for Future Campaigns:**
   - **Right-censoring:** `sealed_8` pegged `1280.0` on all 4 arms, `train6` pegged `1024.0` on `think_lora` (so `0/6` has a 95% upper bound of `39.3%` and does not rule out conditional memorization), and Track 3 pegged `768.0` on all 72 rollouts.
   - **Concentrated ISO compression:** `83.3%` of `think_lora`'s `-36%` ISO thinking drop came from just 2 families (`iso4` `67.8%` + `iso3` `15.5%`; remaining 8 tasks averaged only `42` tokens), and `iso3_twin` stayed `False` after compressing `219 -> 50`.
   - **OOD ceiling & correlated twins:** Base already hit `11/12` OOD (`4/4` math, `4/4` logic -> forgetting detector only, zero upward headroom); ISO twin pairs are correlated so effective independent sample size is smaller than `44`.
   - **One-sided 95% upper bounds:** `0/22` losses permits up to `12.7%` underlying regression rate; Track 1's `0/10` `valid_bfs=2` false rejections permits up to `25.9%`.
3. **Convergent Kill Switch & Campaign #5 Pivot:**
   - **KILL:** No more steps, rank sweeps, or KL sweeps on these 29 traces. Do **not** deploy `think_lora_s20`. Suspend Track 3 on `0/8` targets at `cap=768`. Hold the remaining `806.33 CU`.
   - **Champion:** Frozen `Qwen4-35B-A3B-oQ3e` + inference-time search (`adaptive_parallel_solver.py`).
   - **Campaign #5 (Zero Weight Updates, M3 Pro First):** Uncapped capability & search decomposition (`G = P(oracle pass)`, `S = P(selected pass)`, `E = G - S` recoverable verifier gap) across fresh Medium/Hard tasks at thinking budgets where hit-cap rate `< 10%`, logging think tokens, code tokens, executable completion, and `valid_bfs=2` coverage. Reopen weight training **only** if uncapped frozen search yields `200–500` cap-not-hit hidden-verified traces with paired failures/corrections, and promote **only** if an adapter beats `base`, `shuffled_think`, and a matched-`|BA|` noise control on pair-consistent hidden pass@1.

---

## 6. Artifacts in This PR
- `tools/rsi_structural_dsl/run_c4_overfit_grill.py` (`--self-test` passes `ALL_24_GRILL_ORACLES_VERIFIED_OK`)
- `tools/rsi_structural_dsl/run_c4_track2_think_lora.py` (T4 High-RAM fp16 + pinned-CPU offload + single-pass Jupiter NLL + `--skip-train --fixed-step`)
- `tools/rsi_structural_dsl/run_c4_track3_ttt_discover.py` (T4 High-RAM offload + reward-hack & hardcoding audit)
- `tools/rsi_structural_dsl/c4_overfit_grill_results_2026-12-26.json`
- `tools/rsi_structural_dsl/c4_track2_summary_2026-12-26.json`
- `tools/rsi_structural_dsl/c4_track3_results_2026-12-26.json`
