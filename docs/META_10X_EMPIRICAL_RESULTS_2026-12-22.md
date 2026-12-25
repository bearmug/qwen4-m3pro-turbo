# Meta-10x Empirical GPU Results Ledger (2026-12-22)

**Hardware:** Colab NVIDIA L4 (`23,034 MiB`) · **Backbone:** Stock `mlx-community/Qwen4-35B-A3B-oQ3e-mtp@95e250a45e26` (Exp 1 & 2) and `Qwen4-35B-A3B-UD-Q3_K_XL` (Tracks A & B) · **Frontier peer reviewer / rescue model:** OpenAI `gpt-6.3-astra` · **Total Colab spend across all tracks:** `~13.1 CU` (`942.06 CU` remaining, `0` active sessions).

---

## 1. Experiment 1 — GDN Prefix Replay & Stale-Fact Edit Leak (`n = 24` prompts + `8` edit pairs, stock `oQ3e`)

Raw artifact: [`../tools/gdn_replay/exp1_gdn_replay_screen_2026-12-22.json`](../tools/gdn_replay/exp1_gdn_replay_screen_2026-12-22.json)

### 1.1 Per-Arm Summary (`n = 24`: 8 `pos0_retrieval`, 8 `repo_context`, 8 `reasoning`)

| Arm | Mean GDN Rel Err | Mean Next-Tok KL | 64-Tok Teacher-Forced Greedy Agree | State-Only Replay Speedup vs Instrumented Prefill* | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `suffix_128` (`Tail-Replay W=128`) | `0.7196` | **`14.6216`** | **`30.4%`** | `161.43×` | **FALSIFIED** |
| `suffix_512` (`Tail-Replay W=512`) | `0.4599` | **`9.3521`** | **`51.9%`** | `80.98×` | **FALSIFIED** |
| `early64_plus_suffix512` (`pos 0..63` + `W=512`) | `0.2066` | **`3.2242`** | **`56.4%`** | `64.47×` | Proves `pos 0..63` anchor dominance (`3×` KL drop), still inaccurate |
| `suffix_2048` (`Tail-Replay W=2048`, all 24) | `0.0424` | `0.2390` | `98.7%` | `48.52×` | Exact only where `b_pos <= 2048` (`22/24` prompts) |
| `suffix_2048` (**genuinely truncated `b_pos = 2554 > 2048`**, `n = 2`) | **`0.5083`** | **`2.8680`** | **`84.4%`** | `44.0×` | **FALSIFIED** even at `W = 2048` |
| **`frontier_exact_s1024` (`FrontierReplay`, stride 1024)** | **`0.000000`** | **`0.000000`** | **`100.0%`** | **`81.46×`** | **EXACT — PROMOTE (with RAM-economics gate below)** |

### 1.2 Stale-Fact Edit-Leak Sub-Test (`Portal`-style QSA update + stale GDN, `n = 8`)
- `portal_stale_gdn_leaked_old`: **`0 / 8`** (one-sided 95% Clopper-Pearson upper bound: `31.2%`) — QSA attention dominates verbatim fact retrieval when QSA KV is updated.
- However, corrupting GDN state (`suffix_512`) altered `<think>` opening phrasing immediately (`8/8` emitted the answer inside the first 48 tokens vs `2/8` for `ref_new` and `1/8` for `portal_stale_gdn`), corroborating our Dec 22 finding that QSA governs verbatim copy lookup while GDN governs reasoning trajectory & pacing.

### 1.3 Mandatory `gpt-6.3-astra` Peer-Review Disclosures & M3 Pro Architecture Decision
1. **Speedup numerator/denominator caveat (`*`):** `81.46×` compares state-only GDN replay kernel time against instrumented reference prefill (which includes `extract_gdn_trace`) and excludes checkpoint construction and trace transfer; candidate states clone reference QSA/PLE states before swapping GDN recurrence; token agreement is teacher-forced (not free-running 128-token generation).
2. **Critical M3 Pro RAM-economics catch:** Caching `1,024` FP32 `(k, v, beta, glog)` trace tokens costs **`32.25 MiB` per GDN layer** (`~968 MiB` across 30 layers), versus **`2 MiB` per GDN layer** (`60 MiB` FP32 / `30 MiB` FP16 across 30 layers) for a full exact recurrent snapshot `S`.
3. **Verdict:** **KILL** approximate `Tail-Replay` / `SuffixReplay` on `Qwen4-35B-A3B`. **GO (experimental, default-off)** for exact intermediate checkpointing (`src/prefix_replay.h`), prioritizing **multi-point FP16 `S` snapshots** (and only adopting trace replay after an **equal-memory-budget, 50+ session M3 Pro crossover benchmark** vs `RadixPrefixCache` proves `>=20%` median TTFT reduction, `0` p95 regression, and `0` greedy divergence).

---

## 2. Experiment 2 — Real `oQ3e` Batch MoE Fan-Out (`B = 2, 4, 8`, `128` decode steps)

Captured directly from stock `oQ3e` 40-layer batched decode on Colab L4:

| Regime | Batch `B` | Max Slots (`8B`) | Mean Exact Unique Experts `U` | Ratio-of-Means Sharing (`8B / mean(U)`) | Mean-of-Ratios `mean(8B / U)` | Headroom for `XShare`/`BASE` (`K=8`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Sibling same-prompt (`T=0.6`) | `2` | `16` | `12.53` | **`1.28×`** | `1.37×` | Small |
| Sibling same-prompt (`T=0.6`) | `4` | `32` | `20.31` | **`1.58×`** | `1.79×` | Moderate |
| Sibling same-prompt (`T=0.6`) | `8` | `64` | `33.28` | **`1.92×`** | `2.47×` | Moderate |
| Unrelated prompts | `2` | `16` | `14.72` | **`1.09×`** | `1.10×` | Small |
| Unrelated prompts | `4` | `32` | `27.63` | **`1.16×`** | `1.18×` | High (`~86%` fan-out) |
| Unrelated prompts | `8` | `64` | `45.74` | **`1.40×`** | `1.44×` | High (`~71%` fan-out) |

### 2.1 Live 40-Layer Autoregressive KL Screen (`2026-12-24`, stock `oQ3e`, unrelated prompts, `64` steps)

Raw artifact: [`../tools/batch_expert_share/exp2_batch_expert_share_2026-12-24.json`](../tools/batch_expert_share/exp2_batch_expert_share_2026-12-24.json) (`KL(p_exact || p_approx)` measured on matched-prefix next-token distributions across `64` autoregressive decode steps).

| Batch `B` | Exact Mean `U` | Policy | Shared Mean `U` | Unique Reduction | Mean Next-Tok KL | Max Next-Tok KL | Greedy Top-1 Agree |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `4` | `26.62` | `xshare_f90` | `23.83` | `-10.48%` | `0.02277` | `0.6657` | `95.70%` |
| `4` | `26.62` | `xshare_f85` | `22.70` | `-14.74%` | `0.03336` | `1.3884` | `94.53%` |
| `4` | `26.62` | `xshare_f80` | `21.32` | `-19.91%` | `0.04462` | `1.0192` | `94.53%` |
| `4` | `26.62` | `sere_f80` | `21.32` | `-19.91%` | `0.05537` | `1.6991` | `92.58%` |
| `8` | `44.91` | `xshare_f90` | `40.35` | `-10.14%` | `0.02487` | `2.3293` | `96.48%` |
| `8` | `44.91` | `xshare_f85` | `38.14` | `-15.06%` | `0.03182` | `2.2414` | `94.92%` |
| `8` | `44.91` | `xshare_f80` | `35.96` | `-19.92%` | `0.03850` | `2.6289` | `92.77%` |
| `8` | `44.91` | `sere_f80` | `36.05` | `-19.72%` | `0.05265` | `1.1456` | `92.97%` |

### 2.2 `gpt-6.3-astra` Peer-Review Verdict & Disclosures
- **GO (highest priority) — Exact Sibling Expert Batching (`0` KL):** Natural exact routing overlap reaches `1.92×` ratio-of-means (`2.47×` mean-of-ratios) at `B = 8` on same-prompt parallel reasoning traces without any routing approximation. **Caveat:** `2.47×` routing reuse is **not** `2.47×` wall-clock throughput; actual M3 Pro Metal speedup depends on memory bandwidth, dispatch overhead, dense QSA/GDN share, and Metal occupancy, and must be benchmarked end-to-end against stock MLX at `B = 2/4/8`.
- **NO-GO — Production Approximate `XShare` / `SERE`:** Although `XShare` beats `SERE` at matched unique-expert budgets (`KL 0.0385` vs `0.0526` at `B = 8, f80`), even conservative `xshare_f90` exhibits `max_KL = 2.3293` at `B = 8` over a short 64-step horizon on matched prefixes. `>95%` single-step greedy agreement does not guarantee free-running multi-thousand-token reasoning fidelity; do **not** integrate approximate rerouting into `shaders/moe.metal` without a long-horizon reasoning benchmark.

---

## 3. Companion Local + Frontier Validation (`Qwen4-35B-A3B` + `gpt-6.3-astra`)

- **Track A (`n = 12` paired stuck checkpoints, 1-shot `ask-frontier` diagnosis `<=600` out tok):**
  - **Control (local retry):** `1 / 12` (`8.3%`), mean wall `154.2s`.
  - **Astra 1-Shot Rescue:** **`8 / 12` (`66.7%`)**, mean wall `103.2s` (including `13.3s` Astra latency).
  - **Discordant pairs:** **`+7` Rescue-only wins, `0` Control-only losses** → exact two-sided McNemar **`p = 0.015625`**.
  - **Frontier economics:** `18,409` input + `5,505` output tokens across all 12 pairs = **`3,416` total tokens (`2,630` in + `786` out) per incremental hard solve**.
  - *Astra peer-review disclosure:* Establishes conditional rescue efficacy on stuck checkpoints (7 discordant pairs; 1 loss shifts `p` to `0.0703`), not general superiority on unsolved pools.
- **Track B (`gen8`, `n = 8` paired) + Local Harness Fix:**
  - Bundling `max_tokens_per_turn: 4096 -> 6144` + 1 clean continuation nudge + `180s` budget lifted solo `Qwen4` Control on `gen8` from `4/8` (`3` silent `smoke=True, hidden=False`) → **`8/8` (`100%`)**, achieving **`23/23` (`100%`, 95% exact Clopper-Pearson lower bound `85.2%`) solo solves** across `deep8` (`8/8`), `gen8` (`8/8`), and LiveCodeBench Medium (`7/7`) at `$0` marginal frontier inference spend.
  - Upfront Track B spec-tests tied `8/8` vs `8/8` while spending `22,124` frontier tokens (`10,569` in / `11,555` out; total wall `580.6s` vs `645.0s` Control, cutting `gen_05` `180.0s -> 104.1s` and `gen_06` `180.0s -> 131.5s`).

---

## 4. Campaign #2 Update (2026-12-24) — `2×2` Factorial Local-RSI Study

Full report, exact factorial decomposition, and `gpt-6.3-astra` peer-review disclosures: [`CAMPAIGN2_FACTORIAL_RSI_RESULTS_2026-12-24.md`](CAMPAIGN2_FACTORIAL_RSI_RESULTS_2026-12-24.md) (`11.13 CU` on Colab Tesla T4 `--high-mem`, `903.36 CU` remaining, `0` active sessions; Experiments B & C staged in `tools/rsi_structural_dsl/` awaiting BF16 GPU / M3 Pro availability):
- **Behavioral adaptation (`PASS` on 2/2 mechanism criteria):** Removing promotional prompt descriptions (`N`) and supplying strict per-seed empirical operator summary JSON (`C`) produced a strong `N × C` factorial interaction — cutting slow `uint32_aligned` adoption from `100.0%` (`PH`/`PC`) and `72.9%` (`NH`) to **`10.8%` (`NC`)** (`-62.3 pp` interaction, `p = 0.00195`) and raising prospective negative-evidence abandonment from `42.3%` (`PH`) / `46.2%` (`NH`) / `58.1%` (`PC`) to **`93.6%` (`NC`)** (`10/10` seeds vs each comparator, `p_holm = 0.00293`; interaction `+31.2 pp`, `9/10` seeds, `p = 0.0117`).
- **Held-out generalization (`FAIL` on 2/2 optimization/depth criteria):** Behavioral adaptation did **not** yield statistically supported `sealed_v2` superiority (`NC` `1.1735×` vs `PH 1.1760×`, `NH 1.1638×`, `PC 1.1810×`, matched `E 1.2098×`, fixed `T 1.2125×`; all five `p_holm = 1.000`; `2/10` seeds met the 2-step `>=1%` record criterion vs registered `>=5/10`), exposing selection-induced workload overfitting (e.g., Seed 100) and T4 repeat-measurement uncertainty (`6–8%` on Seeds 100/102) as the next bottleneck.

---

## 5. Campaign #3 Update (2026-12-25) — Gated 3-Stage Breakthrough Roadmap (`36.76 CU` L4, Blind `gpt-6.3-astra` + `grok-4.7` Peer Review)

Full report, tables, and blind dual peer review: [`CAMPAIGN3_GATED_BREAKTHROUGH_RESULTS_2026-12-25.md`](CAMPAIGN3_GATED_BREAKTHROUGH_RESULTS_2026-12-25.md) (`36.76 CU` on Colab NVIDIA L4, `866.60 CU` remaining, `0` active sessions):
- **Bet 1 (Exact Parallel Search, `N=60` strictly disjoint LCB-v6 Hard, `8.65 CU`):** Public-only `B=8` selection lifted accuracy from **`10/60 (16.7%)` → `19/60 (31.7%)`** (**`+15.0 pp`, `9–0` paired McNemar `p = 0.00391`**, `95%` of `oracle@8`, replicated identically at `+15.0 pp` on `dev_20` and `sealed_40`); public-verifier precision was **`19/31 (61.3%)`** (`54.2%` on `sealed_40`), confirming test-suite hardening as the next lever. PyTorch `oQ3e` sibling expert reuse held at `2.27–2.56×` early and `1.81–2.03×` after `1,280` tokens (`0.0` Step-0 logit diff).
- **Bet 3 (Minimal Frontier Intervention + Active Placebo + Provider Diversity, `31×7 = 217` evals, `5.23 CU`):** `astra_600` (`465w` diagnosis, no code) hit **`14/31 (45.2%)`** vs `local_retry` **`4/31 (12.9%)`** (`10–0`, `p=0.00195`, surviving 6-arm Bonferroni) and active placebo **`6/31 (19.4%)`** (`10–2`, `p=0.0386`); `astra_128` (`103w`) hit `10/31 (32.3%)` (`R=0.60`, `p=0.0313` vs local, missed `R>=0.75` gate); `astra_48` (`30w`) `4/31` and `grok_128` (`grok-4.7` `--reasoning-effort low`, 3/31 timeouts) `3/31` (`0` unique wins) failed. Post-hoc stratification on the `n=25` `B8`-unresolved residuals gave `local_retry 0/25` vs `astra_600 9/25 (36.0%, p=0.00391)`.
- **Bet 2 / Bet 4 (Code-Only Pure-KL QSA-Only LoRA Falsified):** Pure `1.0×KL` replay cut code-anchor `replay_KL` `8.6×` (`0.1869 → 0.0218`), but a `0/12 → 2/12` holdout flip at `think_cap=768` was **100% reproduced by a cyclically shuffled-pairing negative control** (`2/12` on the exact same two tasks + `2/6` regression) and collapsed under a `B=2` audit (`1/2 vs 1/2`). On untruncated fresh `lcb_medium` (Bet 4), code-only ephemeral TTT (`1/12` at `s=16`, `2/12` at `s=32`) and shuffled control (`2/12`) all regressed below frozen `base_zero_shot` (`3/12`) and caused `<think>` collapse (`think=0`) due to **KL state-distribution mismatch** (code-only KL anchors leave `<think>` prefixes unconstrained).


