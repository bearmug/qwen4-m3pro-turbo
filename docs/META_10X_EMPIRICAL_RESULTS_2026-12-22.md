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
| Sibling same-prompt (`T=0.6`) | `4` | `32` | `20.31` | **`1.58×`** | `1.79×` | Moderate |
| Sibling same-prompt (`T=0.6`) | `8` | `64` | `33.28` | **`1.92×`** | `2.47×` | Moderate |
| Unrelated prompts | `2` | `16` | `14.72` | **`1.09×`** | `1.10×` | Small |
| Unrelated prompts | `4` | `32` | `27.63` | **`1.16×`** | `1.18×` | High (`~86%` fan-out) |
| Unrelated prompts | `8` | `64` | `45.74` | **`1.40×`** | `1.44×` | High (`~71%` fan-out) |

*Note:* Live 40-layer autoregressive KL evaluation (`xshare_f90`, `xshare_f85`, `xshare_f80`, `sere_f80`) is implemented and ready in `tools/batch_expert_share/colab_batch_share_screen.py` (`--only-exp2` in `run_meta10x_after_ab.py`); pending Colab L4 capacity cooldown before running the 10-minute live KL gate (`<=0.6 CU`) prior to any `shaders/moe.metal::moe_select_union` edit.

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
