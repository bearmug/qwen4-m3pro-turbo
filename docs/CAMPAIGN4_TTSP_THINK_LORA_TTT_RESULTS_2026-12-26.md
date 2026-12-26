# Campaign #4 Results: Split-Role Double-Oracle TTSP, M3-Pro Solver Upgrade, & Staged Track 2/3 Harnesses (2026-12-26)

**Model:** Qwen4-35B-A3B (`Q4_K_M` for Track 1 & Track 2 harvesting; `qwen4_oq3e` for Track 2/3 LoRA/TTT)  
**Benchmark:** Apples-to-apples Campaign #3 disjoint LiveCodeBench v6 Hard `N=60` (`dev_20` + untouched `sealed_40`) + `bet4_eval_12` Medium regression guard  
**Compute:** `14.88 CU` spent on Colab Pro+ (`10.10 CU` Track 1 + `4.78 CU` Track 2 trace harvesting); **`851.72 CU` remaining** (`Active assignments: 0`, `0.00/hr`).  
**Blind Peer Review:** Independent blind audits by `gpt-6.3-astra` and `grok-4.7` (both pre-flight protocol stress-tests and post-Track-1 audits).

---

## Executive Verdict

1. **Track 1 (`N=60` Zero-Frontier Split-Role Double-Oracle TCS + TTSP Self-Play — COMPLETE):**
   - Pushed zero-frontier hidden-test pass rate on LiveCodeBench v6 Hard from **`19/60 (31.7%)`** (`B=8`) and **`20/60 (33.3%)`** (`B=12` blind control) to **`23/60 (38.3%)`** (`dev_20: 8/20 = 40.0%`, untouched `sealed_40: 15/40 = 37.5%`, pool oracle `24/60 = 40.0%`).
   - **Honest statistics (blind Astra + Grok consensus):**
     - vs `B=1` (`10/60`): `+21.7 pp (2.30×)`, McNemar `13–0`, `p=0.00024` (compute-confounded; restates Campaign #3's `B=8` jump).
     - vs `B=8` (`19/60`): `+6.7 pp`, McNemar **`4–0`**, exact **`p=0.125`** (directional, zero regressions).
     - vs `B=12` blind control (`20/60`): `+5.0 pp`, McNemar **`4–1`**, exact **`p=0.375`** (`2–0, p=0.50` on untouched `sealed_40`) — **underpowered / inconclusive** for statistical superiority over equal-GPU-time blind sampling.
   - **Sharpest scientific finding:** **Oracle coverage—not precision—is the bottleneck.** Across all `31` Wave-1 public passers (`19 TP / 12 FP`), `valid_bfs=2` (`14/31`) caught/reranked **`3/4 (75.0%)`** false positives with **`0/10 (0.0%)`** true-positive false rejections (one-sided 95% exact upper bound `25.9%`). Meanwhile, **`6/12 (50.0%)` of all false positives sat stranded at `valid_bfs=1`**—literally one independent public-passing brute-force solver short of double-oracle eligibility!
2. **Immediate M3-Pro Production Upgrade (SHIPPED & VERIFIED — 49/49 tests OK):**
   - Folded BOTH blind reviewers' exact engineering upgrades directly into `tools/exec_certified/adaptive_parallel_solver.py` (`adaptive_parallel_v2` behind `--double-oracle` and `--ttsp-revisions`):
     - **Astra's adaptive candidate-blind reference-solver replenishment:** when `len(valid_bfs) == 1`, retry up to `2` fresh independent seeds (`--double-oracle-replenish-retries 2`) and stop immediately upon reaching `2`, preserving candidate blindness and unanimous agreement.
     - **Grok's strict predicate-gated TTSP revision:** skip brute-force oracle generation completely when public examples already fail (go straight to public-failure TTSP), and spend **zero** revision tokens whenever `valid_bfs < 2`.
3. **Track 2 (`Thinking-Anchored QSA LoRA`) & Track 3 (`TTT-Discover`) — Dataset Harvested, Hint-Leak Audited, GPU Scripts Staged:**
   - Diagnosed Campaign #3's `<think>` collapse root cause directly in `run_loop2_absorption_lora.py`: token `0` of every assistant target was literally `</think>` (`THINK_CLOSE`), training Qwen4 to suppress thinking.
   - Harvested `48/48` disjoint non-sealed tasks on Colab L4 (`4.78 CU`), audited and stripped **8** traces that leaked *"the guidance"* inside `<think>`, leaving **`29` 100%-self-contained full-test-verified hard `<think>+code` trajectories (`14` Astra-rescued + `15` self-verified across 20 unique tasks) + `16` variable-budget frozen-base `<think>` replay anchors (`192–7,980` chars)**.
   - Built and verified 128-token chunked-`lm_head` backward GPU harnesses (`run_c4_track2_think_lora.py`, `run_c4_track3_ttt_discover.py`) that cut peak logits VRAM from `~4 GiB` to `~120 MiB`.
   - **Blocker:** Colab Pro+ entered a sustained regional `HTTP 503` capacity outage for all `>=24 GiB` GPUs (`L4`, `A100`, `H100`, `G4`) starting `2026-12-26 03:15 UTC` (while `T4` 15 GiB still allocates in 3s; `qwen4_oq3e` requires `~19.3 GiB` VRAM). Rather than burning idle time or shipping unverified claims, Track 2 & Track 3 are cleanly staged for single-command execution once `L4`/`A100`/`H100` capacity returns (`851.72 CU` ready).

---

## 1. Track 1 — Zero-Frontier Split-Role Double-Oracle TCS + TTSP (`N=60`)

Reused Campaign #3's exact cached Wave-1 sibling pool (`60 × 8 = 480` samples) for strict apples-to-apples comparison. Fixed one `dev_20` harness bug (`max_tokens=2048 < --reasoning-budget 2600` starved code emission on brute-force/hacker calls → switched blind input generator to `enable_thinking=False` and BF/hacker to `max_tokens=4096`), froze the harness on `dev_20`, and executed **once untouched** on `sealed_40`.

### Apples-to-Apples Scoreboard (`N=60`, Zero Frontier Calls)

| Method | `dev_20` (20) | Untouched `sealed_40` (40) | **Combined `N=60`** | Paired W–L vs TTSP | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|
| `B=1` Greedy (Campaign #3) | `3/20 (15.0%)` | `7/40 (17.5%)` | **`10/60 (16.7%)`** | `13–0` | `0.00024` *(compute-confounded)* |
| `B=8` Parallel (Campaign #3) | `6/20 (30.0%)` | `13/40 (32.5%)` | **`19/60 (31.7%)`** | `4–0` | `0.125` *(directional)* |
| `B=12` Blind Control (+4 samples) | `7/20 (35.0%)` | `13/40 (32.5%)` | **`20/60 (33.3%)`** *(oracle `22/60`)* | `4–1` *(sealed `2–0`)* | `0.375` *(sealed `0.500`, inconclusive)* |
| **`B=8 + Double-Oracle TCS + TTSP(4)`** | **`8/20 (40.0%)`** | **`15/40 (37.5%)`** | **`23/60 (38.3%)`** *(oracle `24/60`)* | — | — |

### The 4 Verified Wins Over `B=8` (All 4 Also Failed `B=12` Blind)

| Split | Task ID | Wave-1 Pub Pass | `valid_bfs` | Unanimous Oracle Cases | Recovery Mechanism |
|---|---|---:|---:|---:|---|
| `dev_20` | `lcb_hard_abc397_e` | `0/8` | `0` | `0` | Public-failure-guided TTSP revision (`B8=0, B12=0 → TTSP=1`) |
| `dev_20` | `lcb_hard_abc390_e` | `5/8` | `2` | `11` | Double-oracle rejected buggy lanes `{0, 7}` & reranked to hidden-passing lane `1` |
| `sealed_40` | `lcb_hard_abc393_e` | `0/8` | `0` | `0` | Public-failure-guided TTSP revision (`B8=0, B12=0 → TTSP=1`) |
| `sealed_40` | `lcb_hard_abc391_f` | `1/8` | `2` | `12` | End-to-end double-oracle caught Wave-1 FP → 4-line counterexample → TTSP fixed bug & passed hidden tests |

*(One `B=12`-only win missed by TTSP: `lcb_hard_abc391_g` on `dev_20`.)*

**Untouched `sealed_40` end-to-end counterexample (`lcb_hard_abc391_f`):**
```text
Counterexample input:
1 1
5
7
9

Verified brute-force reference output: '143'
Your candidate output: '0'
```

### Double-Oracle Soundness & Coverage Table (`n=31` Wave-1 Public Passers: `19 TP / 12 FP`)

| `valid_bfs` | Tasks | Wave-1 TP | Wave-1 FP | `double_oracle_cases > 0` | FP Caught / Reranked | TP False Rejections |
|---|---:|---:|---:|---:|---:|---:|
| `0` | `6` | `4` | `2` | `0` | `0/2` | `0/4` |
| `1` *(stranded)* | `11` | `5` | **`6`** | `0` *(gated)* | `0/6` | `0/5` |
| `2` *(active)* | `14` | `10` | `4` | `13` | **`3/4 (75.0%)`** | **`0/10 (0.0%)`** |
| **Total** | **`31`** | **`19`** | **`12`** | **`13`** | **`3/12`** | **`0/19 (0.0%)`** |

- Phase 1A accepted precision rose from **`19/31 (61.3%)`** to **`20/29 (69.0%)`** (`dev_20: 6/7 → 7/7 = 100%`, `sealed_40: 13/24 → 13/22 = 59.1%`), with **`0/19` true-positive false rejections** (exact one-sided 95% upper bound `14.6%` overall, `25.9%` on the `10` `valid_bfs=2` positives).
- Gross Track 1 experiment bill was `10.10 CU` (`195.8 min`, including simultaneous `B=12` blind-control generation and un-gated Phase 1A misses where `valid_bfs < 2`).

### Blind Peer Review Verdicts (Summary)

- **`gpt-6.3-astra`:** *"Promising mechanism demonstration. Insufficient evidence of algorithmic superiority. Strong justification for one targeted engineering upgrade."* Highlighted that `6/12 (50%)` of false positives sit at `valid_bfs=1` and recommended adaptive candidate-blind replenishment (`if len(valid_bfs) == 1: retry up to 2 fresh seeds`).
- **`grok-4.7`:** *"Track 1 does not show that split-role double-oracle TCS + TTSP beats more blind samples. It shows a safe but rare filter, plus a directional +4 that fails its own confirmatory tests."* Recommended strict predicate-gating to eliminate wasted verifier/revision tokens whenever public tests already fail or `valid_bfs < 2`.

---

## 2. M3-Pro Production Upgrade (`tools/exec_certified/adaptive_parallel_solver.py`)

Implemented both peer-reviewed upgrades cleanly in stdlib-only Python inside `adaptive_parallel_solver.py` (opt-in via `--double-oracle` and `--ttsp-revisions 4`, keeping `adaptive_parallel_v1` 100% backward-compatible):

- `build_double_oracle_cases(...)`: Candidate-blind naive reference solver generation at full `max_tokens`, with Astra adaptive replenishment (`--double-oracle-replenish-retries 2`) whenever `len(valid_bfs) == 1`, stopping immediately at `len(valid_bfs) == 2`.
- `filter_by_double_oracle(...)`: Requires unanimous agreement across both independent public-passing reference solvers on every probe; reranks to oracle-passing siblings or extracts the shortest minimal counterexample `(probe, expected, actual)`.
- `_run_ttsp_revisions(...)`: Strictly predicate-gated per Grok's rule—fires ONLY on `public_failure` (skipping BF generation completely!) or `double_oracle_counterexample` (`valid_bfs >= 2` and `oracle_cases > 0`). Zero revision tokens spent when `valid_bfs < 2`.
- **Verification:** `python3 -m unittest discover -s tools/exec_certified -p 'test_*.py' -v` → **49/49 tests OK** (including 4 new tests asserting candidate blindness, replenishment, reranking without TTSP, `valid_bfs < 2` zero-revision gating, and public-failure skip-BF gating).

---

## 3. Staged Track 2 (`Thinking-Anchored QSA LoRA`) & Track 3 (`TTT-Discover`)

### Track 2 — Fixing Campaign #3's `<think>` Collapse & Audited Dataset

- **Root cause found in Campaign #3:** `tools/rsi_structural_dsl/run_loop2_absorption_lora.py` emitted `THINK_CLOSE` (`</think>`) as token `0` of every assistant target and replay anchor after the prompt's `<think>\n`, explicitly training Qwen4 to skip chain-of-thought reasoning.
- **Fix in `run_c4_track2_think_lora.py`:** `encode_thinking_chat_pair` encodes full `<think>...</think> + code`, applies Jupiter think-NLL capping, Astra's independently normalized `0.5*CE_think + 0.5*CE_code + β*ForwardKL(base||student)` + frozen-base `<think>`-span forward KL replay (`lr=3e-5, betas=(0.9, 0.95), r=8, alpha=16`), and 128-token chunked `lm_head` backward (~120 MiB peak logits VRAM).
- **4-arm ablation:** `Frozen Base` vs `Thinking-Anchored QSA LoRA` vs `Unanchored Full-Trajectory SFT (λ=0)` vs `Shuffled-Think Negative Control`, checkpoint-selected on `dev_lockbox_16` and evaluated untouched on `bet4_eval_12` (`cap=1024 & 2048`) + `sealed_40`.
- **Harvested & audited dataset (`c4_think_dataset_clean_2026-12-26.json`, `4.78 CU`):**
  - Strictly disjoint from `dev_lockbox_16`, `sealed_40`, and `bet4_eval_12` (`c4_splits_manifest_2026-12-26.json`).
  - Audited for teacher-hint leakage inside `<think>`: **8** traces referencing *"the guidance"* were caught and removed (`abc390_g ×2, arc193_a, arc195_e, abc398_g ×2, abc388_f, 3762`).
  - Final clean corpus: **`29`** 100%-self-contained full-test-verified hard `<think>+code` trajectories (`14` Astra-rescued + `15` self-verified across `20` unique tasks; median `4,244` think chars) + **`16`** variable-budget frozen-base `<think>` replay anchors (`192–7,980` chars, median `1,420`).

### Track 3 — Zero-Leakage `TTT-Discover` (`run_c4_track3_ttt_discover.py`)

- **3-arm comparison:** `Frozen Best-of-K` vs `Inference-Only Evolutionary Revision` vs `Weight-Update TTT-Discover` (entropic advantage weighting `τ=4.0` + frozen-base KL `0.04`, 128-token chunked RL backward).
- **Zero hidden selection leakage:** Targets strictly `0/8`-public-failing Hard problems (`lcb_hard_3733`, `lcb_hard_abc387_f`, `lcb_hard_3701`, plus `arc190_a`, `abc399_e` on A100/H100) with a held-out public lockbox anti-hack guard.

### Artifacts Staged in `tools/rsi_structural_dsl/`

- `c4_track1_combined_60_summary_2026-12-26.json`
- `c4_splits_manifest_2026-12-26.json`
- `c4_think_dataset_clean_2026-12-26.json`
- `run_c4_track1_ttsp_tcs.py`
- `run_c4_harvest_think_traces.py`
- `run_c4_track2_think_lora.py`
- `run_c4_track3_ttt_discover.py`
