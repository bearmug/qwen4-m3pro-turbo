# Track A: Causal Mechanism of 2-Bit MoE Thinking-Token Bloat on Qwen4-35B-A3B (`2026-12-22`)

**TL;DR (Mechanistic win, deployment negative):**
- **Causal localization (observed):** Higher-precision (`oQ3e`) **prompt prefill alone** — followed by **100% 2-bit (`2.50 bpw`) decode across all 40 layers** (`pulse_prefill_only`) — erased **`92.0%`** of the 2-bit thinking-token bloat on the 8 diagnostic `fast_50` tasks (`5,425 → 1,896` vs `oQ3e` `1,589`) and replicated out-of-sample on 32 completely disjoint unseen tasks, erasing **`93.2%`** of aggregate bloat (`19,379 → 12,070` vs `oQ3e` `11,533`) and returning the median per-task think ratio from **`2.06×` (`84.4%` longer)** back to **`1.00×` (`43.8%` longer)** and solved-only median from `321.0` to `97.5` (vs `oQ3e` `86.0`). Conversely, restoring the first 8 decode tokens after a 2-bit prefill (`pulse_hot_first_8`, `n=8` exploratory) remained heavily bloated (`4,263`, `2.68×`).
- **Architectural state-transplant dissection (`n=8` exploratory, 100% 2-bit decode):** Transplanting only the 10 QSA attention KV caches did nothing (`5,554`, `-3.4%`), whereas transplanting the 30 GDN recurrent states (`3,593`, `+47.8%`), `pos 0` logits (`3,417`, `+52.3%`), or restoring only `L16–L23` during prefill (`2,543`, `+75.1%`) drove large reductions. Non-additive interactions (`qsa+pos0` `+71.8%` vs `gdn+pos0` `+31.7%` with state-mismatch loops) indicate coupled state/trajectory initialization.
- **Deployment negative (observed, Gate Q1/Q2 kill criteria triggered):**
  - Static 20% (`8`-layer, `2.70 bpw`) restoration **failed out-of-sample**: both `restore_mid8` (`21/32`, `16,882` think) and `restore_worst8_router` (`18/32`, `18,848` think, McNemar `p=0.0156` worse vs both `all_q2` and `oQ3e`) scored worse than a matched-byte random 8-layer control (`restore_random8_s0`: `23/32`, `19,717` think) and unmodified `oQ3e_stock` (`25/32`, `11,533` think).
  - Removing prefill bloat (`pulse_prefill_only`) dropped 32-task pass rate from `25/32` (`78.1%`) to `20/32` (`62.5%`; `0–5` vs `all_q2`, exact McNemar `p=0.0625`; `1–6` vs `oQ3e`, `p=0.1250`), leaving `seconds/solved` on L4 unchanged vs `all_q2` (`64.8` vs `64.9`) and worse than `oQ3e_stock` (`58.6`).
- **Compute spent:** `22.01 CU` total on a single Colab NVIDIA L4 (`2.73 CU/hr`; `0` active sessions remaining).

---

## 1. Gate 0 Reproduction + Mechanism Screen (`n=8` diagnostic `fast_50` tasks)

- **40-layer `q2_g64` GPTQ+LSQ+ QAT reproduction:** mean val cos `0.98534` (GPTQ `0.98391`) vs M3 Pro reference `0.98552` and `oQ3e` reference `0.98452`.
- **Triton packed-MoE GEMV speedup on L4:** `101.6×` on 2-bit (`0.111 ms` vs `11.296 ms`), `105.9×` on 3-bit (`0.118 ms` vs `12.497 ms`), `0.3%` relative error vs BF16 reference.
- **Note on `p2_tool_calling_021`:** Re-graded identically with native Qwen4 XML `<function=...>` parser ported from `src/server.mm` (`oQ3e_stock` = `8/8` pass parity with M3 Pro).

| Arm | Pass | Think Tokens | vs `oQ3e` | Total Gen | Wall (s) | s / Solved |
|---|---:|---:|---:|---:|---:|---:|
| `oQ3e_stock` | 8/8 | 1,589 | 1.00× | 2,671 | 617.8 | 77.2 |
| `oQ3e_thinkguard` | 8/8 | 1,450 | 0.91× | 2,523 | 497.9 | 62.2 |
| `all_q2` | 6/8 | 5,425 | 3.41× | 6,365 | 1,199.0 | 199.8 |
| `pulse_prefill_only` | 6/8 | **1,896** | **1.19×** | 3,033 | 231.5 | 38.6 |
| `pulse_hot_first_8` | 7/8 | 4,263 | 2.68× | 5,442 | 340.2 | 48.6 |
| `pulse_clean_prefill_plus_8` | 5/8 | 3,173 | 2.00× | 5,945 | 460.6 | 92.1 |
| `restore_mid8` (`L16–23`) | 6/8 | 2,479 | 1.56× | 3,543 | 359.8 | 60.0 |
| `restore_worst8_cos` | 6/8 | 3,563 | 2.24× | 4,734 | 434.1 | 72.3 |
| `restore_first8` (`L0–7`) | 5/8 | 3,997 | 2.52× | 5,119 | 546.7 | 109.3 |
| `restore_last8` (`L32–39`) | 6/8 | 4,173 | 2.63× | 5,461 | 472.9 | 78.8 |
| `restore_worst8_router` (`L29–36`) | 7/8 | 4,268 | 2.69× | 5,520 | 439.5 | 62.8 |
| `restore_random8_s0` | 6/8 | 3,964 | 2.49× | 5,000 | 458.5 | 76.4 |
| `restore_random8_s1` | 5/8 | 4,173 | 2.63× | 5,334 | 552.4 | 110.5 |
| `q2_tc_bias_p1p5` | 4/8 | 4,939 | 3.11× | 6,379 | 431.1 | 107.8 |
| `q2_tc_bias_p3p0` | 4/8 | 4,522 | 2.85× | 6,008 | 428.8 | 107.2 |
| `q2_thinkguard` | 5/8 | 4,694 | 2.95× | 5,884 | 343.1 | 68.6 |

### Matched-Prefix Teacher-Forced Diagnostics (`oQ3e` vs `all_q2`)
- `</think>` log-odds at **`pos 0`** (purely from prefill) dropped by **`-1.25` to `-4.63` nats** on 6/8 tasks (`-0.38` on 7th; `+1.71` on 1), with `first_disagree_pos = 0` on 6/8 and `2` on 2/8, while overall top-1 agreement on `oQ3e` prefixes remained `79.9%–96.8%`.
- Router top-8 overlap degraded monotonically with depth (`L0=1.000, L1=0.928` → `L29–L36 = 0.610–0.653`).
- GDN recurrent-state relative L2 drift peaked in mid-to-late GDN layers (`L34: 0.505, L24: 0.445, L25: 0.418, L21: 0.417, L20: 0.383`).

---

## 2. Causal Prefill State-Transplant Dissection (`n=8` exploratory, 100% 2-bit decode)

| Transplant Arm | Pass | Think | vs `oQ3e` | Bloat Erased | Total Gen | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `transplant_qsa_only` | 5/8 | 5,554 | 3.50× | -3.4% | 6,462 | 423.1 |
| `transplant_gdn_only` | 6/8 | 3,593 | 2.26× | +47.8% | 4,760 | 303.5 |
| `transplant_pos0_only` | 6/8 | 3,417 | 2.15× | +52.3% | 4,800 | 387.7 |
| `transplant_gdn_plus_pos0` | 4/8 | 4,209 | 2.65× | +31.7% | 7,177 | 418.1 |
| `transplant_qsa_plus_pos0` | 5/8 | 2,672 | 1.68× | +71.8% | 5,414 | 395.5 |
| `transplant_prefill_mid8` | 6/8 | 2,543 | 1.60× | +75.1% | 3,654 | 214.5 |

---

## 3. Disjoint Fresh 32-Task Stratified Screen (`0%` overlap with `fast_50` and `public_unseen_v3`)

8 tasks per category (`code_exec`, `code_trace`, `structured_reasoning`, `tool_calling`) sampled deterministically (`seed=20261221`) from `evals/phase2_release_240.json \ evals/phase2_fast_50.json`.

| Arm | Pass | Len Trunc | Total Think | Med Think | Solved Med | Med Ratio vs `oQ3e` | % Longer | Eff. Routed bpw* | L4 s/Solved | Paired vs `all_q2` (`b–c`, McNemar p) | Paired vs `oQ3e` (`b–c`, McNemar p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `oQ3e_stock` | **25/32** (78.1%) | 2 | 11,533 | 168.5 | 86.0 | 1.00× | 0.0% | 3.50 | **58.6** | `2–2`, p=1.0000 | — |
| `all_q2` | **25/32** (78.1%) | 4 | 19,379 | 380.5 | 321.0 | 2.06× | 84.4% | 2.50 | 64.9 | — | `2–2`, p=1.0000 |
| `pulse_prefill_only` | 20/32 (62.5%) | 2 | **12,070** | **165.5** | **97.5** | **1.00×** | **43.8%** | 2.50* | 64.8 | `0–5`, p=0.0625 | `1–6`, p=0.1250 |
| `restore_mid8` | 21/32 (65.6%) | 3 | 16,882 | 308.5 | 198.0 | 1.75× | 71.9% | 2.70 | 68.8 | `1–5`, p=0.2188 | `1–5`, p=0.2188 |
| `restore_worst8_router` | 18/32 (56.2%) | 4 | 18,848 | 325.5 | 268.5 | 2.06× | 78.1% | 2.70 | 82.3 | `0–7`, **p=0.0156** | `0–7`, **p=0.0156** |
| `restore_random8_s0` | 23/32 (71.9%) | 4 | 19,717 | 457.0 | 363.0 | 1.99× | 87.5% | 2.70 | 64.1 | `1–3`, p=0.6250 | `1–3`, p=0.6250 |

*\*`Eff. Routed bpw` counts packed routed-expert decode weights including BF16 scale+bias metadata (`+0.50 bpw` at `gs=64`). For `pulse_prefill_only`, `2.50 bpw` reflects decode bandwidth only and excludes any dual-weight residency or prefill switching overhead.*

---

## 4. External Peer Review (`gpt-6.3-astra`) & Honest Caveats

- **Astra 6.3 verdict:** **Gate 0 PASS; Gate Q1 (static mixed-precision) KILL; Gate Q2 (dynamic prefill-only precision) Mechanism PASS / Deployment KILL.** Recommend stopping static mixed-precision searches on Qwen4-35B-A3B and pivoting next to Track B (`Ornith-1.5-9B` `<=4 MB` recovery distillation), keeping at most one narrow Qwen4 follow-up in reserve (clean prefill + decode-specific QAT/LoRA).
- **Methodological caveats:**
  1. Only `n=1` random layer-selection seed (`restore_random8_s0`) completed on the 32-task fresh screen (`n=2` on the 8-task screen).
  2. `n=32` is underpowered for small pass-rate deltas: `pulse_prefill_only` vs `all_q2` has `0–5` discordant pairs (exact two-sided McNemar `p=0.0625`, whereas discrete percentile bootstrap CI `[-28.1, -3.1]` excludes `0` due to zero positive flips — rely on the exact McNemar p-value).
  3. `pulse_hot_first_8` and the 6-arm state-transplant dissection are `n=8` exploratory; only `pulse_prefill_only`, `restore_mid8`, `restore_worst8_router`, and `restore_random8_s0` were replicated out-of-sample on the 32 disjoint tasks.
  4. `B=8` Colab L4 wall-clock timings do not directly establish Apple M3 Pro single-stream deployment economics.
  5. While `pulse_prefill_only`'s `-15.6 pp` pass drop suggests `all_q2`'s extra thinking may partly compensate for weaker 2-bit decode, prefill changes the trajectory itself and aggregate length matching alone does not strictly isolate intrinsic decode competence.
