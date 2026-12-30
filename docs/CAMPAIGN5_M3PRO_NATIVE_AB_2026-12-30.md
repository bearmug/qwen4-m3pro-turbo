# Campaign #5 Native Apple9 M3 Pro Continuation (2026-12-30)

**Matched-Hardware Stock vs Swift `Qwen4-35B-A3B-oQ3e-mtp` Audit on Native Metal 4 (`qwen4_engine`), Zero Cloud Spend (`780.84 CU` Preserved)**

---

## Executive Summary & Blind Peer-Review Disposition

- **Blind Dual Peer-Review Verdict (`gpt-6.3-astra` + `grok-4.7`, run independently in parallel):** Unanimous **`ACCEPT WITH CAVEATS`**.
- **Operational Checkpoint Recommendation on Apple M3 Pro (36 GiB):**
  - **Retain `Qwen4-35B-A3B-oQ3e-mtp` (Stock)** as the reference quality default and fallback.
  - **Promote `Swift-Qwen4-35B-A3B-oQ3e-mtp` (Swift) to explicitly labeled recommended M3 Pro fast-default** (not an unqualified quality-superiority claim). Swift cut generated tokens **`-24.97%`** (`p = 0.001935`, Bonferroni-adjusted `p = 0.005805`), per-task wall time **`-27.09%`** (`p = 0.004471`, Bonferroni-adjusted `p = 0.013413`; total stage wall `-26.92%`, `318.7 s -> 232.9 s`), and thinking tokens **`-32.05%`** (`p = 0.03325`, Bonferroni-adjusted `p = 0.09975`), reaching **`324.66` vs `203.30` verified Grill solves/hr (`1.597x`, of which `1.368x` is pure speed even at equal solve counts)**.
  - **Accuracy remains statistically unresolved:** On the 24-task non-LCB Grill, Swift scored **`21/24` (87.5%)** vs Stock **`18/24` (75.0%)** (`+5/-2`, exact two-sided McNemar **`p = 0.453125`**, conditional win CI `29.0%–96.3%`). Compared with Cloud `Tesla T4` Campaign #5D (`c5d_grill_summary_2026-12-29.json`, `Stock 21/24` vs `Swift 21/24`, `+1/-1`, `p = 1.0`, `med_think 331.0 -> 208.0`), Swift replicated identically (`21/24`, `10/12` ISO, `11/12` OOD, `med_think=209.5`) at `13.1x` higher throughput (`324.66` vs `24.83` solves/hr), while Stock dropped `3` solves (`21/24 -> 18/24`) on native Metal 4 `qwen4_engine`. Neither runtime proves a statistically significant accuracy gap on `N = 24` (`~9.8%` prospective power), and the Stock `21/24 -> 18/24` cross-runtime drop remains an active diagnostic target.
  - **Published-artifact quantization caveat (from Campaign #5):** `encoding_qwen4.py` (`65b904c11960`) and `generation_config.json` (`fd7aeda4b1c5`) match identically, while `config.json['quantization']` differs on `326/759` entries (`250` `hyper_connection` tensors at 8-bit in Swift vs 4/5/6-bit in Stock; `69` attention projections higher in Stock vs `5` higher in Swift; `0` MoE differences). This evaluates the two published `oQ3e-mtp` artifacts on identical hardware and runtime flags.
- **Native Metal 4 Sibling Batching (5C):** Both Stock (`122.50 tok/s`, **`3.153x`** vs `B=1`) and Swift (`122.56 tok/s`, **`3.083x`** vs `B=1`) scale identically at `B=8` (`0.049%` difference) with **`+0.00 MiB` observed incremental swap occupancy**.
- **Gated Medium+Hard Ladder (`2K -> 4K -> 8K`):**
  - On `c5_m3pro_medium_8` (`N = 8` never-evaluated LCB v6 Medium tasks; secondary/descriptive due to potential Swift corpus overlap), `4K` (`4096/6144`) was the best observed operating point on both arms (`Stock 0/8 -> 2/8 -> 1/8`; `Swift 3/8 -> 4/8 -> 3/8`). However, an uncapped-task transition audit (triggered by `gpt-6.3-astra`) revealed run-to-run greedy non-determinism on `qwen4_engine` (`Stock 3764` flipped `0 -> 1 -> 0` at `think=189, cap=0`; `Swift 3737` and `3751` flipped `1 -> 0` uncapped from `4K` to `8K`), so `4K` is a provisional sample optimum rather than a proven causal degradation at `8K`.
  - On `c5_m3pro_hard_8` (`N = 8` untouched AtCoder ARC/ABC Hard tasks), both arms hit a **greedy `K=1` scaling plateau** at **`1/8`** (`abc393_d` only; exact 95% binomial CI `0.32%–52.65%`) from `2K` through `8K`, with `75.0%–87.5%` cap saturation at `8K` and solves/hr dropping `-63.3%` (Stock) and `-65.5%` (Swift). Both arms tripped `stop_escalation = True`; **`c5_m3pro_confirm_hard_8_sealed` remains 100% untouched and sealed**.
- **5B Schema-Constrained Boundary Fuzzer:** Replenishment (`retries=2`) lifted unique valid-oracle (`valid_bfs >= 2`) coverage from `1/9 -> 3/9` on Stock and **`2/9 -> 7/9`** on Swift (`100%` probe agreement, `78/78`, conditional on `valid_bfs=2`), with **`0` TP false rejections** (`0/6` Stock, CP 95% UB `39.30%`; `0/10` Swift unique AST TPs, CP 95% UB `25.89%`; `0/13` pooled Swift TPs, UB `20.58%`). Unconditional FP catch remains weak (`0/8` Stock — conditional sensitivity undefined because every Stock FP had `valid_bfs < 2`; `1/5 = 20.0%` Swift, 95% exact CI `0.5%–71.6%`, catching `abc396_e` Hard 2K at `r2`), and `K=1` pools cannot rerank to a sibling. **#1 bottleneck: reliable brute-force oracle generation on FP-prone tasks.**

---

## 1. Hardware, Runtime Parity & Pre-Run Harness Disclosures

- **Hardware:** Apple M3 Pro (Apple9, `36 GiB` unified memory, macOS 26), `0.00 CU` cloud spend.
- **Engine & Identical Launch Flags:** Built `./build/qwen4_engine` (`Release`, AppleClang 21) and launched both arms sequentially with identical flags on `127.0.0.1:8000` (Stock weights deleted after backup to fit 28.76 GiB checkpoints within 47 GiB free disk):
  ```bash
  ./build/qwen4_engine --model <dir> --model-id <id> --serve --host 127.0.0.1 --port 8000 --max-seq 16384 --kv-q8
  ```
  (No `--dflash`, no `--lora`, no `--think-loop-*`, RAM-only prefix cache reset across server restarts.)
- **Checkpoint Parity (Guardrail 1):**
  - `qwen4-stock` (`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`): `config_sha=8bba34b6e1de`, `encoding_sha=65b904c11960`, `generation_config_sha=fd7aeda4b1c5`, `256` experts, `top_k=8`.
  - `qwen4-swift` (`mlx-community/Swift-Qwen4-35B-A3B-oQ3e-mtp`): `config_sha=d0692eae475a`, `encoding_sha=65b904c11960`, `generation_config_sha=fd7aeda4b1c5`, `256` experts, `top_k=8`.
- **Disclosed Harness Repairs over `67cfb29`:**
  1. Fixed 4 runtime bugs in `tools/rsi_structural_dsl/m3pro_http_runner.py` (`G.ISO_TASKS + G.OOD_TASKS`, scalar `bool` `grade_grill_task`, `compute_rollout_telemetry`, `ADV_SYSTEM_PROMPT`).
  2. Passed per-request `max_thinking_tokens=think_cap` and `think_budget_reserve=max(256, max_new-think_cap)` supported natively by `src/server.mm`.
  3. **Swap gate tightening:** Aligned with `qwen4-m3pro-turbo`'s documented `0.00 MiB` incremental swap contract (`swap_delta = max(0, swap_now - swap_baseline) > 0.0`) because pre-existing macOS desktop swap was `1923.12 MiB` (Stock baseline) and `1891.12 MiB` (Swift baseline) with >22 GiB free+inactive RAM. Observed incremental swap occupancy was **`+0.00 MiB`** throughout (`Stock: 1923.12 -> 1891.12 MiB`; `Swift: 1891.12 -> 1883.12 MiB`). Caveat: periodic `vm.swapusage` snapshots verify zero observed incremental swap occupancy, not absence of sub-sample swap-in/out bursts.
  4. **5C native batching API:** Added `--batch-api auto` to `run_c5_campaign.py` so `qwen4_engine`'s single-threaded `accept()` loop exercises true Metal 4 batched decode via OpenAI `"n": B` (`stream=false`). Fixed post-review so non-streaming `n=B` sets `mean_warm_ttft_s: null` (recording `batch_wall_s` explicitly) instead of writing full-batch wall time into `mean_warm_ttft_s`.
  5. **Wilcoxon method note:** `paired_wilcoxon_summary` uses the normal approximation with continuity correction (`p_approx`), which explains why small-N (`N=8`) values such as Hard 4K wall `p=0.0209` are approximate rather than exact discrete signed-rank p-values.

---

## 2. Detailed Experimental Tables

### 2.1 Campaign #5C — Native Metal 4 Sibling Batching (`n=1,2,4,8`, `max_tokens=512`, `temp=0.6`)

| Width `B` | Total Tokens | Stock `agg tok/s` (`speedup`) | Stock `batch_wall_s` | Swift `agg tok/s` (`speedup`) | Swift `batch_wall_s` | Incremental Swap (`dSwap`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `512` | `38.85` (`1.000x`) | `13.180 s` | `39.75` (`1.000x`) | `12.881 s` | `+0.00 MiB` (both) |
| `2` | `1024` | `53.36` (`1.373x`) | `19.192 s` | `52.78` (`1.328x`) | `19.402 s` | `+0.00 MiB` (both) |
| `4` | `2048` | `85.77` (`2.208x`) | `23.879 s` | `87.41` (`2.199x`) | `23.430 s` | `+0.00 MiB` (both) |
| `8` | `4096` | **`122.50` (`3.153x`)** | `33.437 s` | **`122.56` (`3.083x`)** | `33.420 s` | **`+0.00 MiB`** (both) |

### 2.2 Primary Endpoint — 24-Task Non-LCB ISO+OOD Overfit Grill (`think_cap=2048, max_new=4096`, Paired Greedy)
*(Non-LCB, lower contamination risk, training overlap unverified. Contingency table: both pass = `16`, Swift only = `5`, Stock only = `2`, both fail = `1`.)*

| Metric | Stock (`qwen4-stock`) | Swift (`qwen4-swift`) | Paired Comparison (Swift vs Stock) |
| --- | ---: | ---: | --- |
| **Total Pass** | `18/24` (`75.0%`) | **`21/24` (`87.5%`)** | `+5/-2` (+3 net), exact McNemar `p = 0.453125` |
| **ISO Pass (`6` pairs)** | `8/12` (`3/6` consistent, `iso3_twin=PASS`) | `10/12` (`4/6` consistent, `iso3_twin=PASS`) | `+3/-1`, exact McNemar `p = 0.625` |
| **OOD Pass (`math/logic/eng`)** | `10/12` (`4/4, 4/4, 2/4`) | `11/12` (`4/4, 4/4, 3/4`) | `+2/-1`, exact McNemar `p = 1.0` |
| **Hit Cap** | `0/24` (`0.0%`) | `0/24` (`0.0%`) | Uncapped (`0%`) |
| **Think Tokens (mean / med)** | `390.9 / 319.5` | `265.6 / 209.5` | `-32.05%` mean, Wilcoxon `p_approx = 0.03325` (`p_bonf = 0.09975`) |
| **Generated Tokens (mean / med)** | `823.0 / 673.5` | `617.5 / 500.0` | **`-24.97%` mean**, Wilcoxon `p_approx = 0.001935` (`p_bonf = 0.005805`) |
| **Per-Request Wall (mean / med)** | `13.24 s / 10.29 s` | `9.65 s / 8.63 s` | **`-27.09%` mean**, Wilcoxon `p_approx = 0.004471` (`p_bonf = 0.013413`) |
| **Full-Stage Wall (incl. grading)** | `318.7 s` (`13.28 s/task`) | `232.9 s` (`9.70 s/task`) | `-26.92%` total wall (`1.368x` speed ratio) |
| **Decode Tok/s / Solves per Hr** | `61.97 tok/s` / `203.30 /hr` | `63.64 tok/s` / **`324.66 /hr`** | **`1.597x` solves/hr** (`+0.00 MiB` incremental swap) |

- **Discordant tasks:** Swift wins `iso3_orig_next_greater_dist`, `iso5_twin_concert_hall`, `iso6_twin_drone_turbo_boost`, `ood_eng_1_lru_cache`, `ood_eng_4_topo_sort_lex`; Stock wins `iso6_orig_dijkstra_one_coupon`, `ood_eng_3_rpn_eval`.
- **Cross-runtime discrepancy vs Cloud `Tesla T4` Campaign #5D (`c5d_grill_summary_2026-12-29.json`):** Cloud T4 PyTorch dequantized `oQ3e` scored `21/24` Stock (`10/12` ISO, `11/12` OOD, `18.91 solves/hr`) vs `21/24` Swift (`10/12` ISO, `11/12` OOD, `24.83 solves/hr`; `+1/-1`, `p = 1.0`, think `-37.23%`, `p = 0.0106`). Native M3 Pro `qwen4_engine` (`--kv-q8`, MTP speculative decode) replicated Swift identically (`21/24`, `med_think 209.5` vs `208.0`, `13.1x` faster) while Stock dropped `3` solves (`21/24 -> 18/24`, `8/12` ISO, `10/12` OOD), requiring a paired Stock first-divergence replay (toggling `--kv-q8` and MTP) before attributing the `+3` gap to checkpoint quality. *(Erratum disclosed: the blind peer-review brief misquoted Dec 29's cloud baseline as A100 `22/24` vs `20/24` instead of the verified T4 `21/24` vs `21/24` tie; the operational disposition and prescribed first-divergence + powered non-LCB diagnostics remain unchanged and are strengthened by Swift's exact `21/24` cross-runtime replication.)*

### 2.3 Secondary Endpoint — Gated `2K -> 4K -> 8K` LCB v6 Medium+Hard Ladder (`splits_sha256=8d6bb6eaf8cb726c`, `K=1` Greedy)
*(Secondary/descriptive: LCB v6 dates may overlap Swift's distillation corpus.)*

| Stratum / Stage | Stock `S` (`pub`/`fp`) | Stock `hit_cap` / `solves/hr` | Swift `S` (`pub`/`fp`) | Swift `hit_cap` / `solves/hr` | Paired Swift vs Stock (`McNemar p`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Medium `2K`** (`2048/4096`) | `0/8` (`0`/`0`) | `62.5%` / `0.00 /hr` | `3/8` (`3`/`0`) | `37.5%` / `38.79 /hr` | `+3/-0` (`p=0.25`), think `-6.2%` (`p=0.79`) |
| **Medium `4K`** (`4096/6144`) | **`2/8`** (`3`/`1`) | `50.0%` / `15.19 /hr` | **`4/8`** (`4`/`0`) | `12.5%` / `46.31 /hr` | `+3/-1` (`p=0.625`), think `-43.0%` (`p=0.108`) |
| **Medium `8K`** (`8192/10240`) | `1/8` (`3`/`2`) | `25.0%` / `6.13 /hr` | `3/8` (`3`/`0`) | `12.5%` / `27.39 /hr` | `+3/-1` (`p=0.625`), think `-34.4%` (`p=0.55`) |
| **Hard `2K`** (`2048/4096`) | `1/8` (`3`/`2`) | `87.5%` / `8.07 /hr` | `1/8` (`3`/`2`) | `87.5%` / `8.70 /hr` | `+0/-0` (`p=1.0`), wall `-7.3%` (`p=0.23`) |
| **Hard `4K`** (`4096/6144`) | `1/8` (`2`/`1`) | `87.5%` / `4.83 /hr` | `1/8` (`3`/`2`) | `87.5%` / `5.69 /hr` | `+0/-0` (`p=1.0`), wall `-15.1%` (`p_approx=0.021`) |
| **Hard `8K`** (`8192/10240`) | `1/8` (`3`/`2`) | `87.5%` / `2.96 /hr` | `1/8` (`2`/`1`) | `75.0%` / `3.00 /hr` | `+0/-0` (`p=1.0`), wall `-1.3%` (`p=0.83`) |

- **Medium uncapped flip audit (Astra check):** Three uncapped Medium items flipped across repeated greedy stages on `qwen4_engine`: `Stock 3764` (`0 -> 1 -> 0` at `think=189, cap=0`), `Swift 3737` (`cap=0` at `4K` `think=3653` PASS -> `8K` `think=3380` FAIL), and `Swift 3751` (`cap=0` at `4K` `think=835` PASS -> `8K` `think=1548` FAIL). This demonstrates run-to-run greedy numerical sensitivity (Metal FP reduction / MTP verify / prefix-cache reuse) and confirms the `4K -> 8K` `-1` task dip cannot be attributed purely to wider think caps.
- **Hard gate:** Both arms hit `stop_escalation = True` (`net_gain_vs_2k = 0`, `ready_for_confirm_sealed = False`); `c5_m3pro_confirm_hard_8_sealed` remains **sealed and untouched**.

### 2.4 Campaign #5B — Schema-Constrained Boundary Differential Fuzzer (`functional_fuzzer.py`, `retries=0` vs `retries=2`)

| Arm | Unique Pub Tasks | Unique `valid_bfs>=2` (`r0 -> r2`) | Pooled `valid_bfs>=2` (`r0 -> r2`) | Unconditional FP Catch (`r0 -> r2`) | Conditional FP Catch (`valid_bfs=2`) | TP False Rej (Pooled / Unique AST) | CP 95% One-Sided UB (Pooled / Unique AST) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock** | `9` | `1/9 -> 3/9` | `1/14 (7.1%) -> 5/14 (35.7%)` | `0/8 -> 0/8` (`0.0%`) | Undefined (`0/0` eligible) | `0/6` / `0/6` | `39.30%` / `39.30%` |
| **Swift** | `9` | **`2/9 -> 7/9`** | `4/18 (22.2%) -> 15/18 (83.3%)` | `0/5 -> 1/5` (`20.0%`, CI `0.5–71.6%`) | `1/2` (`abc396_e` 2K caught; 4K missed) | `0/13` / `0/10` | `20.58%` / `25.89%` |

- Across all `7` valid-oracle Swift tasks, `78/78` probes agreed (`100%` conditional agreement, which proves oracle consistency, not absolute oracle ground truth). `K=1` pools cannot rerank rejected FPs to a backup sibling (`S_before == S_after`).

---

## 3. Blind Dual Peer-Review Synthesis (`gpt-6.3-astra` + `grok-4.7`)

1. **`gpt-6.3-astra` (`ACCEPT WITH CAVEATS`):** Verified McNemar `p=0.453125`, Clopper-Pearson bounds, and solves/hr decomposition (`21/18 * 318.7/232.9 = 1.5965x`; `1.368x` pure speed). Recommended promoting Swift to **M3 Pro fast-default** while retaining Stock as reference/fallback. Flagged `9.8%` prospective power on `N=24` Grill, cross-runtime Stock drop, `mean_warm_ttft_s` mislabeling (fixed in this PR), `p_approx` Wilcoxon note on `N=8`, and `vm.swapusage` occupancy vs burst-activity distinction. Prescribed: (a) paired Stock first-divergence replay across runtimes (toggling MTP and `--kv-q8`), and (b) **Campaign #6A**: `N=336` fresh independent non-LCB task families on M3 Pro (`0 CU`, `~2h 9m` generation, `91.0%` McNemar power at `+10 pp` / `30%` discordance) before any unrestricted default promotion.
2. **`grok-4.7` (`ACCEPT WITH CAVEATS`):** Independently reached the same operational split (**Stock as sole quality default; Swift as explicitly labeled fast-default**). Highlighted small-sample noise (`7` discordant Grill pairs), unresolved cross-runtime Stock drop on Metal 4, LCB contamination caveat, and 5B oracle generation as the #1 bottleneck. Prescribed a **paired 2x2 checkpoint-by-runtime Grill replay** (exact prompts, greedy, traces saved) as the highest-ROI diagnostic before expanding the non-LCB paired benchmark.

---

## 4. Machine-Verifiable Artifacts

- Unified A/B JSON ledger: `tools/rsi_structural_dsl/c5_m3pro_native_summary_2026-12-30.json`
- Ladder manifest: `tools/rsi_structural_dsl/c5_m3pro_ladder_manifest_2026-12-30.json` (`splits_sha256=8d6bb6eaf8cb726c`)
- Patched runner & tests: `tools/rsi_structural_dsl/m3pro_http_runner.py`, `tools/rsi_structural_dsl/run_c5_campaign.py`, `tools/rsi_structural_dsl/test_c5_campaign.py`, `tools/run_m3pro_c5.sh`
