# Recursive Self-Improvement (RSI) Empirical Results — Qwen4-35B-A3B (2026-12-23)

> **Total Colab spend:** `16.62 CU` across two `T4 --high-mem` passes (`10.38 CU` initial + `6.24 CU` 4-arm multi-seed ablation; `925.44 CU` remaining, `0` active sessions).
> **Peer-reviewed by:** `gpt-6.3-astra` (pre-registration + post-experiment critique + 4-arm ablation review).
> **Core finding:** Real **one-shot LLM-assisted kernel optimization** (`2.60×` production C++20 GDN replay kernel + `1.125–1.134×` T4 Triton architectural wins beating a 18-config autotuner's `1.097×`), but **single-seed GPU `RECURSIVE_WIN` is RETRACTED after 4-arm multi-seed replication** (`R+FB` vs `F` = `1W/1L/2T` across 4 seeds; `95.1%` unrestricted Triton compile/parity failure rate). Zero demonstrated compounding RSI yet.

---

## 1. Loop 1-CPU — C++20 `src/prefix_replay.h` Kernel RSI (**Shipped**)

- **Target:** `qwen4::replay_gdn_state_exact_fp32` in [`src/prefix_replay.h`](../src/prefix_replay.h) (exact state-only GDN recurrent replay for `FrontierReplay`, portable directly to Apple M3 Pro).
- **Protocol:** Pure `Qwen4-35B-A3B-UD-Q3_K_XL` (`llama-server b13603`, `--reasoning-budget 1024`), `4 rounds × 4 candidates = 16` evals per arm, isolated `g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror` oracle, unseen held-out confirmation gate (`T=192`, 6 shapes, 20 interleaved A/B pairs).

| Arm | Confirm Speedup | 95% Timing CI | `worst_rel_err` | Valid-Kernel Yield | Dev Trajectory |
| --- | --- | --- | --- | --- | --- |
| **Arm R** (Recursive Inheritance, pure Qwen4) | **`2.691×`** (`51.32 → 19.07 ms`) | `[2.617×, 2.789×]` | `1.36e-7` | `5/16` (`31.3%`) | `1.00× → 1.307× (R1) → 1.957× (R2)` |
| **Arm F** (Matched Flat Restarts, pure Qwen4) | **`2.619×`** (`53.25 → 20.33 ms`) | `[2.535×, 2.752×]` | `1.32e-7` | `1/16` (`6.3%`, `F6`) | — |
| **Arm R+A** (+1-shot `gpt-6.3-astra` diagnosis) | `2.615×` (`51.32 → 19.63 ms`) | `[2.506×, 2.753×]` | `1.36e-7` | — | Did not beat Arm R |
| **Production Promoted** (`src/prefix_replay.h` + `DV > 128` fallback + `__restrict__`) | **`2.598×`** (`52.49 → 20.20 ms`) | `[2.511×, 2.715×]` | `1.36e-7` | `test_prefix_replay PASS` (`DV=16, 128, 192`) | Verified under `-Werror` |

- **Preregistered Verdict:** `OPTIMIZATION_WIN_NO_RECURSIVE_EDGE` (`recursive_advantage_ratio = 1.0276`, overlapping timing CIs).
- **What Qwen4 invented solo:** Head-outer loop keeping `S[h]` (`64 KiB` per head) hot in L1/L2 across tokens + fused decay/matvec (`2R+1W` vs `2R+2W`) + `alignas(64)` stack scratch.
- **Disclosures (per `gpt-6.3-astra` peer review):**
  1. Human production hardening added a safe `std::vector<float>` heap fallback for `DV > 128` (preventing stack buffer overflow on non-Qwen4 dims). Initially, introducing the conditional heap pointer caused GCC to lose aliasing proof and drop speedup from `2.69×` to `2.084×`; isolating the inner loop in `detail::replay_gdn_state_exact_fp32_impl` with `__restrict__` pointers restored **`2.598×`** (`[2.511×, 2.715×]`). Callers must honor the documented non-aliasing precondition on `S, k, v, beta, glog`.
  2. The `5×` valid-kernel yield advantage (`31.3%` vs `6.3%`) is promising but statistically underpowered on a single search seed.

---

## 2. Loop 1-GPU — Triton 3-Bit Packed MoE Kernel RSI on Tesla T4 (**Single-Seed `RECURSIVE_WIN` RETRACTED After 4-Arm Replication**)

### 2.1 Initial Single-Seed Pass (12 evals/arm)
- **Target:** Fused Triton 3-bit (`gs=64`) packed MoE matvec kernel (`triton 3.8.0`, FP16 scales/activations + FP32 accumulation on NVIDIA Tesla T4 `sm_75`, L2-flushed interleaved CUDA-event oracle across `B=1, 4, 8` Qwen4 `gate 512×2048` and `down 2048×512` shapes + unseen parity shapes).
- On the first seed (`3 rounds × 4 = 12` evals/arm), **Arm R** hit **`1.1063×`** (`[1.0960×, 1.1128×]`, `3/12` valid, via `num_warps=2` on `N < 1024`) vs **Arm F** `1.0017×` (`1/12` valid, `0` promoted) and **Arm R+A** `1.1061×`. Because timing CIs do not measure search-seed reproducibility and lacked a conventional autotuner + feedback-only control, `gpt-6.3-astra` required a 4-arm multi-seed replication.

### 2.2 Follow-Up 4-Arm Multi-Seed Ablation (`6.24 CU`, 99 GPU Triton Evals) — **Retraction**
- **Protocol:** `3` fresh independent seeds × `3` matched-budget LLM arms (`3 rounds × 3 = 9` evals/arm/seed = `81` LLM evals) + **Arm 4 Conventional Launch-Parameter Autotuner** (`18` configs: `BLOCK_N ∈ {16, 32, 64} × num_warps ∈ {2, 4, 8} × num_stages ∈ {1, 2}`, `0` LLM calls, ~2.5 min). Every seed winner confirmed on unseen shapes/seeds.

| Arm | Confirm Mean (Median) | Per-Seed Confirm (`S0 / S1 / S2`) | Valid Yield | Promoted (`>=1.02×`) | Key Mechanism |
| --- | --- | --- | --- | --- | --- |
| **Arm 4: Conventional Autotuner** (`0` LLM calls, 18 configs) | **`1.0969×`** (`[1.0952×, 1.0986×]`) | Deterministic (`dev` max `1.111×` at `(32,4,2)`) | `18/18` (`100%`) | Yes | Per-regime `(64,2,1)` / `(32,2,1)`; `BN=64` regressed `B1_gate` to `0.742×` while lifting `B8_gate` to `1.213×` |
| **Arm 1: `F` (Flat Restarts)** | `1.0329×` (`1.000×`) | `1.099×` / `1.000×` / `1.000×` | `1/27` (`3.7%`) | `1/3` | Seed 0 reversed the earlier single-seed win |
| **Arm 2: `F+FB` (Flat + Feedback, zero inheritance)** | **`1.0861×` (`1.1249×`)** | `0.999×` / **`1.125×`** / **`1.134×`** | `2/27` (`7.4%`) | `2/3` | **Both wins occurred in Round 1** (one-shot discovery beating Autotuner!): `S1` invented adaptive `SPLIT_K=2 + tl.atomic_add` (no `B1` regression!); `S2` invented 1D grid + `BLOCK_N=64/32` + `num_stages=3` |
| **Arm 3: `R+FB` (Recursive Inheritance + Feedback)** | `0.9992×` (`0.999×`) | `0.999×` / `1.000×` / `0.999×` | `1/27` (`3.7%`) | **`0/3`** | Single valid hit `s2_RFB_r3_c3 = 1.008×` (below `1.02×` gate) |

- **Statistical Tests & Peer-Review Verdict (`gpt-6.3-astra`):**
  1. **`RECURSIVE_WIN` RETRACTED:** Across all 4 seeds (initial + 3 ablation seeds), `R+FB` vs `F` is **`1W / 1L / 2T`**. In the 3-seed ablation: `R+FB` vs `F` = `0W/1L/2T` (`p=1.0`), `F+FB` vs `F` = `2W/1L/0T` (`p=1.0`), `R+FB` vs `F+FB` = `0W/2L/1T` (`p=0.5`); valid-yield Fisher exact `p=1.0` across all pairs.
  2. **Real Bottleneck Exposed — Executable Candidate Validity:** **`95.1%` (`77/81`) of unrestricted Triton LLM evaluations produced no valid candidate** (`4/81 = 4.9%` valid overall). Pure Qwen4 shows genuine architectural creativity (`1.125×` Split-K and `1.134×` 3-stage 1D grid both beat the 18-config autotuner's `1.097×`), but catastrophically unreliable unrestricted Triton implementation starves recursion of viable parents to mutate.

---

## 3. Loop 3 — AZR Self-Play + Independent Brute-Force Oracle (**Negative Result**)

- **Proposal Verification (`14` proposals under independent `brute_solve` anti-shared-bug sandbox):**
  - **`1 / 14` (`7.1%`)** passed verification and Goldilocks filtering (`cyclic_necklace_dp`, screen `1/4`, unbiased fresh resample `1/4`).
  - **`5 / 14` (`35.7%`)** had **silently wrong reference answers (`ref != brute`)** caught ONLY by the independent brute-force oracle — proving naive one-shot AZR self-play contaminates its own training set without an independent verifier.
  - **`7 / 14` (`50.0%`)** crashed in reference/generator; **`1 / 14` (`7.1%`)** failed small-case coverage (`<16`).
- **External Unseen Transfer A/B/C (`12` unseen `lcb_hard_functional` tasks, single-shot):**
  - *Disclosed harness correction:* The initial run (`0/12` across all arms) was invalidated after post-hoc inspection caught that `eval_external_lcb_arm` omitted `PROBLEM.md` and `evolved_playbook.md` was truncated at `153` chars.
  - *Corrected run (full `PROBLEM.md` + `1,628`-char re-distilled playbook):* **Base `2/12`** (`lcb_hard_3692`, `lcb_hard_3744`), **Self-Evolved AZR Playbook `1/12`** (`0` wins / `1` loss, McNemar `p = 1.0`), **Static Control Playbook `1/12`**. Neither improvement nor significant degradation is established; one verified synthetic task provides weak grounds for zero-weight prompt transfer.

---

## 4. Queued `oQ3e` GPU Runs (Blocked by Colab `L4/A100/G4/H100` HTTP 503 Outage)

All four high-VRAM Colab GPU tiers returned `HTTP 503` / timeout throughout `2026-12-23 08:00–18:47 UTC`, blocking full-trunk `oQ3e` BF16 execution (`~22–28 GiB` peak). Both remaining scripts and the zero-leakage dataset are tested and ready to run in one shot when `L4`/`A100` returns:

1. **Exp 2 live 40-layer KL screen (`XShare` / `SERE` on stock `oQ3e`):** `tools/gdn_replay/colab_replay_screen.py --only-exp2` (~9 min, `~0.6 CU`).
2. **Loop 2 QSA-only Q/V rank-4 LoRA absorption pilot (`0.1×KL` anchor, GDN & MoE 100% frozen):** zero-leakage dataset verified at `rescues=8` (7 Track A wins + 1 verified AZR trace), `replays=8`, `holdout=12`, `regression=6`.

---

## 5. Next Highest-Leverage Steps (`gpt-6.3-astra` Recommendation)

1. **Autotuner-backed, correctness-preserving kernel templates (before re-testing GPU recursion):** Replace unrestricted Triton codegen with constrained structural transforms on verified templates (Qwen4 selects structural changes like Split-K, grid decomposition, and adaptive dispatch; conventional autotuner sweeps `BLOCK_N`/`num_warps`/`num_stages`; deterministic pre-checks enforce a provisional **`>=50%` valid-yield target** before comparing `F` vs `F+FB` vs `R+FB`).
2. **Once Colab `L4`/`A100` recovers:** Run queued `oQ3e` Exp 2 KL screen and Loop 2 QSA-only LoRA pilot.
3. **On M3 Pro (Monday evening):** Benchmark promoted [`src/prefix_replay.h`](../src/prefix_replay.h) (`2.60×`) end-to-end inside an equal-memory-budget `FrontierReplay` vs `RadixPrefixCache` crossover test (`>=20%` median TTFT reduction gate, `0` greedy divergence).
