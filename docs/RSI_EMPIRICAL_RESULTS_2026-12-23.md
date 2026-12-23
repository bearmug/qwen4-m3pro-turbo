# Recursive Self-Improvement (RSI) Empirical Results — Qwen4-35B-A3B (2026-12-23)

> **Total Colab spend:** `10.38 CU` on `T4 --high-mem` (`931.68 CU` remaining, `0` active sessions).
> **Peer-reviewed by:** `gpt-6.3-astra` (pre-registration + post-experiment critique).
> **Core finding:** Real **recursive artifact improvement** (`2.60×` production C++20 GDN replay kernel + `1.106×` T4 Triton launch-config discovery vs flat control) — **zero demonstrated recursive general-capability improvement** yet.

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

## 2. Loop 1-GPU — Triton 3-Bit Packed MoE Kernel RSI on Tesla T4 (**Publish, Conditionally Ship**)

- **Target:** Fused Triton 3-bit (`gs=64`) packed MoE matvec kernel (`triton 3.8.0`, FP16 scales/activations + FP32 accumulation on NVIDIA Tesla T4 `sm_75`, L2-flushed interleaved CUDA-event oracle across `B=1, 4, 8` Qwen4 `gate 512×2048` and `down 2048×512` shapes + unseen parity shapes).
- **Protocol:** Pure `Qwen4-35B-A3B`, `3 rounds × 4 candidates = 12` evals per arm (`max_tokens=4096`), matched-compute Flat-Restart Control + strictly separated 1-shot Astra escape + Independent Confirmation Gate.

| Arm | Confirm Composite Speedup | 95% Timing CI | `max_abs_err` | Valid-Kernel Yield | Gate (`512×2048`) Speedup (`B=1/4/8`) | Down (`2048×512`) Speedup (`B=1/4/8`) |
| --- | --- | --- | --- | --- | --- | --- |
| **Arm R** (Recursive + Feedback, pure Qwen4) | **`1.1063×`** (`0.3195 → 0.2889 ms`) | **`[1.0960×, 1.1128×]`** | `6e-6` (`rel=0.0`) | `3/12` (`25.0%`; `2/12` > base) | **`1.124×` / `1.170×` / `1.191×`** | `0.968×` / `0.999×` / `1.001×` |
| **Arm F** (Matched Flat Restarts, pure Qwen4) | `1.0017×` (`0.2943 → 0.2938 ms`) | `[1.0001×, 1.0043×]` | `6e-6` (`rel=0.0`) | `1/12` (`8.3%`; `0` promoted) | `1.002×` / `1.006×` / `1.001×` | `1.001×` / `1.001×` / `1.000×` |
| **Arm R+A** (+1-shot `gpt-6.3-astra` diagnosis) | `1.1061×` (`0.3210 → 0.2902 ms`) | `[1.1023×, 1.1099×]` | `6e-6` (`rel=0.0`) | — | `1.127×` / `1.155×` / `1.206×` | `1.003×` / `1.000×` / `0.998×` |

- **Preregistered Verdict:** `RECURSIVE_WIN` (`recursive_advantage_ratio = 1.1044`, non-overlapping timing CIs, `3×` valid-kernel yield).
- **Honest Mechanism & Caveats (per `gpt-6.3-astra` peer review):**
  1. Inspecting winning candidate `R2_c1` shows Qwen4 discovered a **T4-specific launch-parameter optimization** (`num_warps = 2` instead of `4` when `N < 1024`, i.e., `BLOCK_N = 16` on `gate`/`up` projections), NOT an algorithmic expert-grouped batching or vectorized `uint32` rewrite (radical rewrites crashed Triton's `tl.arange` power-of-2 and `constexpr` constraints, and Arm F repeatedly hit those same compiler errors in `F4/F6/F7/F9/F12` without feedback).
  2. Timing CIs measure hardware timing variance, **not** multi-seed search reproducibility; this run bundles code inheritance with compiler-error feedback, and a conventional `num_warps` autotuner is the missing baseline (so we do **not** claim production promotion into `tools/pareto_2bit_mech/triton_moe.py` on L4/A100 without re-benchmarking there).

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

All four high-VRAM Colab GPU tiers returned `HTTP 503` / timeout throughout `2026-12-23 08:00–13:22 UTC`, blocking full-trunk `oQ3e` BF16 execution (`~22–28 GiB` peak). Both remaining scripts and the zero-leakage dataset are tested and ready to run in one shot when `L4`/`A100` returns:

1. **Exp 2 live 40-layer KL screen (`XShare` / `SERE` on stock `oQ3e`):** `tools/gdn_replay/colab_replay_screen.py --only-exp2` (~9 min, `~0.6 CU`).
2. **Loop 2 QSA-only Q/V rank-4 LoRA absorption pilot (`0.1×KL` anchor, GDN & MoE 100% frozen):** zero-leakage dataset verified at `rescues=8` (7 Track A wins + 1 verified AZR trace), `replays=8`, `holdout=12`, `regression=6`.

---

## 5. Next Highest-Leverage Step (`gpt-6.3-astra` Recommendation)

1. **Replicate Loop 1-GPU across `>=10` independent search seeds** with 4 matched-budget arms: (1) Flat restarts, (2) Flat restarts + diagnostic feedback, (3) Recursive inheritance + feedback, (4) Conventional launch-parameter autotuner — resolving whether recursion adds causal value beyond error-feedback + autotuning before investing heavily in LoRA.
2. **On M3 Pro (Monday evening):** Benchmark promoted [`src/prefix_replay.h`](../src/prefix_replay.h) end-to-end inside an equal-memory-budget `FrontierReplay` vs `RadixPrefixCache` crossover test (`>=20%` median TTFT reduction gate, `0` greedy divergence).
