---
name: qwen4-research-orchestrator
description: End-to-end research orchestration methodology for Qwen4-35B-A3B across Apple M3 Pro (36 GiB) and Colab Pro+ (A100/L4/T4), integrating OpenAI (gpt-6.3-astra / gpt-6-luna), xAI (grok-4.7 / grok-4.7-build-fast), anti-benchmaxing controls, and Obsidian vault sync. Use whenever designing, executing, peer-reviewing, or publishing Qwen4 model/runtime/inference experiments.
---

# Qwen4 Research Orchestrator

Methodology and non-negotiable engineering guardrails synthesized from Campaigns #1–#5 for advancing local `Qwen4-35B-A3B` intelligence and throughput across **Apple M3 Pro (36 GiB, Apple9)** and **Google Colab Pro+**.

## 1. Multi-Model Routing Policy (OAI + xAI + Local)

Never burn frontier tokens on mechanical work, and never ship a major research claim without blind dual adversarial review.

| Role | Primary Model | CLI Invocation Pattern |
|---|---|---|
| Architecture design, experimental audit, blind peer review #1 | **`gpt-6.3-astra`** | `codex exec -m gpt-6.3-astra --skip-git-repo-check -o /tmp/out.md "<prompt>" < /dev/null` |
| Blind peer review #2, contamination/signal audit, contrarian check | **`grok-4.7`** | `grok -p "Do NOT call any tools or run shell commands. Answer directly in a single complete markdown response.\n\n<prompt>" --disable-web-search --no-memory --no-subagents --max-turns 2 --output-format plain < /dev/null > /tmp/out.md` |
| Mechanical sweeps, bulk parsing, draft summaries, cheap triage | **`gpt-6-luna`** or **`grok-4.7-build-fast`** | `codex exec -m gpt-6-luna ... < /dev/null` / `grok -m grok-4.7-build-fast -p "..." --disable-web-search --no-memory --no-subagents --max-turns 2 --output-format plain < /dev/null` |

**CLI Pitfalls to Avoid:**
- Always append `< /dev/null` to `codex exec` and `grok -p` so stdin never hangs.
- Never combine `grok -p` with `--prompt-file` (rejected by CLI); interpolate or wrap the brief inline.
- Ignore `grok models` printing `"You are not authenticated"` when `~/.grok/auth.json` OAuth is valid — test with a 1-line `grok -p` smoke call.
- Run `gpt-6.3-astra` and `grok-4.7` **blind to each other** (independent prompts in parallel) before synthesizing verdicts.

## 2. Three Non-Negotiable Scientific Guardrails

### Guardrail 1 — Immutable Hashed Manifest & One-Factor Parity
Before launching any GPU or M3 Pro sweep:
1. Pin exact repo IDs, HuggingFace commit SHAs, quantization metadata (`config.json`), tokenizer/chat template SHA (`encoding_qwen4.py`, `generation_config.json`), prompt text, sampling params (`temperature`, `top_p`, `top_k`, paired `seeds`), and token budgets (`think_cap`, `max_new`).
2. Fail closed if any comparator differs on template, quantization format, or sampling unless that difference is the explicit single factor under test.
3. Prefer sequential gated screens over factorial matrices. Define written kill switches *before* running (e.g., `<think>` collapse in first 8 tasks, `>= 3` net Grill losses, or `hit_cap >= 10%`).

### Guardrail 2 — Blind Evaluation Firewall & Grill-Outranks-LCB Rule
1. **Zero hidden-test leakage:** Never expose hidden tests during generation, verification, verifier tuning, or selection. Candidate-blind double-oracle synthesis must never see candidate code.
2. **Grill outranks LCB:** External checkpoints (e.g., `Swift-Qwen4-35B-A3B`) may overlap public LiveCodeBench dates. Treat our independently authored non-LCB **24-task ISO+OOD Overfit Grill** (`tools/rsi_structural_dsl/run_c4_overfit_grill.py`, including `iso3_twin` contract twists and Math/Logic/Engineering OOD) as the primary contamination-free endpoint; treat LCB splits with unknown cutoff overlap as secondary/descriptive.
3. **Budget-censored honesty:** Always log per-rollout `think_tokens`, `code_tokens`, `hit_cap`, `executable_complete`, `G` (oracle pass@K), `S` (selected pass@K), and `E = G - S` (recoverable verifier gap). If `hit_cap >= 10%`, label results **budget-limited**.
4. **Statistical honesty:** Use **exact two-sided McNemar** for paired binary accuracy and **paired Wilcoxon signed-rank** for token counts. Never quote Wald CIs on small counts. Report Clopper-Pearson one-sided 95% upper bounds for false-rejection rates (`0/10` permits `<= 25.9%`).
5. **Weight-training re-entry gate:** Do NOT run small-N LoRA or `TTT-Discover` at low `think_cap`. Re-open weight training ONLY with `200–500` cap-not-hit hidden-verified tasks (targeting MoE/MLP + KL-anchored attention, never QSA Q/V-only) and require beating **all three**: frozen base, `shuffled_think_negctrl`, and a matched-norm noise control, reporting `train_ng8` and `train_hid` covariates.

### Guardrail 3 — Hard Resource Watchdog & Device-Honest Compute
1. **Colab Pro+ lifecycle:**
   - Check `colab status` / CU balance before starting; set a hard CU ceiling per campaign (`<= 70–80 CU`).
   - Forecast remaining CU every 4–8 tasks; drop exploratory arms first, preserve primary confirmation.
   - Keep a `<= 7.5 min` heartbeat during long GPU runs so Colab does not reap active jobs.
   - **Mandatory exit cleanup:** Always run `colab stop` on success, failure, or abort, and verify `Active assignments: 0` and `Usage rate: 0.00/hr`.
2. **Device-honest reporting:**
   - Never extrapolate CUDA (`A100`/`L4`) wall-clock speedups to Apple Silicon (`M3 Pro`, `~130 GB/s`, `36 GiB`). Measure verified solves/hour separately on CUDA and Apple9.
   - For MoE routing interventions (e.g., `k=16` Eq. 4 alpha `sum(top_8)` norm), log routed weight mass ratio `sum(top16)/sum(top8)`, router entropy, and per-token latency alongside token count.
   - On Mac M3 Pro, check `sysctl vm.swapusage` before and after each batch width `B`; **any swap > 0 MiB aborts that `B`**.
   - Report **equal-`K`** and **equal-wall-clock** comparisons separately (charging oracle generation time in full).

## 3. Repository, PR & Obsidian Vault Discipline

- **Code repo (`qwen4-m3pro-turbo`):**
  - Push ONLY to `fork` (`bearmug/qwen4-m3pro-turbo`), **NEVER** to `origin` (`fiale-plus/qwen4-m3pro-turbo`).
  - Run unit tests (`python3 -m unittest discover -s tools/exec_certified -p 'test_*.py' -v` and `python3 tools/rsi_structural_dsl/run_c4_overfit_grill.py --self-test`) before opening/merging PRs.
- **Obsidian vault (`bearmug/obsidian-ideas-research`):**
  - Never include local machine paths (`/home/...` or `/Users/...`) in any vault note.
  - Link new evidence notes from `qwen4-m3pro-research.md`, daily `log/index-YYYY-MM-DD.md`, and update the Colab CU ledger.
  - Always run `python3 scripts/gen-map.py && ./scripts/check-vault.sh` and confirm `check-vault: ok` before committing/merging.
- **Mac ↔ Cloud Handoff:**
  - Sync state through merged PRs in `bearmug/qwen4-m3pro-turbo` and `bearmug/obsidian-ideas-research`.
  - Provide a 1-command Mac M3 Pro runner that supports optional `tg-notify` completion pings when `command -v tg-notify` exists on the Mac.
