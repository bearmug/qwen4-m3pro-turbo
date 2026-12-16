#!/usr/bin/env python3
"""EUSP offline greedy replay and M3 Pro cost/overlap sensitivity (not a device benchmark)."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

# Reuse the Phase 0 layout and profile parser without creating files under tools/.
sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parents[1]
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import numpy as np
from parse_phase0_profile import parse_profile_text
from sim_phase0_tree import STEP_DTYPE, load_trace, run_policy

RESULTS = ROOT / "results"
TRACE = RESULTS / "phase0_dflash_marginals.bin"
PROFILE = RESULTS / "s1_5_all_m_dense.log"
REFERENCE = RESULTS / "phase0_killgate_0b_fixed.json"
PHASE0_COST = RESULTS / "phase0_c_curve_m1_8.json"
OUT = RESULTS / "v4_exp3_expert_packing.json"
REGIMES = ("independent", "same_prompt_25pct", "dense_share_ceiling")
POLICIES = {"1x8": (1, 8), "1xadapt": (1, 0), "2x4": (2, 4), "4x2": (4, 2),
            "8x1": (8, 1), "dynamic_2_stream": (2, 0), "dynamic_4_stream": (4, 0)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_trace():
    seqs = load_trace(TRACE)
    count = sum(len(s["steps"]) for s in seqs)
    parsed_bytes = 12 + count * STEP_DTYPE.itemsize + sum(
        16 + len(s["id"].encode()) + len(s["cat"].encode()) for s in seqs)
    require(len(seqs) == len({s['id'] for s in seqs}) == 26 and count == 4394,
            "unexpected trace sequence/step inventory")
    require(parsed_bytes == TRACE.stat().st_size, "Q4DF length mismatch")
    for s in seqs:
        a = s["steps"]
        require(np.array_equal(a["pos"], s["prompt_len"] + np.arange(len(a))) and
                np.array_equal(a["anchor_tok"][1:], a["next_tok"][:-1]),
                f"noncontiguous greedy trace: {s['id']}")
        experts = a["target_experts"]
        require(experts.max() < 256 and np.all(np.diff(np.sort(experts, axis=-1)) > 0),
                f"bad expert IDs or duplicate routes: {s['id']}")
    return seqs


def bisect_increasing(fn, target, lo, hi):
    require(fn(lo) <= target <= fn(hi), "unbracketed occupancy fit")
    for _ in range(55):
        mid = (lo + hi) / 2
        if fn(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def profile_model(seqs):
    rows = parse_profile_text(PROFILE.read_text())
    require([r["M"] for r in rows] == list(range(1, 17)), "need all M=1..16 profiles")
    u = np.array([r["avg_unique"] for r in rows])
    routed = np.array([r["moe_gu_ms"] + r["moe_dn_ms"] for r in rows])
    require(np.all(routed[:8] > 0) and np.all(routed[8:] == 0) and
            all(r["moe_pf_ms"] > 0 for r in rows[8:]), "unexpected MoE kernel boundary")
    # Fit the marginal coefficient with a free intercept (ms per +1 mean expert/layer,
    # already summed over 40 layers). Do not apply this slope to the grouped kernel.
    slope, intercept = np.polyfit(u[:8], routed[:8], 1)
    slots = 8 * np.arange(1, 17)

    def coupon(k):
        return -k * np.expm1(slots * np.log1p(-1 / k))

    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x))))

    ks = np.linspace(8, 256, 24801)
    k_eff = float(min(ks, key=lambda k: np.sum((coupon(k) - u)**2)))
    uniform, effective = coupon(256), coupon(k_eff)

    # Infer 40 x 256 window inclusion probabilities from the greedy trace. A power
    # on the miss probabilities preserves expert identity and relative miss hazards;
    # its scale is separately calibrated to the exact profiled within-stream mean.
    # This avoids applying an IID slot coupon model to correlated tokens in a stream.
    miss = [np.ones((40, 256))]
    for m, r in enumerate(rows, 1):
        coverage = np.zeros((40, 256))
        windows = 0
        for s in seqs:
            e = s["steps"]["target_experts"]
            n = len(e) - m + 1
            seen = np.zeros((n, 40, 256), dtype=bool)
            for d in range(m):
                seen[np.arange(n)[:, None, None], np.arange(40)[None, :, None], e[d:d+n]] = True
            coverage += seen.sum(axis=0)
            windows += n
        p = coverage / windows
        base = 1 - p
        power = bisect_increasing(lambda x: (1 - base**x).sum(axis=1).mean(), u[m-1], 0, 64)
        miss.append(base**power)
        measured_routed = routed[m-1] if m <= 8 else r["moe_pf_ms"]
        dense_buckets = sum(r[k] for k in ("hc_ms", "gdn_ms", "qsa_ms", "ple_gpu_ms", "lm_ms", "moe_r_ms"))
        r.update({"routed_slots": int(slots[m-1]), "coupon_256": uniform[m-1],
                  "coupon_k_eff": effective[m-1], "trace_window_unique": p.sum(axis=1).mean(),
                  "trace_miss_power": power, "dense_gpu_bucket_sum_ms": dense_buckets,
                  "verify_minus_bucket_sum_ms": r["ver_full_ms"] - dense_buckets - measured_routed,
                  "dense_verify_macro_anchored_ms": r["ver_full_ms"] - measured_routed,
                  "routed_measured_ms": measured_routed,
                  "routed_fit_ms": intercept + slope*u[m-1] if m <= 8 else None})
    return rows, np.r_[0, u], np.array(miss), float(slope), {
        "effective_k": k_eff, "coupon_256_rmse": rmse(uniform-u),
        "coupon_k_eff_rmse": rmse(effective-u), "c_expert_ms": slope,
        "routed_fit_intercept_ms": intercept, "routed_fit_rmse_ms": rmse(routed[:8]-intercept-slope*u[:8]),
        "draft_k7_ms": rows[7]["df_draft7_ms"], "rows": rows,
    }


def acceptance(seqs):
    data = []
    for s in seqs:
        a = s["steps"]
        n = len(a)
        idx = np.arange(n)[:, None] + np.arange(7)
        valid = idx < n
        hits = valid & (a["df_linear"] == a["next_tok"][idx.clip(max=n-1)])
        prefix = np.logical_and.accumulate(hits, axis=1)
        risk = valid & np.column_stack((np.ones(n, dtype=bool), prefix[:, :-1]))
        logits = a["top32_logits"].astype(float)
        ids = a["top32_ids"]
        chosen = (ids == a["df_linear"][:, :, None]) & (ids >= 0) & np.isfinite(logits)
        require(np.all(chosen.sum(axis=2) == 1), "draft token missing/duplicated in top32")
        logits = np.where((ids >= 0) & np.isfinite(logits), logits, -np.inf)
        hit_logit = np.where(chosen, logits, -np.inf).max(axis=2)
        lse = a["logsumexp"].astype(float)
        raw = np.exp(hit_logit - lse)
        mass = np.exp(logits - lse[:, :, None]).sum(axis=2).clip(0, 1)
        require(np.all(np.isfinite(raw)) and np.all(raw <= 1.00001), "invalid draft confidence")
        max_logit = logits.max(axis=2)
        data.append(dict(logits=logits-max_logit[:, :, None], hit=hit_logit-max_logit,
                         mass=mass, raw=raw, accepted=prefix.sum(axis=1)+1, risk=risk, y=hits))

    def probs(d, t):
        return d["mass"] * np.exp(d["hit"]/t) / np.exp(d["logits"]/t).sum(axis=-1)

    def nll(p, y):
        p = p.clip(1e-6, 1-1e-6)
        return float(-np.where(y, np.log(p), np.log1p(-p)).sum())

    def survival(p):
        return np.column_stack((np.ones(len(p)), p.cumprod(axis=1)))

    folds = []
    for held in range(2):
        train = data[1-held::2]
        stack = {k: np.concatenate([d[k][d["risk"]] for d in train]) for k in ("logits", "hit", "mass", "y")}
        tau = float(min(np.arange(0.4, 4.01, 0.05), key=lambda t: nll(probs(stack, t), stack["y"])))
        cv_nll = raw_nll = n = 0
        for d in data[held::2]:
            p = probs(d, tau)
            d["raw_survival"], d["cv_survival"] = survival(d["raw"]), survival(p)
            risk = d["risk"]
            cv_nll += nll(p[risk], d["y"][risk])
            raw_nll += nll(d["raw"][risk], d["y"][risk])
            n += risk.sum()
        folds.append(dict(held_out_sequence_index_parity=held, temperature=tau, trials=int(n),
                          raw_nll_per_trial=raw_nll/n, calibrated_nll_per_trial=cv_nll/n))
    return data, folds


def phase0_check(seqs, data):
    reference = json.loads(REFERENCE.read_text())
    cost = json.loads(PHASE0_COST.read_text())
    require((reference["n_seqs"], reference["total_steps"]) == (26, 4394), "bad Phase 0 reference")
    costs = np.array([cost["ver_ms"][str(m)] + cost["draft_ms"] for m in range(1, 9)])
    indices = [int(s["steps"]["pos"][0]) for s in seqs]
    refs = {}
    for method, adaptive in (("baseline_linear_m8", False), ("hybridspec_linear", True)):
        def policy(si, row, truth):
            i = int(row["pos"]) - indices[si]
            # Original Phase 0 m=k+1 search started at k=1 (m=2).
            m = int(np.argmax(data[si]["raw_survival"][i].cumsum()[1:] / costs[1:]) + 2) if adaptive else 8
            return min(m, int(data[si]["accepted"][i])), m, costs[m-1]

        expected = next(r for r in reference["results"] if r["method"] == method)
        actual = run_policy(seqs, policy)
        require(all(np.isclose(v, expected[k], rtol=0, atol=1e-9) for k, v in actual.items()),
                f"failed exact Phase 0 replay: {method}: {actual}")
        refs[method] = expected
    return refs


def simulator(seqs, data, rows, unique, miss, slope):
    draft = rows[7]["df_draft7_ms"]
    ctx = np.interp(np.arange(1, 9), (1, 4), (rows[7]["df_ctx1_ms"], rows[7]["df_ctx4_ms"]))
    lengths = [len(d["accepted"]) for d in data]
    truth = [s["steps"]["next_tok"] for s in seqs]

    @lru_cache(None)
    def unions(shape):
        m = sum(shape)
        floor = float(unique[m])
        independent = float((1 - miss[list(shape)].prod(axis=0)).sum(axis=1).mean())
        moderate = max(min(floor, independent), independent - 0.25*(independent - float(unique[max(shape)])))
        return dict(zip(REGIMES, (independent, moderate, floor)))

    @lru_cache(None)
    def cost(ms, regime):
        m = sum(ms)
        u = unions(tuple(sorted(ms)))[regime]
        # Keep the observed single-stream step exact; change only marginal routed work.
        return rows[m-1]["ver_full_ms"] + slope*(u - float(unique[m])), u

    @lru_cache(None)
    def choices(caps):
        return tuple(ms for ms in product(*(range(1, m+1) for m in caps)) if sum(ms) <= 8)

    def replay(name, regime, draft_mode, hindsight=False):
        streams, fixed = POLICIES[name]
        cursor = [0]*len(data)
        active, queued = list(range(streams)), streams
        rounds = tokens = slots = 0
        verify_ms = draft_ms = context_ms = used_unique = 0.0
        allocated = Counter()
        output = [[] for _ in data]
        while active:
            here = [(s, cursor[s]) for s in active]
            caps = tuple(min(8, lengths[s]-i) for s, i in here)
            drafts = 0 if fixed == 1 else len(here)
            # Confidence policies must draft before selecting m, even when m=1 wins.
            dc = draft*(drafts if draft_mode == "serial" else int(drafts > 0))
            if fixed:
                ms = tuple(min(fixed, cap) for cap in caps)
            else:
                key = "raw_survival" if name == "1xadapt" else "cv_survival"
                survival = np.stack([data[s][key][i] for s, i in here])
                if hindsight:
                    survival = np.stack([np.arange(8) < data[s]["accepted"][i] for s, i in here])
                ea = survival.cumsum(axis=1)
                ec = (survival*np.r_[ctx[0], np.diff(ctx)]).cumsum(axis=1)
                rs = np.arange(len(here))
                candidates = np.array(choices(caps))
                verify = np.array([cost(m, regime)[0] for m in choices(caps)])
                expected = ea[rs, candidates-1].sum(axis=1)
                expected_ctx = ec[rs, candidates-1].sum(axis=1)
                ms = choices(caps)[int(np.argmax(expected/(verify+dc+expected_ctx)))]
            vc, u = cost(ms, regime)
            rounds += 1
            slots += sum(ms)
            allocated["+".join(map(str, sorted(ms, reverse=True)))] += 1
            verify_ms += vc
            draft_ms += dc
            used_unique += u
            for (s, i), m in zip(here, ms):
                a = min(m, int(data[s]["accepted"][i]))
                # Emit only checked draft prefix followed by the target's next token.
                output[s].extend(seqs[s]["steps"]["df_linear"][i, :a-1])
                output[s].append(truth[s][i+a-1])
                cursor[s] += a
                tokens += a
                if drafts:
                    context_ms += float(ctx[a-1])
            active = [s for s in active if cursor[s] < lengths[s]]
            while len(active) < streams and queued < len(data):
                active.append(queued)
                queued += 1
        require(all(np.array_equal(o, y) for o, y in zip(output, truth)) and tokens == sum(lengths),
                f"output mismatch for {name}/{regime}/{draft_mode}")
        elapsed = verify_ms + draft_ms + context_ms
        return dict(tok_s=1000*tokens/elapsed, tokens=tokens, rounds=rounds, ms=elapsed,
                    verify_ms=verify_ms, draft_ms=draft_ms, context_ms=context_ms,
                    avg_M=slots/rounds, avg_unique=used_unique/rounds, greedy_trace_match=True,
                    allocation_rounds=dict(sorted(allocated.items())))

    static_unions = {f"{b}x{m}": unions((m,)*b) for b, m in ((1, 8), (2, 4), (4, 2), (8, 1))}
    return replay, static_unions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    require(args.out.resolve() == OUT, f"only {OUT} may be written")
    seqs = parse_trace()
    rows, unique, miss, slope, model = profile_model(seqs)
    data, calibration = acceptance(seqs)
    refs = phase0_check(seqs, data)
    replay, unions = simulator(seqs, data, rows, unique, miss, slope)
    sims = {name: {regime: {mode: replay(name, regime, mode) for mode in ("serial", "ideal_batch")}
                   for regime in REGIMES} for name in POLICIES}
    historical = refs["hybridspec_linear"]["tok_s"]
    matched = sims["1xadapt"]["independent"]["serial"]["tok_s"]
    for by_regime in sims.values():
        for by_mode in by_regime.values():
            for r in by_mode.values():
                r["vs_exact_phase0_adaptive"] = r["tok_s"]/historical
                r["vs_matched_m3_adaptive"] = r["tok_s"]/matched
                r["pass_vs_exact_phase0_adaptive"] = r["greedy_trace_match"] and r["vs_exact_phase0_adaptive"] >= 1.30
                r["pass_vs_matched_m3_adaptive"] = r["greedy_trace_match"] and r["vs_matched_m3_adaptive"] >= 1.30
    verdict = {name: ("PASS" if sims[name]["independent"]["serial"]["pass_vs_exact_phase0_adaptive"] else "KILL")
               for name in POLICIES if name not in ("1x8", "1xadapt")}
    oracles = {n: {r: replay(n, r, "serial", hindsight=True) for r in REGIMES}
               for n in ("dynamic_2_stream", "dynamic_4_stream")}
    report = dict(
        inputs={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                for p in (TRACE, PROFILE, REFERENCE, PHASE0_COST)},
        trace=dict(format="Q4DF v1", record_bytes=STEP_DTYPE.itemsize, n_seqs=len(seqs), total_steps=4394,
                   sequence_ids=[s["id"] for s in seqs]),
        assumptions=[
            "Verify costs anchored to the macro at each M; raw GPU buckets and their residual are retained (including anomalous M=3 PLE). M=9..16 measures grouped MoE and is never used to fit the M<=8 expert-union slope. C_dense adds draft and context to macro-minus-measured-routed cost; a per-M routed fit residual is preserved at the measured U(M).",
            "Independent streams multiply calibrated per-layer/expert window miss probabilities. Moderate reduces the independent marginal uniques beyond the largest stream by 25%, bounded by the dense-share curve when ordered. Dense-share uses measured U at matched total M (34.10 at M=8). Greedy windows proxy rejected-token expert IDs, which are not logged.",
            "Every speculative stream pays measured M=8 k=7 draft, so replay uses exactly the recorded draft length; 8x1 has no draft/context. Serial sums drafts, ideal_batch charges one draft (unmeasured optimistic bound). Context is serial in both, interpolated from ctx1/ctx4 and capped at ctx4; the policy uses expected context cost.",
            "All 4394 tokens are replayed in FIFO distinct-stream lanes with refill and tail drain. Dynamic exhausts positive allocations for active lanes with total <=8, maximizing instantaneous expected emitted tokens per cost. No global trajectory optimization. Conditional confidence is temperature-calibrated out of fold by sequence parity; matched 1xadapt uses raw HybridSpec confidence and m=1..8.",
            "The exact archived 1xadapt uses the Phase 0 cost curve and original m=2..8/tail cutoff; the matched M3 baseline controls for those differences. Historical baseline is the requested gate denominator.",
            "Pos=40 single-stream profile extrapolated to independent concurrent streams and long contexts. Verification assumes perfect dense batching, target argmax equivalence and exact rollback; no prefill, scheduler or extra multi-stream kernel overhead. Greedy equality is checked on trace replay only, not hardware. Same-prompt regime is a sensitivity, not a same-prompt dataset.",
        ],
        model=model, static_full_batch_unions=unions, calibration=calibration, phase0_exact_replay=refs,
        results=sims, hindsight_per_round_oracle=oracles,
        gate=dict(threshold=1.30, exact_baseline_tok_s=historical, exact_threshold_tok_s=1.30*historical,
                  matched_baseline_tok_s=matched, matched_threshold_tok_s=1.30*matched,
                  primary="independent/serial vs exact Phase 0 adaptive", per_policy=verdict,
                  any_packing="PASS" if "PASS" in verdict.values() else "KILL",
                  speculative_only="PASS" if any(v == "PASS" for k, v in verdict.items() if k != "8x1") else "KILL"),
    )
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Exact Phase 0 adaptive {historical:.2f} tok/s; gate {historical*1.30:.2f} tok/s")
    for name, regime_results in sims.items():
        print(name, *(f'{x["serial"]["tok_s"]:.2f}/{x["ideal_batch"]["tok_s"]:.2f}' for x in regime_results.values()))
    print(verdict)


if __name__ == "__main__":
    main()
