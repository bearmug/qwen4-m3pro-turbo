#!/usr/bin/env python3
"""Offline paired CVoT analysis. Requires numpy/scikit-learn for model fitting."""

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KS = (256, 512, 1024, 1536, 2048, 3072)
RESERVE = "reserve_1024"
CATEGORIES = ("aime", "math500", "livecodebench", "humaneval_plus")
MODELS = ("logistic", "ridge")
TAUS = (-1.01, *[i / 20 for i in range(-20, 21)])
THETAS = tuple(i / 20 for i in range(21))
BACKTRACK = re.compile(r"\b(?:Wait|Actually|Hold on|Hmm|Let me re-check|Alternatively|Oops|Mistake)\b|\bNo,", re.I)
COMMIT = re.compile(r"\b(?:Therefore|Thus|Hence|Final answer|So the answer is)\b|\\boxed\{|\b(?:return |def |print\()", re.I)
BOXED = re.compile(r"\\boxed\{([^{}\n]+)\}")
INTEGER = re.compile(r"\b(?:final answer|the answer|the result)\s*(?:is\b|[:=])?\s*(?:\$\s*)?([+-]?\d+)(?![\w/\d]|\.\d)", re.I)


def grams(text, n):
    words = re.findall(r"\w+", text.casefold())
    return list(zip(*(words[i:] for i in range(n))))


def repeats(values):
    return len(values) - len(set(values))


def extract_prefix_features(reasoning_text, total_think_tokens, k):
    """Approximate a token prefix by proportional character slicing; tokenize only that slice."""
    prefix = reasoning_text[:len(reasoning_text) * min(k, max(1, total_think_tokens))
                            // max(1, total_think_tokens)]
    tail = prefix[-512:]
    cut = 3 * len(prefix) // 4
    early, late = set(grams(prefix[:cut], 4)), set(grams(prefix[cut:], 4))
    candidates = [" ".join(x.split()) for x in BOXED.findall(prefix)]
    candidates += INTEGER.findall(prefix)
    features = {
        "k": k,
        "log2_k": math.log2(k),
        "chars_per_token": len(prefix) / max(1, min(k, total_think_tokens)),
        "paragraphs": sum(bool(p.strip()) for p in re.split(r"\n\s*\n", prefix)),
        "lines": len(prefix.splitlines()),
        "backtrack_count": len(BACKTRACK.findall(prefix)),
        "backtrack_tail_density_512": len(BACKTRACK.findall(tail)) / max(1, len(tail)),
        "commit_count": len(COMMIT.findall(prefix)),
        "commit_tail_density_512": len(COMMIT.findall(tail)) / max(1, len(tail)),
        "repeated_conclusions": repeats(candidates),
        "tail_4gram_novelty": len(late - early) / max(1, len(late)),
    }
    for size in (512, 1500):
        for n in (4, 6):
            seq = grams(prefix[-size:], n)
            features[f"cycle_{n}gram_{size}"] = repeats(seq) / max(1, len(seq))
    return features


@dataclass(frozen=True)
class Outcome:
    passed: int
    tokens: int


def outcome(row):
    passed, tokens = row["pass"], row["reasoning_tokens"]
    if type(passed) not in (int, bool) or passed not in (0, 1) or type(tokens) is not int or tokens < 0:
        raise ValueError(f"Invalid pass or reasoning_tokens for {row['id']}")
    return Outcome(int(passed), tokens)


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_num}: {exc.msg} (retry if collection is writing)") from exc


def index(rows, name, key=lambda row: row["id"]):
    result = {}
    for row in rows:
        ident = key(row)
        if ident in result:
            raise ValueError(f"Duplicate {name} row: {ident}")
        result[ident] = row
    return result


def align(reference, rows, name):
    missing, extra = reference.keys() - rows.keys(), rows.keys() - reference.keys()
    if missing or extra:
        raise ValueError(f"{name} cohort mismatch: got {len(rows)}/{len(reference)}; "
                         f"missing={sorted(missing)}, unexpected={sorted(extra)}")
    for ident, row in rows.items():
        if row["category"] != reference[ident]["category"]:
            raise ValueError(f"{name} category mismatch for {ident}")


def build_lookup(phase_a, phase_b):
    reserve = {i: outcome(row) for i, row in phase_a.items()}
    active = {(i, k) for i, r in reserve.items() for k in KS if r.tokens > k}
    unexpected = phase_b.keys() - active
    if unexpected:
        raise ValueError(f"Unexpected Phase B forks (unknown ID, cap, or naturally complete): {sorted(unexpected)}")
    missing = active - phase_b.keys()
    if missing:
        skipped = sorted((i, k) for i, k in missing if reserve[i].tokens <= 384)
        pending = sorted(missing - set(skipped))
        raise ValueError(f"Missing {len(missing)} required Phase B forks; pending/missing={pending}. "
                         f"Collector skips <=384-token Phase A traces, leaving unmeasured forks: {skipped}. "
                         "Exact full-cohort analysis requires measuring those forks too; no imputation.")
    lookup = {RESERVE: reserve}
    for k in KS:
        lookup[k] = {i: r if r.tokens <= k else outcome(phase_b[i, k]) for i, r in reserve.items()}
    features = {(i, k): extract_prefix_features(phase_a[i]["reasoning_content"], reserve[i].tokens, k)
                for i, k in sorted(active)}
    return lookup, features


def load_experiment(out_dir):
    refs = {name: index((r for r in read_rows(ROOT / "results" / f"s2_dev_val60_{suffix}.jsonl")
                         if r.get("event") == "case"), name)
            for name, suffix in (("v3_base", "base"), ("deer_v2", "deer_v2"))}
    base = refs["v3_base"]
    if Counter(r["category"] for r in base.values()) != dict(zip(CATEGORIES, (10, 20, 15, 15))):
        raise ValueError("Historical base does not match the expected val60 cohort distribution")
    for name, expected in (("v3_base", (51, 62135)), ("deer_v2", (48, 36509))):
        align(base, refs[name], name)
        vals = [outcome(r) for r in refs[name].values()]
        if (sum(r.passed for r in vals), sum(r.tokens for r in vals)) != expected:
            raise ValueError(f"{name} does not match historical pass/token totals {expected}")
    pa = index(read_rows(out_dir / "phase_a_res1024_val60.jsonl"), "Phase A")
    align(base, pa, "Phase A")
    pb_path = out_dir / "phase_b_forks_val60.jsonl"
    pb = index(read_rows(pb_path) if pb_path.exists() else (), "Phase B", lambda r: (r["id"], r["k"]))
    lookup, features = build_lookup(pa, pb)
    historical = {name: {i: outcome(r) for i, r in rows.items()} for name, rows in refs.items()}
    return {i: r["category"] for i, r in base.items()}, lookup, features, historical


def reduction(tokens, reference):
    return 100 * (reference - tokens) / reference if reference else None


def summarize(rows, categories, reserve_tokens, base_tokens):
    def counts(values):
        vals = list(values)
        passed = sum(r.passed for r in vals)
        return {"n": len(vals), "passed": passed, "accuracy": passed / len(vals)}

    tokens = sum(r.tokens for r in rows.values())
    return {**counts(rows.values()), "thinking_tokens": tokens,
            "reduction_vs_reserve_pct": reduction(tokens, reserve_tokens),
            "reduction_vs_v3_base_pct": reduction(tokens, base_tokens),
            "by_category": {c: counts(rows[i] for i in rows if categories[i] == c) for c in CATEGORIES}}


def discordance(rows, ref):
    wins = [i for i in sorted(rows) if rows[i].passed > ref[i].passed]
    losses = [i for i in sorted(rows) if rows[i].passed < ref[i].passed]
    return wins, losses


def mcnemar(rows, ref):
    wins, losses = discordance(rows, ref)
    n = len(wins) + len(losses)
    p = min(1.0, sum(math.comb(n, j) for j in range(min(len(wins), len(losses)) + 1)) * 2 / 2**n)
    return {"wins": len(wins), "losses": len(losses), "p_value_exact_two_sided": p,
            "win_ids": wins, "loss_ids": losses}


def oracle(lookup, summarize_rows):
    reserve = lookup[RESERVE]
    choices, rows = {}, {}
    for i, r in sorted(reserve.items()):
        first = next((k for k in (*KS, RESERVE) if lookup[k][i].passed), None)
        # If a cap inherits Phase A, it is the first sufficient evaluated cap,
        # but the task completed at its measured usage, not at that cap.
        rows[i] = r if first is None else lookup[first][i]
        choices[i] = {"first_passing_cap": first, "thinking_tokens": rows[i].tokens,
                      "passed": rows[i].passed, "reserve_passed": r.passed,
                      "reserve_thinking_tokens": r.tokens,
                      "token_savings_vs_reserve": r.tokens - rows[i].tokens}
    preserved = [i for i, r in reserve.items() if r.passed]
    savings = [reserve[i].tokens - rows[i].tokens for i in preserved]
    return {**summarize_rows(rows), "tasks": choices,
            "redundant_tokens_on_reserve_passes": sum(max(0, saved) for saved in savings),
            "net_tokens_saved_on_reserve_passes": sum(savings)}


def folds(ids, categories, n=5, *, smoke_fallback=False):
    ids = sorted(ids)
    labels = [categories[i] for i in ids]
    try:
        from sklearn.model_selection import StratifiedKFold
    except ModuleNotFoundError as exc:
        if exc.name != "sklearn" or not smoke_fallback:
            raise
        # Smoke-only equivalent of sklearn's stratified allocation/shuffle.
        # Real reports always use sklearn, as does the full-model smoke test.
        import numpy as np
        codes = {label: j for j, label in enumerate(dict.fromkeys(labels))}
        y = np.array([codes[label] for label in labels])
        order = np.sort(y)
        allocation = np.array([np.bincount(order[j::n], minlength=len(codes)) for j in range(n)])
        rng = np.random.RandomState(42)
        held_out = np.empty(len(y), dtype=int)
        for c in range(len(codes)):
            assigned = np.arange(n).repeat(allocation[:, c])
            rng.shuffle(assigned)
            held_out[y == c] = assigned
        splits = ((np.flatnonzero(held_out != j), np.flatnonzero(held_out == j)) for j in range(n))
    else:
        splits = StratifiedKFold(n, shuffle=True, random_state=42).split(ids, labels)
    for train, test in splits:
        yield [ids[j] for j in train], [ids[j] for j in test]


def fit_predict(train_ids, test_ids, features, lookup, names):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def keys(ids):
        return [(i, k) for i in ids for k in KS if (i, k) in features]

    def matrix(keys):
        return [list(features[key].values()) for key in keys]

    training, testing = keys(train_ids), keys(test_ids)
    if not testing:
        return {name: {} for name in names}
    y = [lookup[RESERVE][i].passed - lookup[k][i].passed for i, k in training]
    if len(set(y)) <= 1:
        return {name: dict.fromkeys(testing, float(y[0]) if y else 0.0) for name in names}
    x_train, x_test = matrix(training), matrix(testing)
    predictions = {}
    for name in names:
        estimator = LogisticRegression(C=0.5, max_iter=2000) if name == "logistic" else Ridge(alpha=10.0)
        pipe = make_pipeline(StandardScaler(), estimator).fit(x_train, y)
        if name == "logistic":
            # E[Y|prefix] = P(+1|prefix) - P(-1|prefix), even when a class is absent.
            scores = pipe.predict_proba(x_test) @ pipe.classes_
        else:
            scores = pipe.predict(x_test).clip(-1, 1)
        predictions[name] = dict(zip(testing, map(float, scores)))
    return predictions


def simulate(ids, lookup, scores, threshold, *, cycle=False):
    rows, choices = {}, {}
    for i in ids:
        chosen = RESERVE
        event = "reserve"
        steps = []
        for k in KS:
            if lookup[RESERVE][i].tokens <= k:
                event = "natural_completion"
                break
            score = scores[i, k]
            steps.append({"k": k, "score": score})
            should_stop = score > threshold if cycle else score <= threshold
            if should_stop:
                chosen, event = k, "policy_stop"
                break
        row = rows[i] = lookup[chosen][i]
        choices[i] = {"cap": chosen, "event": event, "scores": steps,
                      "passed": row.passed, "thinking_tokens": row.tokens}
    return rows, choices


def policy_rank(rows, reserve, categories):
    """Prefer no net loss/no AIME regressions, then minimize tokens within that constraint."""
    wins, losses = discordance(rows, reserve)
    safe = len(wins) >= len(losses) and not any(categories[i] == "aime" for i in losses)
    tokens = sum(r.tokens for r in rows.values())
    return (safe, -tokens, len(wins) - len(losses))


def cross_fit(categories, lookup, features):
    cycle = {key: f["cycle_6gram_512"] for key, f in features.items()}
    names = ("cvot", "cvot_logistic", "cvot_ridge", "cycle_heuristic")
    rows, decisions = ({name: {} for name in names} for _ in range(2))
    audit = []
    reserve = lookup[RESERVE]
    for fold_id, (train, test) in enumerate(folds(categories, categories), 1):
        # Inner task OOF predictions: outer held-out outcomes never select the
        # model family, scaler, or threshold applied to that fold.
        inner = {name: {} for name in MODELS}
        inner_test_ids = []
        for inner_train, inner_test in folds(train, categories, n=4):
            inner_test_ids.append(inner_test)
            for name, scores in fit_predict(inner_train, inner_test, features, lookup, MODELS).items():
                inner[name].update(scores)
        fitted = fit_predict(train, test, features, lookup, MODELS)

        def rank(scores, threshold, *, heuristic=False):
            return policy_rank(simulate(train, lookup, scores, threshold, cycle=heuristic)[0], reserve, categories)

        best = {name: max(TAUS, key=lambda t: rank(inner[name], t)) for name in MODELS}
        model = max(MODELS, key=lambda m: rank(inner[m], best[m]))
        theta = max(reversed(THETAS), key=lambda t: rank(cycle, t, heuristic=True))
        settings = {"cvot": (model, best[model]), "cvot_logistic": ("logistic", best["logistic"]),
                    "cvot_ridge": ("ridge", best["ridge"]), "cycle_heuristic": ("cycle", theta)}
        for name, (m, threshold) in settings.items():
            r, d = simulate(test, lookup, cycle if m == "cycle" else fitted[m], threshold, cycle=m == "cycle")
            rows[name].update(r)
            decisions[name].update(d)
        audit.append({"fold": fold_id, "train_ids": train, "test_ids": test, "inner_test_ids": inner_test_ids,
                      "settings": {name: {"model": m, "threshold": t} for name, (m, t) in settings.items()}})
    return rows, decisions, audit


def analyze(categories, lookup, features, historical):
    reserve = lookup[RESERVE]
    reserve_tokens = sum(row.tokens for row in reserve.values())
    base_tokens = sum(row.tokens for row in historical["v3_base"].values())

    def summary(rows):
        return summarize(rows, categories, reserve_tokens, base_tokens)

    effects = {}
    for cap, rows in lookup.items():
        # Oriented stop -> continue. Continuing losses are harmful overthinking.
        gains, harms = discordance(reserve, rows)
        effects[str(cap)] = {**summary(rows), "v": (len(gains) - len(harms)) / len(categories),
                             "naturally_completed": sum(r.tokens <= cap for r in reserve.values())
                             if cap != RESERVE else len(reserve),
                             "continue_only_pass_ids": gains, "negative_value_ids": harms,
                             "by_category_v": {c: sum(reserve[i].passed - rows[i].passed for i in rows
                                                      if categories[i] == c) / sum(x == c for x in categories.values())
                                               for c in CATEGORIES}}
    best_cap = max(KS, key=lambda k: (effects[str(k)]["passed"], -effects[str(k)]["thinking_tokens"]))
    policies, decisions, audit = cross_fit(categories, lookup, features)
    policy_rows = {**historical, RESERVE: reserve, "fixed_length": lookup[best_cap], **policies}
    scores = {name: summary(rows) for name, rows in policy_rows.items()}
    winner, fixed = scores["cvot"], scores["fixed_length"]
    delta_correct = winner["passed"] - scores[RESERVE]["passed"]
    aime_loss = [i for i in discordance(policies["cvot"], reserve)[1] if categories[i] == "aime"]
    dominates_fixed = (winner["passed"] >= fixed["passed"] and winner["thinking_tokens"] <= fixed["thinking_tokens"]
                       and (winner["passed"] > fixed["passed"] or winner["thinking_tokens"] < fixed["thinking_tokens"]))
    gate = {"at_least_30pct_cut": reserve_tokens > 0 and 10 * winner["thinking_tokens"] <= 7 * reserve_tokens,
            "no_net_accuracy_loss": delta_correct >= 0, "zero_aime_regressions": not aime_loss,
            "strictly_beats_best_fixed_cap": dominates_fixed}
    return {
        "methods": {
            "effect": "Paired continue (reserve_1024) minus stop; all 60 retained, using measured tokens.",
            "prefix": "Proportional character approximation from a finished Phase A trace, not a token-exact online prefix. Future length is used for alignment only; no suffix text is featurized. Validate replay and gate prospectively.",
            "oracle": "First passing cap (reserve ordered last); unsolved tasks retain reserve usage. Reserve-pass savings are isolated separately from newly solved tasks.",
            "cross_fit": "Five category-stratified outer task folds, four inner folds for model/threshold selection, all shuffled with seed 42. Category is not a feature. Rank feasible settings (no net accuracy loss and no AIME 1->0 flips) by lowest tokens, then most correct. All-continue is included.",
            "fixed_cap": "Full-cohort best by correctness first, lowest measured tokens second, smallest cap third; an advantaged in-sample falsification control.",
            "cycle": "Stop on 512-char tail 6-gram repeat fraction > theta; tune theta on the outer training tasks only.",
            "gate": "Strictly beats fixed = Pareto dominates in overall correct count and measured tokens. AIME regression means any reserve-pass to policy-fail AIME task.",
            "inference": "Exact paired McNemar p-values are nominal/exploratory; overlapping training folds and the full-cohort fixed-cap selection are not accounted for by the test. Not a noninferiority test.",
        },
        "task_categories": categories, "treatment_effects": effects, "oracle": oracle(lookup, summary),
        "best_fixed_cap": best_cap, "policies": scores, "folds": audit, "policy_decisions": decisions,
        "feature_names": list(next(iter(features.values()), {})), "active_fork_count": len(features),
        "threshold_grids": {"tau": TAUS, "theta": THETAS},
        "mcnemar": {RESERVE: mcnemar(policies["cvot"], reserve),
                    "fixed_length": mcnemar(policies["cvot"], lookup[best_cap])},
        "pi_astra_gate": {"pass": all(gate.values()), **gate, "delta_correct": delta_correct,
                          "aime_regression_ids": aime_loss},
    }


def print_report(report):
    def ratio(row):
        return f"{row['passed']}/{row['n']} ({row['accuracy']:.1%})"

    def pct(value):
        return "n/a" if value is None else f"{value:+.2f}%"

    def table(first, rows, effects=False):
        headers = [first, "Correct", *CATEGORIES, "Think tokens", "Cut vs reserve", "Cut vs v3 base"]
        if effects:
            headers += ["V(k), pp", "Overthinking cases"]
        print("| " + " | ".join(headers) + " |")
        print("|" + "|".join("---" for _ in headers) + "|")
        for label, row in rows.items():
            values = [label, ratio(row), *(ratio(row["by_category"][c]) for c in CATEGORIES),
                      f"{row['thinking_tokens']:,}", pct(row["reduction_vs_reserve_pct"]),
                      pct(row["reduction_vs_v3_base_pct"])]
            if effects:
                values += [f"{100 * row['v']:+.2f}", str(len(row["negative_value_ids"]))]
            print("| " + " | ".join(values) + " |")

    print("## Counterfactual treatment effects\n")
    table("Cap", report["treatment_effects"], effects=True)
    print("\n**Overthinking (stop passed, reserve failed):**")
    for k in KS:
        ids = report["treatment_effects"][str(k)]["negative_value_ids"]
        print(f"- {k}: {', '.join(ids) if ids else 'none'}")
    o = report["oracle"]
    print(f"\n**Oracle:** {ratio(o)}, {o['thinking_tokens']:,} thinking tokens, "
          f"{pct(o['reduction_vs_reserve_pct'])} cut vs reserve. Reserve-pass redundant tokens: "
          f"{o['redundant_tokens_on_reserve_passes']:,} ({o['net_tokens_saved_on_reserve_passes']:,} net). "
          "Per-task first passing caps in JSON.")
    print(f"\n## Policy comparison (best fixed cap = {report['best_fixed_cap']})\n")
    table("Policy", report["policies"])
    print("\n| CVoT vs | Wins | Losses | Exact McNemar p (nominal) |\n|---|---:|---:|---:|")
    for name, test in report["mcnemar"].items():
        print(f"| {name} | {test['wins']} | {test['losses']} | {test['p_value_exact_two_sided']:.6g} |")
    gate = report["pi_astra_gate"]
    print(f"\n**pi-astra gate: {'PASS' if gate['pass'] else 'FAIL'} (offline replay)**")
    for key in ("at_least_30pct_cut", "no_net_accuracy_loss", "zero_aime_regressions", "strictly_beats_best_fixed_cap"):
        print(f"- {key.replace('_', ' ')}: {'yes' if gate[key] else 'no'}")
    print(f"- Net correct change: {gate['delta_correct']:+d}; AIME regression IDs: "
          f"{', '.join(gate['aime_regression_ids']) or 'none'}")
    print(f"\n{report['methods']['prefix']} {report['methods']['inference']}")


def self_test():
    categories = {f"task_{j:02}": c for j, c in enumerate(
        [c for c, count in zip(CATEGORIES, (10, 20, 15, 15)) for _ in range(count)])}
    pa, pb = {}, {}
    for j, (i, c) in enumerate(categories.items()):
        slot = j % 6
        n = (200, 1000, 1000, 4000, 4000, 512)[slot]
        pa[i] = {"id": i, "category": c, "pass": slot not in (1, 4), "reasoning_tokens": n,
                 "reasoning_content": ("Wait, check this. " if slot in (1, 5) else "Therefore progress. ") * 180}
        for k in KS:
            if k < n:
                pb[i, k] = {"id": i, "k": k, "pass": (slot in (1, 5) and k == 256) or (slot == 2 and k >= 512),
                            "reasoning_tokens": 250 if slot == 1 and k == 256 else k}
    lookup, features = build_lookup(pa, pb)
    r, fixed = lookup[RESERVE], lookup[256]
    assert (sum(o.passed for o in r.values()), sum(o.tokens for o in r.values())) == (40, 107120)
    assert (sum(o.passed for o in fixed.values()), sum(o.tokens for o in fixed.values())) == (30, 14740)
    assert len(discordance(r, fixed)[1]) == 10
    assert mcnemar(fixed, r)["p_value_exact_two_sided"] == sum(math.comb(30, x) for x in range(11)) / 2**29
    o = oracle(lookup, lambda vals: summarize(vals, categories, 107120, 62135))
    assert (o["passed"], o["thinking_tokens"], o["net_tokens_saved_on_reserve_passes"]) == (50, 92180, 7440)
    assert o["tasks"]["task_00"]["first_passing_cap"] == 256
    assert o["tasks"]["task_00"]["thinking_tokens"] == 200
    assert o["tasks"]["task_04"]["first_passing_cap"] is None
    assert o["reduction_vs_reserve_pct"] == 100 * 14940 / 107120
    assert extract_prefix_features("abcdWait", 8, 4) == extract_prefix_features("abcdThus", 8, 4)
    assert extract_prefix_features(r"\boxed{3} So the answer is 3", 256, 256)["repeated_conclusions"] == 1
    stopped, choices = simulate(categories, lookup, {key: 0.0 for key in features}, 0.0)
    assert stopped == fixed and choices["task_00"]["event"] == "natural_completion"
    assert len(choices["task_03"]["scores"]) == 1
    continued, _ = simulate(categories, lookup, {key: 0.0 for key in features}, -1.01)
    assert continued == r
    try:
        build_lookup({"gap": {"id": "gap", "pass": True, "reasoning_tokens": 300}}, {})
    except ValueError as exc:
        assert "unmeasured forks: [('gap', 256)]" in str(exc)
    else:
        raise AssertionError("Missing counterfactual was silently accepted")
    seen = set()
    split = list(folds(categories, categories, smoke_fallback=True))
    assert len(split) == 5
    for train, test in split:
        assert not set(train) & set(test) and not seen.intersection(test)
        assert set(train) | set(test) == categories.keys()
        assert Counter(categories[i] for i in test) == dict(zip(CATEGORIES, (2, 4, 3, 3)))
        seen.update(test)
    assert seen == categories.keys()
    try:
        import sklearn  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "sklearn":
            raise
        fit_status = "model fitting skipped (scikit-learn unavailable); splitter smoke used equivalent NumPy allocation"
    else:
        report = analyze(categories, lookup, features, {"v3_base": r, "deer_v2": fixed})
        for (train, test), fold in zip(split, report["folds"]):
            assert fold["train_ids"] == train and fold["test_ids"] == test
            inner = [i for part in fold["inner_test_ids"] for i in part]
            assert sorted(inner) == train
        for name, decisions in report["policy_decisions"].items():
            assert decisions.keys() == categories.keys()
            assert sum(d["thinking_tokens"] for d in decisions.values()) == report["policies"][name]["thinking_tokens"]
            assert sum(d["passed"] for d in decisions.values()) == report["policies"][name]["passed"]
        assert report["treatment_effects"]["256"]["v"] == 10 / 60
        fit_status = "nested logistic/ridge fitting and OOF replay verified"
    print(f"Self-test passed: 5 stratified folds, zero task-ID overlap, exact accounting; {fit_status}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/v4_exp1_cvot",
                        help="directory containing Phase A and B; also receives cvot_full_analysis.json")
    parser.add_argument("--self-test", action="store_true", help="run the synthetic test without writing files")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
            return
        report = analyze(*load_experiment(args.out_dir))
        output = args.out_dir / "cvot_full_analysis.json"
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with output.open("x", encoding="utf-8") as f:
            f.write(payload)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"Analysis unavailable: {exc}\n")
    print_report(report)
    print(f"\nJSON: `{output}`")


if __name__ == "__main__":
    main()
