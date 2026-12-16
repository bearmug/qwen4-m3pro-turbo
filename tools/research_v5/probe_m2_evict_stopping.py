#!/usr/bin/env python3
"""CPU-only, sequence-cross-fitted Q4DF replay. No model or target calls."""

import json
from pathlib import Path
import runpy

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = np.array([1, 2, 4, 6, 8])
FAST = np.array([24.95, 32.66, 38.77, 40.76, 44.24, 44.57, 48.93, 51.04])
HILO = np.array([24.95, 32.66, 38.77, 41.20, 46.20, 47.60, 51.80, 54.00])
INITIAL = (0, 0, 0)  # previous accepted, previous attempted, zero-accept rejection streak
POLICIES = ('fixed_m8', 'adapt2', 'adapt2_hilo', 'oracle', 'oracle_path', 'evict', 'evict_skip')


def prepare(s):
    rows = s['steps']
    truth = rows['next_tok']
    if not (np.all(np.diff(rows['pos'].astype(np.int64)) == 1)
            and np.array_equal(rows['anchor_tok'][1:], truth[:-1])):
        raise ValueError(f"noncontiguous greedy trace: {s['id']}")
    ids = rows['top32_ids']
    lg = rows['top32_logits'].astype(np.float64)
    hit = ids == rows['df_linear'][..., None]
    if not (np.all(hit.sum(axis=-1) == 1) and np.isfinite(lg).all()
            and (ids >= 0).all() and np.isfinite(rows['logsumexp']).all()
            and np.all(lg[..., :-1] >= lg[..., 1:])):
        raise ValueError(f"missing or invalid draft marginals: {s['id']}")
    logp = lg - rows['logsumexp'][..., None]
    p = np.exp(logp)
    q = np.clip(np.sum(p * hit, axis=-1), 0.0, 1.0)
    tail = np.maximum(0.0, 1.0 - p.sum(axis=-1))
    entropy = -(p * logp).sum(axis=-1) - tail * np.log(np.maximum(tail, 1e-300))
    # Top-32 + one tail bucket gives an entropy proxy, not full-vocabulary entropy.
    disagrees = rows['df_linear'] != ids[..., 0]
    feats = np.stack((q, entropy / np.log(33), np.log1p(lg[..., 0] - lg[..., 1]) / 3,
                      0.5 * disagrees), axis=-1)
    feats *= np.arange(1, 8)[None, :, None] ** -0.5
    s['x'] = feats.reshape(len(rows), -1).astype(np.float32)
    s['truth'] = truth
    s['disagreements'] = disagrees.sum(axis=0).tolist()
    # Match the source loop with q_pos float32, including its strict > tie rule
    # (argmax takes the first maximum). Use frozen source initialization for timings.
    ea = 1.0 + np.cumsum(np.cumprod(q.astype(np.float32).astype(np.float64), axis=1), axis=1)
    for key, base in [('adapt2', FAST), ('adapt2_hilo', HILO)]:
        s[key] = 2 + np.argmax(ea / np.maximum(1.0, base[1:] + 5.0), axis=1)
    # Survival labels: do not mistake unobserved terminal draft tokens for rejects.
    sites = np.arange(len(truth))[:, None] + np.arange(7)
    correct = np.zeros_like(sites, dtype=bool)
    valid = sites < len(truth)
    correct[valid] = rows['df_linear'][valid] == truth[sites[valid]]
    s['accepted'] = np.cumprod(correct, axis=1).sum(axis=1)


def hist_x(h):
    a, tried, streak = np.asarray(h, dtype=np.float32).T
    return np.stack((a / 7, 0.5 * tried / 7, np.minimum(streak, 3) / 3), axis=-1)


def replay(s, pick, cost, visit=None):
    n = len(s['truth'])
    h, i = INITIAL, 0
    emitted, counts, skip_count, times = [], np.zeros(9, dtype=int), 0, []
    while i < n:
        if visit is not None:
            visit(i, h)
        t, skip = pick(i, h)
        assert 1 <= t <= 8 and (not skip or t == 1)
        a = min(t - 1, s['accepted'][i])
        # Commit accepted proposed IDs, then the target's correction/bonus ID
        # if we have not run out of archived greedy tokens.
        emitted.extend(s['steps']['df_linear'][i, :a].tolist())
        if i + a < n:
            emitted.append(int(s['truth'][i + a]))
        counts[t] += 1
        skip_count += int(skip)
        times.append(cost[t] if not skip else cost[0])
        h = (a, t - 1, h[2] + 1 if t > 1 and a == 0 else 0)
        i = min(n, i + a + 1)
        assert len(emitted) == i
    return dict(counts=counts, skip_count=skip_count, ms=sum(times), tokens=len(emitted),
                parity=bool(np.array_equal(emitted, s['truth'])))


class EmpiricalSurvival:
    """Locally weighted empirical survival; nested outcomes remain monotone."""

    def __init__(self, train, cost):
        x, histories, accepted = [], [], []
        self.train_ids = {s['id'] for s in train}
        for si, s in enumerate(train):
            # Use on-trajectory causal histories and exploratory cap choices. A
            # previous truncated verify never exposes extra accepted tokens.
            samples = set()
            visit = lambda i, h: samples.add((i, h))
            rng = np.random.default_rng(5351 + si)
            for pick in (lambda i, h: (8, False),
                         lambda i, h: (s['adapt2'][i], False),
                         lambda i, h: (rng.choice(ACTIONS), False),
                         lambda i, h: (rng.choice(ACTIONS), False)):
                replay(s, pick, cost, visit)
            for i, h in sorted(samples):
                if i + 7 <= len(s['truth']):  # seven outcomes needed for the joint estimate
                    x.append(s['x'][i])
                    histories.append(h)
                    accepted.append(s['accepted'][i])
        self.x = np.asarray(x)
        self.xnorm = np.einsum('ij,ij->i', self.x, self.x)
        self.h = hist_x(histories)
        self.y = (np.asarray(accepted)[:, None] >= np.arange(1, 8)).astype(np.float64)
        self.k = min(128, len(x))
        self.cost = cost
        # Fixed smoothing, selected without looking at any held-out performance.
        self.history_cache = {}

    def history_dist(self, h):
        if h not in self.history_cache:
            delta = self.h - hist_x(h)
            self.history_cache[h] = np.einsum('ij,ij->i', delta, delta)
        return self.history_cache[h]

    def survival(self, distances):
        radius = np.partition(distances, self.k - 1)[self.k - 1]
        keep = distances <= radius  # include all ties, notably for history-only data
        w = np.exp(-distances[keep] / max(radius, 1e-6))
        return (w[:, None] * self.y[keep]).sum(axis=0) / w.sum()

    def rates(self, survival):
        expected = np.r_[1.0, 1.0 + np.cumsum(survival)]
        return expected[ACTIONS - 1] / self.cost[ACTIONS]

    def policies(self, s, heldout):
        assert (s['id'] not in self.train_ids) == heldout
        # Precompute feature-only distances; add each policy's own causal history.
        xx = s['x']
        dd = np.maximum(0.0, np.einsum('ij,ij->i', xx, xx)[:, None] + self.xnorm - 2 * (xx @ self.x.T))

        def verify(i, h):
            rates = self.rates(self.survival(dd[i] + 0.25 * self.history_dist(h)))
            return int(ACTIONS[np.argmax(rates)]), False

        def try_skip(i, h):
            # A pre-draft rule must not look at the current round's marginals.
            # Compare anchor-only to the best *history-only* drafted action.
            if 1.0 / self.cost[0] > max(self.rates(self.survival(self.history_dist(h)))):
                return 1, True
            return verify(i, h)

        return verify, try_skip


def oracle_choices(s, cost):
    n = len(s['truth'])
    moves = np.minimum(n - np.arange(n)[:, None], np.minimum(ACTIONS, 1 + s['accepted'][:, None]))
    local = ACTIONS[np.argmax(moves / cost[ACTIONS], axis=1)]
    # Ratio-greedy need not optimize a trajectory: also compute the true finite
    # horizon hindsight bound (same actions, all 4394 tokens, minimize total ms).
    path, future = np.empty(n, dtype=int), np.zeros(n + 1)
    for i in range(n - 1, -1, -1):
        ms = cost[ACTIONS] + future[i + moves[i]]
        j = int(np.argmin(ms))
        future[i], path[i] = ms[j], ACTIONS[j]
    return local, path


def evaluate(seq, model, cost, heldout):
    results = {name: [] for name in POLICIES}
    for s in seq:
        evict, skip = model.policies(s, heldout)
        oracle, path = oracle_choices(s, cost)
        picks = (lambda i, h: (8, False), lambda i, h: (s['adapt2'][i], False),
                 lambda i, h: (s['adapt2_hilo'][i], False), lambda i, h: (oracle[i], False),
                 lambda i, h: (path[i], False), evict, skip)
        for name, pick in zip(POLICIES, picks):
            results[name].append(replay(s, pick, cost))
    return results


def summarize(results):
    out = {}
    for name, rows in results.items():
        counts = np.sum([r['counts'] for r in rows], axis=0)
        rounds, tokens, ms = int(counts.sum()), sum(r['tokens'] for r in rows), sum(r['ms'] for r in rows)
        parity = sum(r['parity'] for r in rows)
        out[name] = dict(tok_s=1000 * tokens / ms, R=tokens / rounds,
                         mean_T=float(counts @ np.arange(9) / rounds), rounds=rounds,
                         pct_at_T={str(t): 100 * int(counts[t]) / rounds for t in range(1, 9)},
                         pct_skip_draft=100 * sum(r['skip_count'] for r in rows) / rounds,
                         emitted=tokens, estimated_ms=ms, exact_sequences=parity,
                         greedy_parity_pct=100 * parity / len(rows))
    base, adapt, oracle, bound = (out[p]['tok_s'] for p in ('fixed_m8', 'adapt2', 'oracle', 'oracle_path'))
    for r in out.values():
        tps = r['tok_s']
        r.update(gain_over_fixed_pct=100 * (tps / base - 1), gain_over_adapt2_pct=100 * (tps / adapt - 1),
                 oracle_headroom_captured_pct=100 * (tps - adapt) / (oracle - adapt) if oracle > adapt else None,
                 path_headroom_captured_pct=100 * (tps - adapt) / (bound - adapt) if bound > adapt else None)
    return out


def groups(seqs):
    # Distribute categories in roster order, without using outcomes for assignment.
    cats = {}
    for s in seqs:
        cats.setdefault(s['cat'], []).append(s)
    ordered = [s for members in cats.values() for s in members]
    return [ordered[i::5] for i in range(5)]


def main():
    util = runpy.run_path(str(ROOT / 'tools/sim_phase0_tree.py'))
    seq = util['load_trace'](ROOT / 'results/phase0_dflash_marginals.bin')
    steps = sum(len(s['steps']) for s in seq)
    if len(seq) != 26 or steps != 4394 or len({s['id'] for s in seq}) != 26:
        raise ValueError('unexpected trace size or duplicate sequence IDs')
    raw = json.loads((ROOT / 'results/phase0_c_curve_m1_8.json').read_text())
    c = {t: util['ver_ms'](raw, t) for t in range(1, 9)}
    draft = util['draft_ms'](raw, 7)
    if (len(raw['rows']) != 8 or {r['M']: r['ver_full_ms'] for r in raw['rows']} != c
            or not all(np.isfinite(v) and v > 0 for v in [draft, *c.values()])
            or draft != raw['draft_ms'] or draft != raw['rows'][-1]['df_draft_k_ms']):
        raise ValueError('inconsistent measured C(T) or draft cost')
    cost = np.array([c[1], *(c[t] + draft for t in range(1, 9))])  # index 0: skip draft
    for s in seq:
        prepare(s)

    pooled = {name: [] for name in POLICIES}
    folds = []
    for j, test in enumerate(groups(seq), 1):
        ids = {s['id'] for s in test}
        train = [s for s in seq if s['id'] not in ids]
        results = evaluate(test, EmpiricalSurvival(train, cost), cost, heldout=True)
        for name in POLICIES:
            pooled[name].extend(results[name])
        folds.append(dict(fold=j, train_ids=[s['id'] for s in train], test_ids=sorted(ids),
                          archived_steps=sum(len(s['steps']) for s in test), metrics=summarize(results)))
    assert sorted(s['id'] for s in seq) == sorted(i for f in folds for i in f['test_ids'])
    heldout = summarize(pooled)
    full = summarize(evaluate(seq, EmpiricalSurvival(seq, cost), cost, heldout=False))
    assert all(r['emitted'] == steps for scope in (full, heldout) for r in scope.values())
    adapt, evict, oracle = (heldout[k] for k in ('adapt2', 'evict', 'oracle'))
    gain = evict['gain_over_adapt2_pct']
    passed = gain >= 4.0 and evict['exact_sequences'] == len(seq)
    d = dict(verdict='GO' if passed else 'KILL', adapt2_tps=adapt['tok_s'], evict_heldout_tps=evict['tok_s'],
             oracle_tps=oracle['tok_s'], gain_over_adapt2_pct=gain, n_sequences=len(seq), archived_steps=steps,
             C_ms=c, draft_ms_7=draft, selector_vs_raw_disagreements_by_j=np.sum(
                 [s['disagreements'] for s in seq], axis=0).tolist(), full_in_sample=full,
             heldout=heldout, folds=folds, notes={
                 'adapt2': 'Greedy selector path, default tau=1: source product, k=1..7 and first strict maximum; T=k+1 (includes odd T). Archived draft-ID marginal is a proxy for read_draft_probs; selector codebooks and live timing updates are not archived. Decision costs use source initial scale=1, draft EWMA=5 ms, Fast preset (Hilo reported separately). All replay times use measured costs, not the decision priors.',
                 'parity': 'Exact comparison of replayed accepted draft IDs plus archived target corrections/bonuses against every archived greedy next_tok (including sequence tails); not an independent live verify or a kernel parity test.',
                 'oracle': 'Per-round realized tok/ms argmax with paid draft; oracle_path is the true whole-trajectory hindsight bound under the same action and cost model.',
                 'evict': 'Locally weighted prefix-survival frequencies with 128-neighbor radius; test histories come only from the same policy\'s completed rounds. Gate uses the prespecified paid-draft variant (M=1 allowed). Skip-draft is a separate history-only sensitivity, charged C(1) with no draft/context overhead modeled.',
                 'cost': 'Measured ver_ms is used as-is (C(5) > C(6)); no interpolation, model runtime, replay overhead, or GPU calls.',
                 'full': 'All sequences used for fit and replay; descriptive only. Held-out metrics pool tokens and time, not fold ratios.'})
    dest = ROOT / 'results/v5_probe_m2_evict_stopping.json'
    dest.write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')
    print(dest.relative_to(ROOT))


if __name__ == '__main__':
    main()
