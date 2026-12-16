#!/usr/bin/env python3
"""Offline paired replay analysis for code-only thinking ceilings."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/s2_dev_val60_base.jsonl'
RESERVE = ROOT / 'results/v4_exp1_cvot/phase_a_res1024_val60.jsonl'
FORK = ROOT / 'results/v4_exp1_cvot/phase_b_forks_val60.jsonl'
OUT = ROOT / 'results/v5_probe_m1_code_starvation.json'
CODE = {'humaneval_plus', 'livecodebench'}
CATS = ['livecodebench', 'humaneval_plus', 'aime', 'math500', 'math_500']
KS = [1024, 1536, 2048, 2560, 3072]

def load(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def summary(rows):
    out = {}
    for r in rows:
        if r.get('event') != 'case' and 'id' not in r: continue
        c = r.get('category', 'unknown')
        x = out.setdefault(c, {'n':0,'pass':0,'wall_s':0.0,'reasoning_tokens':0})
        x['n'] += 1; x['pass'] += bool(r.get('pass', r.get('pass_status', False)))
        x['wall_s'] += r.get('wall_s', 0) or 0
        x['reasoning_tokens'] += r.get('reasoning_tokens', 0) or 0
    for x in out.values(): x['accuracy'] = x['pass']/x['n'] if x['n'] else None
    return out

def main():
    base, reserve, forks = load(BASE), load(RESERVE), load(FORK)
    bmap = {r['id']:r for r in base if 'id' in r}
    rmap = {r['id']:r for r in reserve if 'id' in r}
    cats = summary(base)
    overall = {}
    for key, rows in [('baseline',base),('reserve_1024',reserve)]:
        s=summary(rows); n=sum(x['n'] for x in s.values()); p=sum(x['pass'] for x in s.values())
        overall[key]={'wall_s':sum(x['wall_s'] for x in s.values()),'reasoning_tokens':sum(x['reasoning_tokens'] for x in s.values()),'accuracy':p/n if n else None,'n':n,'pass':p}
    results=[]
    code_baseline_wall = sum(cats.get(c, {}).get('wall_s', 0.0) for c in CODE)
    code_reserve_wall = sum(summary(reserve).get(c, {}).get('wall_s', 0.0) for c in CODE)
    for k in KS:
        fr_all = {r['id']: r for r in forks if r.get('k') == k and r.get('id') in bmap}
        fr_code = {i: r for i, r in fr_all.items() if bmap[i].get('category') in CODE}
        per_code = {}
        per_all = {}
        for label, ref in [('baseline', bmap), ('reserve_1024', rmap)]:
            for bucket, src in [(per_code, fr_code), (per_all, fr_all)]:
                ids = [i for i in src if i in ref]
                win = sum(bool(src[i].get('pass', src[i].get('pass_', False))) and not bool(ref[i].get('pass', ref[i].get('pass_status', False))) for i in ids)
                loss = sum(not bool(src[i].get('pass', src[i].get('pass_', False))) and bool(ref[i].get('pass', ref[i].get('pass_status', False))) for i in ids)
                refwall = sum(ref[i].get('wall_s', 0) or 0 for i in ids)
                fw = sum(src[i].get('wall_s', 0) or 0 for i in ids)
                rt = sum(ref[i].get('reasoning_tokens', 0) or 0 for i in ids)
                ft = sum(src[i].get('reasoning_tokens', 0) or 0 for i in ids)
                bucket[label] = {
                    'paired_n': len(ids),
                    'wins': win,
                    'losses': loss,
                    'wall_s_saved': round(refwall - fw, 4),
                    'thinking_tokens_saved': int(rt - ft),
                    'paired_accuracy_delta': (win - loss) / len(ids) if ids else None,
                }
        results.append({
            'k': k,
            'code_only': per_code,
            'all_forked_including_math_diagnostic': per_all,
        })
    baseline_wall = overall['baseline']['wall_s']
    reserve_wall = overall['reserve_1024']['wall_s']
    zero_loss = [r for r in results if r['code_only']['baseline']['paired_n'] > 0 and r['code_only']['baseline']['losses'] == 0]
    best = max(zero_loss, key=lambda x: x['code_only']['baseline']['wall_s_saved'], default=None)
    best_pos = max(
        [r for r in zero_loss if r['code_only']['baseline']['wins'] > 0],
        key=lambda x: x['code_only']['baseline']['wall_s_saved'],
        default=None,
    )
    reduction_vs_base = (best['code_only']['baseline']['wall_s_saved'] / baseline_wall) if best and baseline_wall else 0.0
    reduction_vs_res = (best['code_only']['reserve_1024']['wall_s_saved'] / reserve_wall) if best and reserve_wall else 0.0
    code_reduction_vs_base = (best['code_only']['baseline']['wall_s_saved'] / code_baseline_wall) if best and code_baseline_wall else 0.0
    verdict = 'GO' if best and reduction_vs_base >= 0.07 and best['code_only']['baseline']['losses'] == 0 else 'KILL'
    data = {
        'baseline_by_category': cats,
        'overall': overall,
        'code_slice_wall_s': {'baseline': round(code_baseline_wall, 4), 'reserve_1024': round(code_reserve_wall, 4)},
        'ceilings': results,
        'best_code_only': {
            'k': best['k'],
            'suite_wall_s_reduction_vs_baseline': round(reduction_vs_base, 4),
            'suite_wall_s_reduction_vs_reserve_1024': round(reduction_vs_res, 4),
            'code_slice_wall_s_reduction_vs_baseline': round(code_reduction_vs_base, 4),
            'wall_s_saved_vs_baseline': best['code_only']['baseline']['wall_s_saved'],
            'wall_s_saved_vs_reserve_1024': best['code_only']['reserve_1024']['wall_s_saved'],
            'thinking_tokens_saved_vs_baseline': best['code_only']['baseline']['thinking_tokens_saved'],
            'paired_wins': best['code_only']['baseline']['wins'],
            'paired_losses': best['code_only']['baseline']['losses'],
        } if best else None,
        'best_code_only_with_win': {
            'k': best_pos['k'],
            'suite_wall_s_reduction_vs_baseline': round(best_pos['code_only']['baseline']['wall_s_saved'] / baseline_wall, 4),
            'suite_wall_s_reduction_vs_reserve_1024': round(best_pos['code_only']['reserve_1024']['wall_s_saved'] / reserve_wall, 4),
            'code_slice_wall_s_reduction_vs_baseline': round(best_pos['code_only']['baseline']['wall_s_saved'] / code_baseline_wall, 4),
            'wall_s_saved_vs_baseline': best_pos['code_only']['baseline']['wall_s_saved'],
            'thinking_tokens_saved_vs_baseline': best_pos['code_only']['baseline']['thinking_tokens_saved'],
            'paired_wins': best_pos['code_only']['baseline']['wins'],
            'paired_losses': best_pos['code_only']['baseline']['losses'],
        } if best_pos else None,
        'verdict': verdict,
        'method': 'Observed measured fork rows only; missing task/k pairs excluded; code ceiling applies strictly to humaneval_plus and livecodebench and never alters math/AIME tasks.',
    }
    OUT.write_text(json.dumps(data,indent=2)+'\n')
    print('Wrote',OUT)
if __name__=='__main__': main()
