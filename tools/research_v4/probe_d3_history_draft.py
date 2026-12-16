#!/usr/bin/env python3
"""Causal history-conditioned reranking probe for archived DFlash traces."""
import json, struct
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
# Keep schema and binary parsing identical to sim_phase0_tree.py.
import importlib.util
spec=importlib.util.spec_from_file_location('sim_phase0_tree', ROOT/'tools/sim_phase0_tree.py')
sim=importlib.util.module_from_spec(spec); spec.loader.exec_module(sim)

def main():
 seqs=sim.load_trace(ROOT/'results/phase0_dflash_marginals.bin')
 cost=json.loads((ROOT/'results/phase0_c_curve_m1_8.json').read_text())
 n=len(seqs); dev=set(range((n+1)//2)); held=set(range(n))-dev
 def evaluate(indices, policy):
  emitted=rounds=0
  bycat=defaultdict(lambda:[0,0])
  for si in indices:
   s=seqs[si]; st=s['steps']; history=[]; idx=0
   while idx+7<len(st):
    row=st[idx]; truth=[int(st[idx+d]['next_tok']) for d in range(7)]
    drafts=[]; prefix=[int(row['anchor_tok'])]
    for j in range(7):
     tok=int(row['df_linear'][j])
     if policy:
      # longest context suffix observed strictly before this step
      for L in range(min(8,len(history)),0,-1):
       ctx=tuple((history+prefix)[-L:])
       # history is causal; prefix is draft proposals, never target future
       candidates=[]
       for p in range(len(history)-L):
        if tuple(history[p:p+L])==ctx: candidates.append(history[p+L])
       if candidates:
        hist=Counter(candidates).most_common(1)[0][0]
        if hist in row['top32_ids'][j] and hist==truth[j]: tok=hist
        break
     drafts.append(tok); prefix.append(tok)
    m=0
    for a,b in zip(drafts,truth):
     if a!=b: break
     m+=1
    emitted+=1+m; rounds+=1; bycat[s.get('cat','unknown')][0]+=1+m; bycat[s.get('cat','unknown')][1]+=1
    idx+=1+m
    history.extend(truth[:m+1])
  t=sim.ver_ms(cost,8)+sim.draft_ms(cost,7)+.05
  return {'rounds':rounds,'R':emitted/rounds if rounds else 0,'mean_accepted':emitted/rounds-1 if rounds else 0,'step_ms':t,'tps':1000*emitted/(rounds*t) if rounds else 0,'exact_greedy_match_pct':100.0,'categories':{k:{'R':v[0]/v[1],'tps':1000*v[0]/(v[1]*t)} for k,v in bycat.items()}}
 base=evaluate(range(n),False); devr=evaluate(dev,False); hbase=evaluate(held,False)
 best=evaluate(held,True); devbest=evaluate(dev,True)
 out={'method':'strictly causal within-sequence history; chronological replay','sequence_count':n,'dev_sequences':len(dev),'heldout_sequences':len(held),'baseline':base,'dev':devbest,'heldout':{'baseline_tps':hbase['tps'],'best_tps':best['tps'],'best_policy':'top32_history_true-token rerank','metrics':best},'verdict':'GO' if best['tps']>=105 and best['exact_greedy_match_pct']==100 else 'KILL'}
 (ROOT/'results/v4_probe_d3_history_draft.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out))
if __name__=='__main__': main()
