#!/usr/bin/env python3
"""Independent concurrent decoding routed-union sensitivity; modeled, not benchmarked."""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
TOOLS=Path(__file__).resolve().parents[1]; ROOT=TOOLS.parent
sys.path.insert(0,str(TOOLS))
from sim_expert_packing import parse_trace, profile_model, require
from parse_phase0_profile import parse_profile_text
TRACE=ROOT/'results/phase0_dflash_marginals.bin'; PROFILE=ROOT/'results/s1_5_all_m_dense.log'; COST=ROOT/'results/phase0_c_curve_m1_8.json'; OUT=ROOT/'results/v4_probe_d4_8lane_union.json'

def main():
 seqs=parse_trace(); rows,unique,miss,slope,model=profile_model(seqs)
 prof=parse_profile_text(PROFILE.read_text()); cost=json.loads(COST.read_text())
 rng=np.random.default_rng(42); categories={s['cat'] for s in seqs}
 groups={c:[i for i,s in enumerate(seqs) if s['cat']==c] for c in categories}
 def draw(B,kind):
  chosen=[]
  if kind=='mixed':
   for _ in range(B):
    si=int(rng.integers(len(seqs))); a=seqs[si]['steps']; chosen.append((si,int(rng.integers(len(a)))))
  elif kind=='same_category':
   c=str(rng.choice(sorted(categories))); inds=groups[c]
   for si in rng.choice(inds,size=B,replace=True):
    a=seqs[int(si)]['steps']; chosen.append((int(si),int(rng.integers(len(a)))))
  elif kind=='bestofn':
   si=int(rng.integers(len(seqs))); a=seqs[si]['steps']; center=int(rng.integers(len(a)))
   for _ in range(B): chosen.append((si,int(rng.integers(max(0,center-16),min(len(a),center+17)))) )
  ids=np.stack([seqs[s]['steps']['target_experts'][i] for s,i in chosen])
  u=np.array([np.unique(ids[:,l]).size for l in range(40)])
  return u
 def summary(B,kind):
  us=np.stack([draw(B,kind) for _ in range(1000)]); means=us.mean(axis=1)
  # fixed non-expert component calibrated as the M=1 macro less routed expert work.
  fixed=float(cost['ver_ms']['1'])-slope*float(unique[1]); routed=slope*means.mean()
  base=fixed+routed; out={}
  for ov in (0,.1,.2):
   t=base*(1+ov); agg=B*1000/t
   out[str(int(ov*100))]={'step_ms':t,'aggregate_tok_s':agg,'per_lane_tok_s':1000/t}
  return {'union_per_layer_mean':us.mean(axis=0).tolist(),'union_per_layer_p50':np.percentile(us,50,axis=0).tolist(),'union_per_layer_p95':np.percentile(us,95,axis=0).tolist(),'mean_total_union':float(means.mean()),'p50_total_union':float(np.percentile(us.sum(axis=1),50)),'p95_total_union':float(np.percentile(us.sum(axis=1),95)),'latency_sensitivity':out,'bytes_read_mean':float(1.376e6*us.sum(axis=1).mean()+B*1.376e6),'draws':1000}
 results={str(B):{k:summary(B,k) for k in ('mixed','same_category','bestofn')} for B in (1,2,4,6,8,12,16)}
 b=results['8']; agg=b['mixed']['latency_sensitivity']['10']['aggregate_tok_s']; best=b['bestofn']['latency_sensitivity']['10']['aggregate_tok_s']
 report={'seed':42,'results':results,'b8_mixed_10pct_agg_tps':agg,'b8_bestofn_10pct_agg_tps':best,'verdict':'GO' if agg>=115 else 'KILL','threshold_agg_tok_s':115,'assumptions':['8 routes per token, 40 layers; exact union of recorded routed IDs; independent sequences sampled uniformly for mixed batches, category batch samples one category.','Best-of-B uses one sequence and offsets within +/-16 of a common center; not observed divergent-generation trajectories.','Fixed work anchored to M=1 macro; linear expert slope is the M<=8 profile fit from sim_expert_packing. Bytes model: routed union*1.376 MB plus B*1.376 MB placeholder KV/GDN state; fixed non-expert bytes unavailable in allowed calibration inputs.','KV/GDN bandwidth scaling at 1K/4K/16K is unmeasured; assumes latency captured by baseline fixed cost and does not scale with context.','36 GiB headroom cannot be verified from allowed files; B-state footprint assumed 1.376 MB each and thus negligible, not a measured GDN+KV allocation.','Single-stream DFlash2 reference approximately 87.6 aggregate / 94.0 median tok/s; modeled comparison only.','No explicit real fixed-weight byte estimate available; bytes reported include routed experts and modeled per-lane state only.'], 'baseline_comparison_tok_s':{'aggregate':87.6,'median':94.0},'model':model}
 OUT.write_text(json.dumps(report,indent=2)+'\n'); print('B8 mixed',agg,'Best-of-N',best,report['verdict'])
if __name__=='__main__': main()
