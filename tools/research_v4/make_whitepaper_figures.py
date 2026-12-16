#!/usr/bin/env python3
"""Reproducibly render V4 whitepaper figures from the specified result JSONs."""
import argparse, json, statistics, sys
from pathlib import Path
try:
    import matplotlib
except ImportError:
    import site
    site.addsitedir('/opt/homebrew/lib/python3.13/site-packages')
    site.addsitedir('/usr/local/lib/python3.13/site-packages')
    import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLORS = {'blue':'#0072B2','orange':'#E69F00','green':'#009E73','vermillion':'#D55E00','purple':'#CC79A7','gray':'#666666'}
plt.rcParams.update({'font.family':'sans-serif','font.size':9,'axes.titlesize':11,'axes.labelsize':9,'legend.fontsize':8,'figure.dpi':120,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22})

def load(name):
    with (ROOT/'results'/name).open() as f: return json.load(f)
def save(fig, out, stem):
    fig.savefig(out/f'{stem}.png',dpi=300,bbox_inches='tight'); fig.savefig(out/f'{stem}.pdf',bbox_inches='tight'); plt.close(fig)
def med(xs): return statistics.median(xs)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out-dir',required=True); out=Path(ap.parse_args().out_dir); out.mkdir(parents=True,exist_ok=True)
    g=load('v4_spotlight_gdn_mantissa_sweep.json'); ms=range(6,13)
    kl={m:med([p['codecs'][f'm{m}']['teacher_forced']['mean_kl_nats'] for p in g['prompts']]) for m in ms}
    survival={m:sum(p['codecs'][f'm{m}']['free_running']['matched_prefix_tokens'] for p in g['prompts'])/len(g['prompts']) for m in ms}
    prefix={m:med([p['codecs'][f'm{m}']['free_running']['matched_prefix_tokens'] for p in g['prompts']]) for m in ms}
    fig,ax=plt.subplots(1,2,figsize=(10,3.8)); ax[0].plot(list(ms),[kl[m] for m in ms],marker='o',color=COLORS['blue']); ax[0].set_yscale('log'); ax[0].set(xlabel='Mantissa bits (m)',ylabel='Median full-vocabulary KL (nats)',title='(a) Precision knee')
    for m,label,c in [(10,'FP16 (m=10)',COLORS['orange']),(7,'BF16 (m=7)',COLORS['green'])]: ax[0].scatter([m],[kl[m]],s=70,color=c,zorder=3,label=label)
    ax[0].axvline(9,color=COLORS['gray'],ls='--',lw=1); ax[0].annotate('sharp knee at m=9',(9,kl[9]),xytext=(9.35,kl[9]*4),arrowprops={'arrowstyle':'->','color':COLORS['gray']}); ax[0].legend(frameon=False)
    ax[1].plot(list(ms),[survival[m] for m in ms],marker='o',label='Mean exact tokens / 64',color=COLORS['blue']); ax[1].plot(list(ms),[prefix[m] for m in ms],marker='s',ls='--',label='Median exact prefix',color=COLORS['vermillion']); ax[1].set(xlabel='Mantissa bits (m)',ylabel='Exact greedy trajectory (tokens)',ylim=(0,66),title='(b) 64-token greedy survival'); ax[1].legend(frameon=False)
    save(fig,out,'fig1_gdn_mantissa_knee')
    radix=[]
    for fmt in ('fp32','fp16','bf16'):
        d=load(f'v4_spotlight2_radix_600mib_{fmt}.json'); h=max([t.get('health',{}).get('radix_prefix_cache_nodes',0) for t in d['turns']]); b=max([t.get('health',{}).get('radix_shared_bytes_saved',0) for t in d['turns']]); phase3=[t['ttft_s'] for t in d['turns'] if t['phase']==3]; radix.append((fmt.upper() if fmt!='fp16' else 'NEON FP16',h,b/1024**2,med(phase3)))
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(3); w=.24
    for i,(name,vals,c) in enumerate([('Resident nodes (/11)',[r[1] for r in radix],COLORS['blue']),('Shared bytes saved (MiB)',[r[2] for r in radix],COLORS['orange']),('Phase 3 TTFT (s)',[r[3] for r in radix],COLORS['green'])]):
        scaled=np.array(vals); scaled=scaled/max(scaled.max(),1)*10; ax.bar(x+(i-1)*w,scaled,w,label=name,color=c); 
        for xx,v,sv in zip(x+(i-1)*w,vals,scaled): ax.text(xx,sv+.18,f'{v:.1f}',ha='center',fontsize=7)
    ax.set_xticks(x, [r[0] for r in radix]); ax.set_ylabel('Within-metric normalized bar (labels show exact values)'); ax.set_title('600 MiB RAM budget: radix cache residency'); ax.legend(frameon=False,ncol=3,loc='upper center'); fp=radix[0][1]; ax.annotate('Eviction',xy=(x[0],8),xytext=(x[0]+.35,10.8),arrowprops={'arrowstyle':'->','color':COLORS['vermillion']},color=COLORS['vermillion']); save(fig,out,'fig2_radix_600mib_residency')
    moe=load('v4_probe_d5_moe_mass.json'); ks=list(range(1,9)); masses=[moe['fixed_k_cumulative_mass'][str(k)]['mean'] for k in ks]; pol=moe['adaptive_policies']['continuous_1_8_tau_0.97'];
    fig,ax=plt.subplots(figsize=(6,4)); ax.plot(ks,masses,marker='o',lw=2,color=COLORS['blue'],label='Empirical routed mass'); ax.plot(ks,[k/8 for k in ks],ls='--',color=COLORS['orange'],label='Uniform 12.5% per expert'); ax.set(xlabel='Top-K experts',ylabel='Cumulative normalized routed mass',ylim=(0,1.04),xticks=ks,title='81,920 real token-layer distributions'); ax.legend(frameon=False); ax.text(.04,.5,f"τ=0.97 → mean K={pol['mean_K']:.3f}; effectively no pruning\nBandwidth savings={moe['bandwidth']['verify_savings_pct']:.3f}%",transform=ax.transAxes,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'}); save(fig,out,'fig3_moe_flat_router_mass')
    data={n:load(f'v4_trackc_real_repo_{n}.json')['summary'][f'{n}'] for n in ('16k','32k')}
    names={'full':'Full','bm25_q4':'BM25-Q4','dep_q4':'2-Hop Dep-Q4','dep_q8':'2-Hop Dep-Q8'}
    keys=['full','bm25_q4','dep_q4','dep_q8']; colors={'full':COLORS['gray'],'bm25_q4':COLORS['orange'],'dep_q4':COLORS['green'],'dep_q8':COLORS['blue']}
    fig,ax=plt.subplots(1,2,figsize=(10,4.2),gridspec_kw={'width_ratios':[1.15,1]})
    # (a) Grouped TTFT bars; absent 16K Dep-Q8 is intentionally omitted.
    contexts=['16k','32k']; x=np.arange(2); width=.19
    for i,k in enumerate(keys):
        vals=[data[c][k]['median_total_cold_ttft_ms']/1000 if k in data[c] else 0 for c in contexts]
        offsets=x+(i-1.5)*width
        for j,c in enumerate(contexts):
            if k not in data[c]: continue
            ax[0].bar(offsets[j],vals[j],width,color=colors[k],label=names[k] if j==0 else None)
            ax[0].text(offsets[j],vals[j]+1.0,f'{vals[j]:.2f}s',ha='center',fontsize=7)
        if k!='full':
            for j,c in enumerate(contexts):
                if k in data[c]:
                    ax[0].text(offsets[j],max(data[c]['full']['median_total_cold_ttft_ms']/1000,data[c][k]['median_total_cold_ttft_ms']/1000)+5,
                               f"{data[c][k]['speedup_vs_full']:.2f}×",ha='center',fontsize=7,color=colors[k],weight='bold')
    ax[0].set_xticks(x,['16K','32K']); ax[0].set_ylabel('Median total cold TTFT (s)'); ax[0].set_title('(a) Cold prefill latency'); ax[0].legend(frameon=False,fontsize=7,ncol=2); ax[0].set_ylim(0,100)
    # (b) Paired retention and accuracy bars, all read from the result summaries.
    bx=np.arange(8); labels=[]; retention=[]; accuracy=[]; bcolors=[]
    for ci,c in enumerate(contexts):
        for k in keys:
            if k not in data[c]: continue
            labels.append(('16K' if ci==0 else '32K')+' '+names[k].replace('2-Hop ','').replace('-Q',' Q'))
            retention.append(data[c][k]['evidence_retention_pct']); accuracy.append(100*data[c][k]['accuracy']); bcolors.append(colors[k])
    # Each mode has adjacent retention and frozen exact-match accuracy bars.
    bw=.36; xx=np.arange(len(labels))
    ax[1].bar(xx-bw/2,retention,bw,color=bcolors,label='Evidence retention')
    ax[1].bar(xx+bw/2,accuracy,bw,color=bcolors,alpha=.48,hatch='//',label='Frozen exact-match accuracy')
    ax[1].set_xticks(xx,labels,rotation=35,ha='right',fontsize=7); ax[1].set_ylim(0,110); ax[1].set_ylabel('Percent (%)'); ax[1].set_title('(b) Evidence and accuracy'); ax[1].legend(frameon=False,fontsize=7)
    fig.tight_layout(); save(fig,out,'fig4_cold_prefill_2hop_vs_bm25')
    lines=['| Result | Metric | Value |','|---|---|---:|']
    for m in ms: lines.append(f'| Mantissa m={m} | Median KL (nats) | {kl[m]:.9g} |')
    for r in radix: lines.append(f'| Radix {r[0]} | Nodes /11; shared MiB; Phase 3 TTFT s | {r[1]}; {r[2]:.3f}; {r[3]:.6f} |')
    for k,v in zip(ks,masses): lines.append(f'| MoE top-{k} | Mean cumulative mass | {v:.9f} |')
    for k in ('full','bm25_q4','dep_q4'): lines.append(f"| 16K {names[k]} | Median cold TTFT s; accuracy %; evidence retention % | {data['16k'][k]['median_total_cold_ttft_ms']/1000:.6f}; {100*data['16k'][k]['accuracy']:.3f}; {data['16k'][k]['evidence_retention_pct']:.3f} |")
    lines.extend(['','## Real-repository 32K summary','| Mode | Median cold TTFT s; accuracy %; evidence retention %; speedup vs Full |','|---|---|'])
    for k in ('full','bm25_q4','dep_q4','dep_q8'):
        r=data['32k'][k]; lines.append(f"| 32K {names[k]} | {r['median_total_cold_ttft_ms']/1000:.6f}; {100*r['accuracy']:.3f}; {r['evidence_retention_pct']:.3f}; {r['speedup_vs_full']:.6f}× |")
    # Batched decode measurements are read directly from the source result files.
    old=load('v4_trackb_batched_decode.json')['throughput']
    fixed=load('v4_trackb_l4096_ple_fix.json')['throughput']
    def row(data, context, batch):
        return next(r for r in data if r['context']==context and r['batch']==batch)
    bs=[1,2,4,8]
    l256=[row(old,256,b)['aggregate_tok_s'] for b in bs]
    l4096_old=[row(old,4096,b)['aggregate_tok_s'] for b in bs]
    l4096_new=[row(fixed,4096,b)['aggregate_tok_s'] for b in bs]
    pre=row(old,4096,8); post=row(fixed,4096,8)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for vals,label,color,marker in [(l256,'L=256',COLORS['blue'],'o'),(l4096_old,'L=4096 pre-fix serialized PLE',COLORS['vermillion'],'s'),(l4096_new,'L=4096 post-fix parallel PLE',COLORS['green'],'^')]:
        ax[0].plot(bs,vals,marker=marker,lw=2,label=label,color=color)
        ax[0].annotate(f'{vals[-1]/vals[0]:.2f}×',(bs[-1],vals[-1]),xytext=(-4,8),textcoords='offset points',ha='right',color=color,fontsize=8)
    ax[0].axhline(row(fixed,4096,1)['aggregate_tok_s']*3,ls='--',lw=1,color=COLORS['gray'],label='3.0× GO threshold')
    ax[0].set(xlabel='Batch size B',ylabel='Aggregate throughput (tok/s)',xticks=bs,title='(a) Apple M3 Pro batched decode'); ax[0].legend(frameon=False,fontsize=7)
    labels=['CPU PLE gather','CPU encode','GPU submit + wait']; before=[pre['ple_gather_ms_per_step'],pre['cpu_encode_ms_per_step'],pre['host_submit_wait_ms_per_step']]; after=[post['ple_gather_ms_per_step'],post['cpu_encode_ms_per_step'],post['host_submit_wait_ms_per_step']]
    x=np.arange(3); w=.34
    ax[1].bar(x-w/2,before,w,label='Before fix',color=COLORS['vermillion']); ax[1].bar(x+w/2,after,w,label='After fix',color=COLORS['green'])
    ax[1].set_yscale('log'); ax[1].set_xticks(x,labels,rotation=12,ha='right'); ax[1].set_ylabel('Step time (ms, log scale)'); ax[1].set_title('(b) L=4096, B=8 step-time breakdown'); ax[1].legend(frameon=False)
    reduction=before[0]/after[0]
    ax[1].annotate(f'{reduction:.1f}× PLE reduction',(x[0]+w/2,after[0]),xytext=(10,12),textcoords='offset points',fontsize=8,arrowprops={'arrowstyle':'->','color':COLORS['gray']})
    for xx,v in zip(x+w/2,after): ax[1].text(xx,v*1.35,f'{v:.3g} ms',ha='center',fontsize=7)
    save(fig,out,'fig5_batched_decode_m3pro')
    lines.extend(['','## Batched decode (Apple M3 Pro)','| Context | Batch | Aggregate throughput (tok/s) |','|---:|---:|---:|'])
    for context,vals in [(256,l256),(4096,l4096_old),(4096,l4096_new)]:
        for b,v in zip(bs,vals): lines.append(f'| {context} | {b} | {v:.6f} |')
    lines.extend([f'| L=4096 B=8 CPU PLE before → after | ms/step | {before[0]:.6f} → {after[0]:.6f} ({reduction:.3f}× reduction) |',f'| L=4096 B=8 CPU encode before → after | ms/step | {before[1]:.6f} → {after[1]:.6f} |',f'| L=4096 B=8 GPU submit+wait before → after | ms/step | {before[2]:.6f} → {after[2]:.6f} |'])
    (out/'verified_tables.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
