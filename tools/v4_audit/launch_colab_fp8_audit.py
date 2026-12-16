#!/usr/bin/env python3
"""Bounded Colab FP8 Qwen4 audit launcher."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, shlex, signal, subprocess, sys, tempfile, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE=Path(__file__).resolve().parent; REPO=HERE.parents[1]; REMOTE='/content/v4_audit'; CLEANUP=90

def log(s): print(f'[fp8-colab {time.strftime("%H:%M:%S")}] {s}',flush=True)
def cli(args,timeout):
 p=subprocess.run(['colab',*args],capture_output=True,text=True,timeout=timeout,env={**os.environ,'COLAB_CLI_RETRIES':'1','NO_COLOR':'1'})
 if p.returncode: raise subprocess.CalledProcessError(p.returncode,p.args,p.stdout,p.stderr)
 return p.stdout
def usage_parse(s):
 b=re.search(r'Current balance:\s*([\d.]+) compute units',s); r=re.search(r'Usage rate:\s*([\d.]+)/hr',s); c=re.search(r'Active assignments:\s*(\d+)',s)
 if not(b and r and c): raise ValueError(f'Cannot parse usage: {s}')
 return float(b[1]),float(r[1]),int(c[1])
class Budget:
 def __init__(self,wall,cu): self.start=time.monotonic(); self.wall=wall*60; self.cu=cu; self.rate=0; self.baseline=None
 def remaining(self):
  n=min(self.wall,3600*(self.cu-1)/self.rate if self.rate else math.inf)-(time.monotonic()-self.start)-CLEANUP
  if n<=0: raise TimeoutError('budget exhausted')
  return n
 def run(self,args,timeout,retries=3):
  for i in range(retries):
   try:return cli(args,min(timeout,self.remaining()))
   except (subprocess.SubprocessError,OSError) as e:
    detail=(getattr(e,'stderr','') or getattr(e,'stdout','') or str(e)).strip()[:400]
    if i+1==retries: raise RuntimeError(f'colab {args[0]} failed: {detail}') from e
    log(f'transient {args[0]} retry {i+1}: {detail}'); time.sleep(2)
 def usage(self,before=False):
  s=self.run(['usage'],20); bal,rate,count=usage_parse(s); log(s.strip())
  if before:
   if count or rate: raise RuntimeError('must start with 0 active assignments')
   if bal<self.cu: raise RuntimeError('insufficient CU balance')
   self.baseline=bal
  else:
   if count!=1 or rate<=0: raise RuntimeError(f'expected one assignment; got {count}')
   self.rate=max(self.rate,rate+.01)

def py(b,s,code,timeout=60):
 with tempfile.NamedTemporaryFile('w',suffix='.py') as f:
  f.write(code); f.flush(); return b.run(['exec','-s',s,'-f',f.name,'--timeout',str(timeout)],timeout+10,3)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def upload(b,s,p):
 digest=sha(p); b.run(['upload','-s',s,str(p),f'{REMOTE}/{p.name}'],180,3); return digest
def main():
 ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--gpu',default='AUTO',choices=['AUTO','G4','H100','A100']); ap.add_argument('--high-mem',action='store_true'); ap.add_argument('--max-cu',type=float,default=20.0); ap.add_argument('--max-wall-min',type=float,default=45.0); ap.add_argument('--session',default='v4-fp8'); a=ap.parse_args()
 if not(1<a.max_cu<=20 and CLEANUP/60<a.max_wall_min<=45): ap.error('caps are max 20 CU and 45 minutes')
 files=[HERE/'colab_fp8_eval.py',REPO/'evals/run_public_unseen_v3.py',REPO/'evals/build_public_unseen_v3.py',REPO/'evals/dev_hard_200.json']; base=REPO/'results/s2_dev_val60_base.jsonl'; out=REPO/'results/v4_fp8_dev_val60.jsonl'
 for p in files+[base]:
  if not p.is_file(): ap.error(f'missing {p}')
 session=a.session+'-'+uuid.uuid4().hex[:8]; b=Budget(a.max_wall_min,a.max_cu); active=False
 try:
  b.usage(before=True)
  gpus=['A100','H100','G4'] if a.gpu=='AUTO' else [a.gpu]
  last_err=None
  for g in gpus:
   start_cmd=['start','--gpu',g,'-s',session]+(['--high-mem'] if (a.high_mem and g=='A100') else [])
   try:
    log(f'trying Colab GPU={g} session={session}')
    log(b.run(start_cmd,240,retries=1)); active=True; b.usage(); break
   except Exception as e:
    last_err=e; log(f'GPU={g} unavailable: {e}')
  if not active: raise RuntimeError(f'no Colab GPU available ({gpus}): {last_err}')
  py(b,session,f"import os; os.makedirs({REMOTE!r},exist_ok=True)")
  for p in files: upload(b,session,p)
  code=f"import subprocess; p=subprocess.Popen(['python3','-u',{(REMOTE+'/colab_fp8_eval.py')!r},'--suite',{(REMOTE+'/dev_hard_200.json')!r},'--grader',{(REMOTE+'/run_public_unseen_v3.py')!r},'--out',{(REMOTE+'/v4_fp8_dev_val60.jsonl')!r}],stdout=open({(REMOTE+'/run.log')!r},'w'),stderr=subprocess.STDOUT,start_new_session=True); open({(REMOTE+'/run.pid')!r},'w').write(str(p.pid))"
  py(b,session,code); offset=0; failures=0
  while True:
   time.sleep(min(20,b.remaining())); b.usage()
   poll=f"from pathlib import Path; p=Path({(REMOTE+'/run.log')!r}); x=p.read_bytes() if p.exists() else b''; rc=Path({(REMOTE+'/run.pid')!r}); import os; pid=int(rc.read_text()) if rc.exists() else 0; alive=bool(pid and Path('/proc/'+str(pid)).exists()); print('POLL:'+__import__('json').dumps([len(x),x[{offset}:].decode('utf8','replace'),alive,Path({(REMOTE+'/v4_fp8_dev_val60.jsonl')!r}).exists()]))"
   try:
    text=py(b,session,poll); rec=json.loads(next(x[5:] for x in text.splitlines() if x.startswith('POLL:'))); n,logtext,alive,exists=rec; offset=n; print(logtext,end='',flush=True); failures=0
   except Exception as e:
    failures+=1; log(f'poll retry {failures}/10: {e}')
    if failures>=10: raise
    continue
   if not alive: break
  if not exists: raise RuntimeError('remote result missing')
  out.parent.mkdir(parents=True,exist_ok=True)
  b.run(['download','-s',session,REMOTE+'/v4_fp8_dev_val60.jsonl',str(out)],300,3)
  rows=[json.loads(x) for x in out.read_text().splitlines()]; cases=[x for x in rows if x.get('event')=='case']
  if len(cases)!=60: raise RuntimeError(f'expected 60 cases, got {len(cases)}')
  log(f'verified result sha256={sha(out)} cases=60')
  arows=[json.loads(x) for x in base.read_text().splitlines()]; ac={x['id']:x for x in arows if x.get('event')=='case'}; bc={x['id']:x for x in cases}; ids=sorted(ac.keys()&bc.keys())
  pa=sum(bool(ac[i]['pass']) for i in ids); pb=sum(bool(bc[i]['pass']) for i in ids); print(f'overall base {pa}/{len(ids)}; FP8 {pb}/{len(ids)}')
  for cat in sorted({ac[i]['category'] for i in ids}):
   ci=[i for i in ids if ac[i]['category']==cat]; print(f'{cat}: base {sum(bool(ac[i]["pass"]) for i in ci)}/{len(ci)}; FP8 {sum(bool(bc[i]["pass"]) for i in ci)}/{len(ci)}')
  bf=[i for i in ids if ac[i]['pass'] and not bc[i]['pass']]; fb=[i for i in ids if not ac[i]['pass'] and bc[i]['pass']]; print('discordant base-pass/FP8-fail:',bf); print('discordant base-fail/FP8-pass:',fb)
  n=len(bf)+len(fb); k=min(len(bf),len(fb)); pval=min(1.0,2*sum(math.comb(n,j) for j in range(k+1))/2**n) if n else 1.0; print(f'McNemar exact two-sided p={pval:.8g}')
 finally:
  if active:
   for _ in range(3):
    try: log(cli(['stop','-s',session],25).strip())
    except Exception as e: log(f'stop retry: {e}')
    try:
     text=cli(['usage'],20); log(text.strip()); _,rate,count=usage_parse(text)
     if count==0 and rate==0: break
    except Exception as e: log(f'usage verification failed: {e}')
    time.sleep(2)
   else: raise RuntimeError('could not verify Active assignments: 0')
 return 0
if __name__=='__main__': raise SystemExit(main())
