"""Scale comparison for serial, batched, sparse, and top-2 exclusive posteriors."""
from __future__ import annotations
import importlib.util,json,os,platform,random,statistics,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
arch=load('exclusive_posterior_arch',Path('architectures/experimental/per_key_exclusive_relation_posterior_v02.py'))
baseline=load('exact_baseline_runner',Path('scripts/run_m08_exact_likelihood_adaptation_v01.py'));joint=baseline.joint
def generate(scale,profile,seed):
 K=scale['subjects'];V=scale['values'];E=scale['events_per_phase'];rng=random.Random(seed*928371+K*101+V)
 truth=[rng.randrange(V) for _ in range(K)];blocks=[];snaps={};rates=profile['rates'];cp=E+512
 for phase,(r,n) in enumerate(rates):
  events=[]
  for _ in range(E):
   k=rng.randrange(K);u=rng.random()
   if u<r:
    z=rng.randrange(V-1);y=z+int(z>=truth[k]);truth[k]=y
   elif u<r+n:
    z=rng.randrange(V-1);y=z+int(z>=truth[k])
   else:y=truth[k]
   events.append((k,y))
   if phase==1 and len(events)==512:snaps['first_shift_plus512']=truth.copy()
  blocks.append(events)
 snaps['final']=truth.copy()
 return blocks,snaps
def set_top2_rates(model,r,n,V):
 model.r=r;model.n=n;model.c=1-r-n;model.rev=r/(V-1);model.noise=n/(V-1)
def evaluate(scale,profile,blocks,snaps,method):
 K=scale['subjects'];V=scale['values'];r0,n0=profile['rates'][0]
 if method=='dense_serial_f32':model=arch.DenseExclusiveRelationPosteriorV02(K,V,r0,n0,np.float32)
 elif method=='dense_batch_f32':model=arch.BatchedDenseExclusiveRelationPosteriorV01(K,V,r0,n0,np.float32)
 elif method=='dense_batch_f16':model=arch.BatchedDenseExclusiveRelationPosteriorV01(K,V,r0,n0,np.float16)
 elif method=='sparse_top4_direct':model=arch.DirectSparseExclusiveRelationPosteriorV02(K,V,r0,n0,4,np.float32)
 else:model=joint.CompressedExclusiveEventPosteriorMemoryV01(1,K,1,V,r0,n0,2)
 hits={};start=time.perf_counter();step=0
 def update(events):
  nonlocal step
  if method in ('dense_batch_f32','dense_batch_f16'):
   model.observe_phase([e[0] for e in events],[e[1] for e in events]);step+=len(events)
  else:
   for k,y in events:
    if method=='top2_phase_oracle':model.step({'kind':'observe','context':0,'subject':k,'relation':0,'value':y},step)
    else:model.observe(k,y)
    step+=1
 for phase,events in enumerate(blocks):
  r,n=profile['rates'][phase]
  if method=='top2_phase_oracle':set_top2_rates(model,r,n,V)
  else:model.set_rates(r,n)
  if phase==1:
   update(events[:512])
   predictions=[(model.step({'kind':'query','context':0,'subject':k,'relation':0},step+k) if method=='top2_phase_oracle' else model.query(k)) for k in range(K)]
   hits['first_shift_plus512']=sum(p==y for p,y in zip(predictions,snaps['first_shift_plus512']))/K
   update(events[512:])
  else:update(events)
 endpred=[(model.step({'kind':'query','context':0,'subject':k,'relation':0},step+k) if method=='top2_phase_oracle' else model.query(k)) for k in range(K)]
 hits['final']=sum(p==y for p,y in zip(endpred,snaps['final']))/K
 elapsed=time.perf_counter()-start;state=model.state_bytes_estimate()
 return hits,elapsed,state
def stats(vals):return {'mean':statistics.mean(vals),'sd':statistics.stdev(vals) if len(vals)>1 else 0.,'values':vals}
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--config',default='experiment_configs/m08_batched_exclusive_posterior_v05.json');cfg=json.loads((ROOT/p.parse_args().config).read_text(encoding='utf-8'))
 validation={'serial_batch_equivalence':arch.validate_batched_serial(),'sparse_topm_equivalence':arch.validate_sparse_against_reference(),'exclusive_formula':arch.validate_exclusive_filter()}
 out={'config':cfg,'validation':validation,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'results':{}}
 for scale in cfg['scales']:
  out['results'][scale['name']]={}
  for profile in cfg['profiles']:
   condition=profile['name'];records={m:[] for m in cfg['methods']}
   for seed in cfg['seeds']:
    blocks,snaps=generate(scale,profile,seed)
    # Preserve identical streams and run methods in a rotated order to reduce thermal/order bias.
    order=cfg['methods'][seed%len(cfg['methods']):]+cfg['methods'][:seed%len(cfg['methods'])]
    for method in order:
     hits,elapsed,state=evaluate(scale,profile,blocks,snaps,method)
     records[method].append({'seed':seed,**hits,'seconds':elapsed,'state_bytes':state,'events':sum(map(len,blocks)),'events_per_second':sum(map(len,blocks))/elapsed})
   out['results'][scale['name']][condition]={}
   for method,rows in records.items():
    out['results'][scale['name']][condition][method]={key:stats([r[key] for r in rows]) for key in ('first_shift_plus512','final','seconds','state_bytes','events_per_second')};out['results'][scale['name']][condition][method]['per_seed']=rows
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 compact={'raw':path.relative_to(ROOT).as_posix(),'validation':validation,'results':{scale:{c:{m:{'first_shift':round(v[m]['first_shift_plus512']['mean']*100,2),'final':round(v[m]['final']['mean']*100,2),'ms':round(v[m]['seconds']['mean']*1000,2),'state':round(v[m]['state_bytes']['mean']),'eps':round(v[m]['events_per_second']['mean'])} for m in cfg['methods']} for c,v in rows.items()} for scale,rows in out['results'].items()}}
 print(json.dumps(compact,indent=2))
if __name__=='__main__':main()
