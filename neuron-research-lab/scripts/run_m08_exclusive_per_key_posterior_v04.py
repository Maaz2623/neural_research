"""Rerun per-key posterior benchmark with the generator's exclusive-event semantics."""
from __future__ import annotations
import importlib.util,json,os,platform,statistics,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
exact=load('exact_likelihood_runner',Path('scripts/run_m08_exact_likelihood_adaptation_v01.py'));previous=exact.previous;base=exact.base
collapsed=load('collapsed_runner',Path('scripts/run_m08_collapsed_likelihood_bank_v01.py'))
arch=load('exclusive_per_key_arch',Path('architectures/experimental/per_key_exclusive_relation_posterior_v02.py'))
MEMORY=exact.joint.CompressedExclusiveEventPosteriorMemoryV01
def validate_against_reference():
 dense=arch.DenseExclusiveRelationPosteriorV02(4,11,.1,.15);ref=exact.joint.ExclusiveEventPosteriorMemoryV02(1,4,1,11,.1,.15)
 mx=0.;mismatch=0;rng=np.random.default_rng(441)
 for i in range(600):
  r,n=((.1,.15),(.32,.2),(.27,.42))[i//200];k=int(rng.integers(4));y=int(rng.integers(11));dense.set_rates(r,n);ref.r=r;ref.n=n;ref.c=1-r-n
  dense.observe(k,y);ref.step({'kind':'observe','context':0,'subject':k,'relation':0,'value':y},i)
  for q in range(4):
   if ref.seen[q]:
    rp=np.asarray(ref.posterior[q*11:(q+1)*11],dtype=np.float32);mx=max(mx,float(np.max(np.abs(rp-dense.posterior(q)))));mismatch+=int(int(np.argmax(rp))!=dense.query(q))
 return {'events':600,'max_posterior_error_vs_exact_exclusive_filter':mx,'query_mismatches':mismatch,'passed':mx<2e-6 and mismatch==0}
def evaluate(cfg,profile,initial,method,events,snapshots):
 if method=='exclusive_full_frozen_calibrated':r0,n0=initial['revision_probability'],initial['noise_probability'];top=None;dtype=np.float32
 elif method=='exclusive_full_known_schedule':r0,n0=profile['rates'][0];top=None;dtype=np.float32
 elif method=='exclusive_sparse_top4_known_schedule':r0,n0=profile['rates'][0];top=4;dtype=np.float32
 elif method=='collapsed_bank_995':return collapsed.evaluate(cfg,profile,initial,method,events,snapshots)
 else:return (*exact.evaluate(cfg,profile,initial,method,events,snapshots),{})
 if top is None:model=arch.DenseExclusiveRelationPosteriorV02(cfg['subjects'],cfg['values'],r0,n0,dtype)
 else:model=arch.DirectSparseExclusiveRelationPosteriorV02(cfg['subjects'],cfg['values'],r0,n0,top,dtype)
 scores={};seen=set()
 for i,(key,value) in enumerate(events):
  if method!='exclusive_full_frozen_calibrated':model.set_rates(*previous.schedule(profile,i,cfg['phase_updates']))
  model.observe(key,value);seen.add(key)
  if i+1 in snapshots:
   hits=[];seen_hits=[]
   for subject,target in snapshots[i+1]:
    hit=int(model.query(subject)==target);hits.append(hit)
    if subject in seen:seen_hits.append(hit)
   scores[i+1]={'accuracy':statistics.mean(hits),'seen_accuracy':statistics.mean(seen_hits) if seen_hits else None}
 return scores,{},model.state_bytes_estimate(),{}
def stat(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs) if len(xs)>1 else 0.,'per_seed':xs}
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_exclusive_per_key_posterior_v04.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
 validation={'exclusive_dense':validate_against_reference(),'sparse_compression':arch.validate_sparse_against_reference()};methods=cfg['methods'];out={'config':cfg,'validation':validation,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'summary':{}}
 cal={}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];pool=[base.generate_static(cfg,s,e,profile['initial_revision'],profile['initial_noise'],sampling) for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])];cal[cond]=base.estimate_rates(cfg,pool,.004)
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];initial=cal[cond]
   acc={m:{str(cp):{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods};seen={m:{str(cp):{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods};times={m:[] for m in methods};states={m:[] for m in methods}
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=previous.generate(cfg,seed,ep,profile,sampling)
     for method in methods:
      start=time.perf_counter();scores,_,state,_=evaluate(cfg,profile,initial,method,events,snapshots);times[method].append(time.perf_counter()-start);states[method].append(state)
      for cp,row in scores.items():acc[method][str(cp)][seed].append(row['accuracy']);seen[method][str(cp)][seed].append(row['seen_accuracy'])
   out['summary'][cond]={}
   for method in methods:
    out['summary'][cond][method]={}
    for cp in cfg['checkpoint_updates']:
     cp=str(cp);out['summary'][cond][method][cp]={'accuracy':stat([statistics.mean(acc[method][cp][s]) for s in cfg['evaluation_seeds']]),'seen_accuracy':stat([statistics.mean(seen[method][cp][s]) for s in cfg['evaluation_seeds']])}
    out['summary'][cond][method]['median_seconds_per_episode']=statistics.median(times[method]);out['summary'][cond][method]['state_bytes_mean']=statistics.mean(states[method])
 cp='1536';out['diagnostic']={'rate_privilege':'exclusive_full_known_schedule and exclusive_sparse_top4_known_schedule receive true rates by phase; compare only to top2_phase_oracle as a representation diagnostic.','mean_accuracy':{m:statistics.mean(out['summary'][c][m][cp]['accuracy']['mean'] for c in out['summary']) for m in methods},'mean_state_bytes':{m:statistics.mean(out['summary'][c][m]['state_bytes_mean'] for c in out['summary']) for m in methods},'mean_runtime_ms':{m:1000*statistics.mean(out['summary'][c][m]['median_seconds_per_episode'] for c in out['summary']) for m in methods}}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());raw=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':raw.relative_to(ROOT).as_posix(),'validation':validation,'diagnostic':out['diagnostic'],'per_condition':{c:{m:round(v[m][cp]['accuracy']['mean']*100,3) for m in methods} for c,v in out['summary'].items()}},indent=2))
if __name__=='__main__':main()
