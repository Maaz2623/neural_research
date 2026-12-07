"""Compression sweep for per-key Bayesian relation posteriors."""
from __future__ import annotations
import importlib.util,json,os,platform,statistics,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
exact=load('exact_likelihood_runner',Path('scripts/run_m08_exact_likelihood_adaptation_v01.py'));previous=exact.previous;base=exact.base
arch=load('relation_hmm_compression_arch',Path('architectures/experimental/per_key_relation_hmm_v01.py'))
def evaluate(cfg,profile,initial,method,events,snapshots):
 if method not in ('hmm_fp32_known','hmm_fp16_known','hmm_top8_known','hmm_top4_known','hmm_top4_direct_known'):
  result=exact.evaluate(cfg,profile,initial,method,events,snapshots);return (*result,{})
 dtype=np.float16 if method=='hmm_fp16_known' else np.float32
 top_m={'hmm_top8_known':8,'hmm_top4_known':4,'hmm_top4_direct_known':4}.get(method)
 cls=arch.DirectSparseRelationHMMV02 if method=='hmm_top4_direct_known' else arch.PerKeyRelationHMMV01
 model=cls(cfg['subjects'],cfg['values'],*profile['rates'][0],dtype=dtype,top_m=top_m)
 scores={};seen=set()
 for i,(key,value) in enumerate(events):
  model.set_rates(*previous.schedule(profile,i,cfg['phase_updates']));model.observe(key,value);seen.add(key)
  if i+1 in snapshots:
   hits=[];seen_hits=[]
   for subject,target in snapshots[i+1]:
    hit=int(model.query(subject)==target);hits.append(hit)
    if subject in seen:seen_hits.append(hit)
   scores[i+1]={'accuracy':statistics.mean(hits),'seen_accuracy':statistics.mean(seen_hits) if seen_hits else None}
 return scores,{},model.state_bytes_estimate(),{'dtype':str(model.dtype),'top_m':model.top_m}
def stat(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs) if len(xs)>1 else 0.,'per_seed':xs}
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_per_key_relation_hmm_direct_sparse_v03.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
 validation={'filter':arch.validate_filter(),'direct_sparse':arch.validate_direct_sparse()};methods=cfg['methods'];out={'config':cfg,'validation':validation,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'summary':{}}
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
 cp='1536';out['diagnostic']={'purpose':'Known-rate posterior compression diagnostic; all HMM variants receive exact phase rates.','mean_accuracy':{m:statistics.mean(out['summary'][c][m][cp]['accuracy']['mean'] for c in out['summary']) for m in methods},'mean_state_bytes':{m:statistics.mean(out['summary'][c][m]['state_bytes_mean'] for c in out['summary']) for m in methods},'mean_runtime_ms':{m:1000*statistics.mean(out['summary'][c][m]['median_seconds_per_episode'] for c in out['summary']) for m in methods}}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());raw=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':raw.relative_to(ROOT).as_posix(),'validation':validation,'diagnostic':out['diagnostic'],'per_condition':{c:{m:round(v[m][cp]['accuracy']['mean']*100,3) for m in methods} for c,v in out['summary'].items()}},indent=2))
if __name__=='__main__':main()
