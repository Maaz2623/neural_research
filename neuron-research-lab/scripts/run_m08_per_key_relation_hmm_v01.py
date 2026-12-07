"""Compare per-key relation HMMs with adaptive relational-memory baselines."""
from __future__ import annotations
import importlib.util,json,os,platform,statistics,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
exact=load('exact_likelihood_runner',Path('scripts/run_m08_exact_likelihood_adaptation_v01.py'))
previous=exact.previous;base=exact.base;MEMORY=exact.joint.CompressedExclusiveEventPosteriorMemoryV01
collapsed=load('collapsed_runner',Path('scripts/run_m08_collapsed_likelihood_bank_v01.py'))
arch=load('relation_hmm_arch',Path('architectures/experimental/per_key_relation_hmm_v01.py'))
def evaluate(cfg,profile,initial,method,events,snapshots):
 if method=='collapsed_bank_995':
  return collapsed.evaluate(cfg,profile,initial,method,events,snapshots)
 if method not in ('hmm_frozen_calibrated','hmm_known_schedule'):
  result=exact.evaluate(cfg,profile,initial,method,events,snapshots)
  return (*result,{})
 model=arch.PerKeyRelationHMMV01(cfg['subjects'],cfg['values'],initial['revision_probability'],initial['noise_probability'])
 scores={};seen=set()
 for i,(key,value) in enumerate(events):
  if method=='hmm_known_schedule':model.set_rates(*previous.schedule(profile,i,cfg['phase_updates']))
  model.observe(key,value);seen.add(key)
  if i+1 in snapshots:
   hits=[];seen_hits=[]
   for subject,target in snapshots[i+1]:
    ok=int(model.query(subject)==target);hits.append(ok)
    if subject in seen:seen_hits.append(ok)
   scores[i+1]={'accuracy':statistics.mean(hits),'seen_accuracy':statistics.mean(seen_hits) if seen_hits else None,'coverage':len(seen)/cfg['subjects']}
 return scores,{},model.state_bytes_estimate(),{'seen_keys':sum(model.seen)}
def stat(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs) if len(xs)>1 else 0.,'per_seed':xs}
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_per_key_relation_hmm_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
 validation=arch.validate_filter();methods=cfg['methods'];out={'config':cfg,'validation':validation,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'summary':{},'rate_traces':{}}
 calibration={}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];pool=[base.generate_static(cfg,s,e,profile['initial_revision'],profile['initial_noise'],sampling) for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])]
   calibration[cond]=base.estimate_rates(cfg,pool,.004)
 out['calibration']=calibration
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];initial=calibration[cond]
   acc={m:{str(cp):{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
   seen={m:{str(cp):{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
   times={m:[] for m in methods};states={m:[] for m in methods}
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=previous.generate(cfg,seed,ep,profile,sampling)
     for method in methods:
      start=time.perf_counter();scores,_,state,_=evaluate(cfg,profile,initial,method,events,snapshots)
      times[method].append(time.perf_counter()-start);states[method].append(state)
      for cp,result in scores.items():
       acc[method][str(cp)][seed].append(result['accuracy']);seen[method][str(cp)][seed].append(result['seen_accuracy'])
   out['summary'][cond]={}
   for method in methods:
    out['summary'][cond][method]={}
    for cp in cfg['checkpoint_updates']:
     cp=str(cp);out['summary'][cond][method][cp]={'accuracy':stat([statistics.mean(acc[method][cp][s]) for s in cfg['evaluation_seeds']]),'seen_accuracy':stat([statistics.mean(seen[method][cp][s]) for s in cfg['evaluation_seeds']])}
    out['summary'][cond][method]['median_seconds_per_episode']=statistics.median(times[method]);out['summary'][cond][method]['state_bytes_mean']=statistics.mean(states[method])
 cp=str(cfg['phase_updates']+cfg['predeclared_criteria']['checkpoint_updates_after_shift'])
 out['representation_diagnostic']={'purpose':'Exploratory representation diagnostic. Known-schedule model receives the generator rates at each phase, same schedule information as top2_phase_oracle.','primary_checkpoint':cp,'known_schedule_mean_accuracy':statistics.mean(out['summary'][c]['hmm_known_schedule'][cp]['accuracy']['mean'] for c in out['summary']),'phase_oracle_top2_mean_accuracy':statistics.mean(out['summary'][c]['top2_phase_oracle'][cp]['accuracy']['mean'] for c in out['summary']),'full_exact_bank_mean_accuracy':statistics.mean(out['summary'][c]['top2_exactbank_995'][cp]['accuracy']['mean'] for c in out['summary']),'frozen_calibrated_mean_accuracy':statistics.mean(out['summary'][c]['hmm_frozen_calibrated'][cp]['accuracy']['mean'] for c in out['summary']),'math_validation_passed':validation['passed']}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());raw=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':raw.relative_to(ROOT).as_posix(),'validation':validation,'representation_diagnostic':out['representation_diagnostic'],'accuracy':{c:{m:{cp:round(v[m][cp]['accuracy']['mean'],4) for cp in ['1536','2560','3072']} for m in methods} for c,v in out['summary'].items()},'runtime_state':{m:{'ms':round(statistics.mean(out['summary'][c][m]['median_seconds_per_episode'] for c in out['summary'])*1000,2),'bytes':round(statistics.mean(out['summary'][c][m]['state_bytes_mean'] for c in out['summary']))} for m in methods}},indent=2))
if __name__=='__main__':main()
