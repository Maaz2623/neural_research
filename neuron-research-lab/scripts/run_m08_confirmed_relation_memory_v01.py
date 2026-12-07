"""Benchmark confirmation-gated per-key relational writes."""
from __future__ import annotations
import importlib.util,json,os,platform,statistics,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
collapsed=load('collapsed_for_confirmation_gate',Path('scripts/run_m08_collapsed_likelihood_bank_v01.py'))
pruned=collapsed.previous;base=pruned.base;MEMORY=pruned.joint.CompressedExclusiveEventPosteriorMemoryV01
arch=load('confirmed_relation_arch',Path('architectures/experimental/confirmed_relation_memory_v01.py'))
def calibrate(cfg):
 initials={}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name']
   episodes=[base.generate_static(cfg,s,e,profile['initial_revision'],profile['initial_noise'],sampling) for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])]
   initials[cond]=base.estimate_rates(cfg,episodes,.004)
 return initials
def evaluate(cfg,profile,initial,method,events,snapshots):
 if not method.startswith('confirmation_gate_'):
  return collapsed.evaluate(cfg,profile,initial,method,events,snapshots)
 reps=int(method.rsplit('_',1)[1]);model=arch.ConfirmedRelationMemoryV01(cfg,initial,MEMORY,reps)
 scores={};traces={};seen=set();actions={'write':0,'pending':0,'hold':0,'commit':0};
 for i,(key,value) in enumerate(events):
  result=model.observe(key,value);actions[result['action']]+=1;seen.add(key);step=i+1
  if step%128==0:traces[step]=model.rates_estimate()
  if step in snapshots:
   all_hits=[];seen_hits=[]
   for subject,target in snapshots[step]:
    prediction=model.query(subject);hit=int(prediction==target);all_hits.append(hit)
    if subject in seen:seen_hits.append(hit)
   scores[step]={'accuracy':statistics.mean(all_hits),'seen_accuracy':statistics.mean(seen_hits) if seen_hits else None}
 diag={'actions':actions,'pending_unresolved':sum(bool(x) for x in model.pending_value),'commits':model.commits,
       'expired':model.expired,'replaced':model.replaced,'gated_fraction':model.gated/len(events)}
 return scores,traces,model.state_bytes_estimate(),diag
def stat(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs) if len(xs)>1 else 0.,'per_seed':xs}
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--config',default='experiment_configs/m08_confirmed_relation_memory_v01.json');cfg=json.loads((ROOT/p.parse_args().config).read_text(encoding='utf-8'))
 initials=calibrate(cfg);methods=cfg['methods'];cond=cfg['key_sampling'][0]['name']+'__'+cfg['profiles'][0]['name'];initial=initials[cond]
 # Exact control check on a stationary repeated relation that never requires a pending write.
 events=[(0,3)]*256;one=arch.ConfirmedRelationMemoryV01(cfg,initial,MEMORY,2);ref=collapsed.arch.CollapsedEventLikelihoodBank(cfg,initial,cfg['evidence_decay'],MEMORY)
 for i,(k,v) in enumerate(events):one.observe(k,v);ref.observe(k,v,i)
 validation={'events':len(events),'rate_error':max(abs(one.rates_estimate()[k]-ref.rates_estimate()[k]) for k in ('revision_probability','noise_probability')),
   'query_mismatches':sum(one.query(k)!=ref.query(k) for k in range(cfg['subjects'])),'passed':True}
 validation['passed']=validation['rate_error']<1e-10 and validation['query_mismatches']==0
 out={'config':cfg,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'validation':validation,'calibration':initials,'summary':{},'diagnostics':{},'rate_traces':{}}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   condition=sampling['name']+'__'+profile['name'];initial=initials[condition]
   accuracy={m:{str(cp):{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
   seen={m:{str(cp):{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
   times={m:[] for m in methods};states={m:[] for m in methods};diags={m:[] for m in methods};traces={}
   for seed in cfg['evaluation_seeds']:
    for episode in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=pruned.previous.generate(cfg,seed,episode,profile,sampling)
     for method in methods:
      start=time.perf_counter();scores,rate_trace,state,diag=evaluate(cfg,profile,initial,method,events,snapshots)
      times[method].append(time.perf_counter()-start);states[method].append(state);diags[method].append(diag)
      for cp,val in scores.items():accuracy[method][str(cp)][seed].append(val['accuracy']);seen[method][str(cp)][seed].append(val['seen_accuracy'])
      if method.startswith('confirmation_gate_'):
       for cp,rates in rate_trace.items():traces.setdefault(method,{}).setdefault(str(cp),[]).append(rates)
   out['summary'][condition]={}
   for method in methods:
    out['summary'][condition][method]={}
    for cp in cfg['checkpoint_updates']:
     cp=str(cp);out['summary'][condition][method][cp]={'accuracy':stat([statistics.mean(accuracy[method][cp][s]) for s in cfg['evaluation_seeds']]),
     'seen_accuracy':stat([statistics.mean(seen[method][cp][s]) for s in cfg['evaluation_seeds']])}
    out['summary'][condition][method]['median_seconds_per_episode']=statistics.median(times[method]);out['summary'][condition][method]['state_bytes_mean']=statistics.mean(states[method])
    if method.startswith('confirmation_gate_'):out['diagnostics'].setdefault(condition,{})[method]=diags[method]
   out['rate_traces'][condition]={m:{cp:{'revision':statistics.mean(x['revision_probability'] for x in vals),'noise':statistics.mean(x['noise_probability'] for x in vals)} for cp,vals in rows.items()} for m,rows in traces.items()}
 crit=cfg['predeclared_criteria'];primary=crit['primary_method'];cp=str(cfg['phase_updates']+crit['checkpoint_updates_after_shift'])
 noise_conds=[c for c in out['summary'] if 'noise_off_grid' in c];rev_conds=[c for c in out['summary'] if 'revision_off_grid' in c]
 noise_gain=sum(out['summary'][c][primary][cp]['accuracy']['mean']>=out['summary'][c]['collapsed_bank_995'][cp]['accuracy']['mean']+.01 for c in noise_conds)
 max_rev_loss=max((out['summary'][c]['collapsed_bank_995'][cp]['accuracy']['mean']-out['summary'][c][primary][cp]['accuracy']['mean'])*100 for c in rev_conds)
 state_ratio=max(out['summary'][c][primary]['state_bytes_mean']/out['summary'][c]['top2_frozen']['state_bytes_mean'] for c in out['summary'])
 time_ratio=max(out['summary'][c][primary]['median_seconds_per_episode']/out['summary'][c]['collapsed_bank_995']['median_seconds_per_episode'] for c in out['summary'])
 out['predeclared_criteria_check']={'noise_conditions_gain_1pp_over_collapsed':noise_gain,'max_revision_shift_accuracy_regression_pp':max_rev_loss,
   'max_state_multiple_frozen_top2':state_ratio,'max_runtime_multiple_collapsed':time_ratio,
   'passed':noise_gain>=crit['min_noise_conditions_gain_1pp_over_collapsed'] and max_rev_loss<=crit['max_revision_condition_regression_pp'] and state_ratio<=crit['max_state_multiple_frozen_top2'] and time_ratio<=crit['max_episode_time_multiple_collapsed'],'criteria':crit}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());raw=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
 result={'raw':raw.relative_to(ROOT).as_posix(),'validation':validation,'criteria':out['predeclared_criteria_check'],
  'accuracy':{c:{m:{cp:round(v[m][cp]['accuracy']['mean'],4) for cp in ['1536','2560','3072']} for m in methods} for c,v in out['summary'].items()},
  'runtime_state':{m:{'ms':round(statistics.mean(out['summary'][c][m]['median_seconds_per_episode'] for c in out['summary'])*1000,2),'bytes':round(statistics.mean(out['summary'][c][m]['state_bytes_mean'] for c in out['summary']))} for m in methods}}
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
