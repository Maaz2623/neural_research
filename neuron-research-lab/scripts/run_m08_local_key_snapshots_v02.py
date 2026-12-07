"""Evaluate per-key event-triggered snapshots against M08 controls."""
from __future__ import annotations
import importlib.util,json,math,os,platform,statistics,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
collapsed=load('collapsed_bank_for_local',Path('scripts/run_m08_collapsed_likelihood_bank_v01.py'))
pruned=collapsed.previous;base=pruned.base;MEMORY=pruned.joint.CompressedExclusiveEventPosteriorMemoryV01
arch=load('local_snapshot_arch',Path('architectures/experimental/local_key_snapshot_memory_v02.py'))

def calibrate(cfg):
 initials={};meta={}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name']
   episodes=[base.generate_static(cfg,s,e,profile['initial_revision'],profile['initial_noise'],sampling)
             for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])]
   initial=base.estimate_rates(cfg,episodes,.004);initials[cond]=initial;episode_jumps=[];n_events=0;count_deltas=0
   stationary_profile=dict(profile);stationary_profile['rates']=[[profile['initial_revision'],profile['initial_noise']]]*3
   for seed in cfg['calibration_seeds']:
    for ep in range(cfg['calibration_episodes_per_seed']):
     events,_=pruned.previous.generate(cfg,seed,ep,stationary_profile,sampling);events=events[:cfg['phase_updates']]
     model=collapsed.arch.CollapsedEventLikelihoodBank(cfg,initial,cfg['evidence_decay'],MEMORY)
     key_losses=[[] for _ in range(cfg['subjects'])]
     for key,value in events:
      py=model._p_observed_under_shared_state(key,value);rates=model.rates_estimate();r=rates['revision_probability'];n=rates['noise_probability']
      p=max(py*(1-r-n)+(1-py)*(r+n)/(cfg['values']-1),1e-300)
      key_losses[key].append(-math.log(p));model.observe(key,value);n_events+=1
     by_key={};block=cfg['local_block_size']
     for key,losses in enumerate(key_losses):
      means=[statistics.mean(losses[i:i+block]) for i in range(0,len(losses)-block+1,block)]
      ds=[b-a for a,b in zip(means,means[1:])];count_deltas+=len(ds)
      if ds:by_key[key]=ds
     episode_jumps.append(by_key)
   candidates=sorted(set(v for episode in episode_jumps for ds in episode.values() for v in ds if v>0))
   threshold=0.
   if candidates:
    for candidate in candidates+[candidates[-1]+1e-6]:
     counts=[]
     for episode in episode_jumps:
      branches=0
      for ds in episode.values():
       last=-cfg['local_branch_cooldown']
       for j,jump in enumerate(ds):
        local_count=(j+2)*cfg['local_block_size']
        if jump>candidate and local_count-last>=cfg['local_branch_cooldown']:
         branches+=1;last=local_count
      counts.append(branches)
     if statistics.mean(counts)<=cfg['calibration_false_branch_budget']:
      threshold=float(candidate);break
   calibration_false=[]
   for episode in episode_jumps:
    count=0
    for ds in episode.values():
     last=-cfg['local_branch_cooldown']
     for j,jump in enumerate(ds):
      local_count=(j+2)*cfg['local_block_size']
      if jump>threshold and local_count-last>=cfg['local_branch_cooldown']:count+=1;last=local_count
    calibration_false.append(count)
   meta[cond]={'initial_rates':initial,'stationary_local_loss_jump_threshold':threshold,
     'calibration_events':n_events,'calibration_local_block_deltas':count_deltas,
     'calibration_false_branches_mean':statistics.mean(calibration_false),'calibration_false_branches_per_episode':calibration_false,
     'false_branch_budget':cfg['calibration_false_branch_budget'],'local_block_size':cfg['local_block_size']}
 return initials,meta

def evaluate(cfg,profile,initial,threshold,method,events,snapshots):
 if not method.startswith('local_snapshots_'):
  return collapsed.evaluate(cfg,profile,initial,method,events,snapshots)
 cap=int(method.rsplit('_',1)[1]);model=arch.LocalKeySnapshotMemoryV02(cfg,initial,MEMORY,cap,threshold)
 scores={};traces={};seen=set()
 for i,(key,value) in enumerate(events):
  model.observe(key,value);seen.add(key);step=i+1
  if step%128==0:traces[step]=model.memory.rates_estimate()
  if step in snapshots:
   hits=[];seen_hits=[]
   for subject,target in snapshots[step]:
    prediction=model.query(subject);hit=int(prediction==target);hits.append(hit)
    if subject in seen:seen_hits.append(hit)
   scores[step]={'accuracy':statistics.mean(hits),'seen_accuracy':statistics.mean(seen_hits) if seen_hits else None,'coverage':len(seen)/cfg['subjects']}
 diag={'branch_count':len(model.branches),'pre_first_shift_snapshots':sum(x['update']<=cfg['phase_updates'] for x in model.branches),
       'branches':model.branches,'keys_with_snapshots':sum(bool(x) for x in model.snap_count),
       'max_snapshots_on_key':max(model.snap_count,default=0)}
 return scores,traces,model.state_bytes_estimate(),diag

def stat(vals):return {'mean':statistics.mean(vals),'sd':statistics.stdev(vals) if len(vals)>1 else 0.0,'per_seed':vals}
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_local_key_snapshots_v02.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
 initials,calibration=calibrate(cfg);methods=cfg['methods']
 validation_condition=cfg['key_sampling'][0]['name']+'__'+cfg['profiles'][0]['name'];initial=initials[validation_condition]
 ev,_=pruned.previous.generate(cfg,cfg['calibration_seeds'][0],0,cfg['profiles'][0],cfg['key_sampling'][0])
 clone=arch.LocalKeySnapshotMemoryV02(cfg,initial,MEMORY,0,0.);ref=collapsed.arch.CollapsedEventLikelihoodBank(cfg,initial,cfg['evidence_decay'],MEMORY)
 for i,(key,value) in enumerate(ev[:256]):clone.observe(key,value);ref.observe(key,value,i)
 validation={'events':256,'rate_error':max(abs(clone.memory.rates_estimate()[k]-ref.rates_estimate()[k]) for k in ('revision_probability','noise_probability')),
  'query_mismatches':sum(clone.query(k)!=ref.query(k) for k in range(cfg['subjects'])),'passed':True}
 validation['passed']=validation['rate_error']<1e-10 and validation['query_mismatches']==0
 out={'config':cfg,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},
      'validation':validation,'calibration':calibration,'summary':{},'diagnostics':{},'rate_traces':{}}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];initial=initials[cond];threshold=calibration[cond]['stationary_local_loss_jump_threshold']
   acc={m:{str(cp):{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
   seen={m:{str(cp):{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
   times={m:[] for m in methods};states={m:[] for m in methods};diags={m:[] for m in methods};rates={}
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=pruned.previous.generate(cfg,seed,ep,profile,sampling)
     for method in methods:
      start=time.perf_counter();sc,tr,st,dg=evaluate(cfg,profile,initial,threshold,method,events,snapshots)
      times[method].append(time.perf_counter()-start);states[method].append(st);diags[method].append(dg)
      for cp,val in sc.items():acc[method][str(cp)][seed].append(val['accuracy']);seen[method][str(cp)][seed].append(val['seen_accuracy'])
      if method.startswith('local_snapshots_'):
       for cp,x in tr.items():rates.setdefault(method,{}).setdefault(str(cp),[]).append(x)
   out['summary'][cond]={}
   for method in methods:
    out['summary'][cond][method]={}
    for cp in cfg['checkpoint_updates']:
     cp=str(cp)
     accuracies=[statistics.mean(acc[method][cp][seed]) for seed in cfg['evaluation_seeds']]
     seen_values=[statistics.mean(seen[method][cp][seed]) for seed in cfg['evaluation_seeds']]
     out['summary'][cond][method][cp]={'accuracy':stat(accuracies),'seen_accuracy':stat(seen_values)}
    out['summary'][cond][method]['median_seconds_per_episode']=statistics.median(times[method]);out['summary'][cond][method]['state_bytes_mean']=statistics.mean(states[method])
    if method.startswith('local_snapshots_'):out['diagnostics'].setdefault(cond,{})[method]=diags[method]
   out['rate_traces'][cond]={m:{cp:{'revision':statistics.mean(v['revision_probability'] for v in xs),'noise':statistics.mean(v['noise_probability'] for v in xs)} for cp,xs in bytime.items()} for m,bytime in rates.items()}
 crit=cfg['predeclared_criteria'];primary=crit['primary_method'];cp=str(cfg['phase_updates']+crit['checkpoint_updates_after_shift'])
 gain=within=0
 for cond,row in out['summary'].items():
  a=row[primary][cp]['accuracy']['mean'];gain+=int(a>=row['collapsed_bank_995'][cp]['accuracy']['mean']+.01)
  within+=int(a>=row['top2_window_512_128'][cp]['accuracy']['mean']-.03)
 sr=max(out['summary'][c][primary]['state_bytes_mean']/out['summary'][c]['top2_frozen']['state_bytes_mean'] for c in out['summary'])
 tr=max(out['summary'][c][primary]['median_seconds_per_episode']/out['summary'][c]['collapsed_bank_995']['median_seconds_per_episode'] for c in out['summary'])
 pre=[d['pre_first_shift_snapshots'] for c in out['diagnostics'] for d in out['diagnostics'][c][primary]];pre_mean=statistics.mean(pre) if pre else 0
 out['predeclared_criteria_check']={'conditions_gain_1pp_over_collapsed':gain,'conditions_within_3pp_window':within,'max_state_multiple_frozen_top2':sr,'max_runtime_multiple_collapsed':tr,'mean_pre_shift_snapshots_per_episode':pre_mean,
   'passed':gain>=crit['min_conditions_gain_1pp_over_collapsed'] and within>=crit['min_conditions_within_3pp_window'] and sr<=crit['max_state_multiple_of_frozen_top2'] and tr<=crit['max_episode_time_multiple_of_collapsed'] and pre_mean<=crit['max_mean_pre_shift_snapshots_per_episode'],'criteria':crit}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());raw=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
 result={'raw':raw.relative_to(ROOT).as_posix(),'validation':validation,'criteria':out['predeclared_criteria_check'],
  'accuracy':{c:{m:{k:round(v[m][k]['accuracy']['mean'],4) for k in ['1536','2560','3072']} for m in methods} for c,v in out['summary'].items()},
  'runtime_state':{m:{'ms':round(statistics.mean(out['summary'][c][m]['median_seconds_per_episode'] for c in out['summary'])*1000,2),'bytes':round(statistics.mean(out['summary'][c][m]['state_bytes_mean'] for c in out['summary']))} for m in methods}}
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
