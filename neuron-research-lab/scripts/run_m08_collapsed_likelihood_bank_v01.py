"""Off-grid repeated-shift evaluation of a collapsed event-likelihood bank."""
from __future__ import annotations
import importlib.util,json,os,platform,statistics,sys,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
previous=load('pruned_bank_cycle',Path('scripts/run_m08_pruned_likelihood_bank_v01.py'))
arch=load('collapsed_arch',Path('architectures/experimental/collapsed_event_likelihood_bank_v01.py'))
base=previous.base

def validate_predictive_formula():
 V=7;p=np.asarray([.02,.11,.05,.4,.07,.2,.15],dtype=np.float64);y=3;r=.27;n=.42;c=1-r-n;a=r/(V-1);b=n/(V-1)
 # Explicitly sum every prior latent state and all mutually exclusive event paths yielding observation y.
 explicit=sum(p[z]*((c if z==y else 0.)+(a if z!=y else 0.)+(b if z!=y else 0.)) for z in range(V))
 compact=p[y]*c+(1-p[y])*(r+n)/(V-1)
 return {'explicit_probability':float(explicit),'compact_probability':float(compact),'absolute_error':float(abs(explicit-compact)),'passed':bool(abs(explicit-compact)<1e-12)}

def evaluate(cfg,profile,initial,method,events,snapshots):
 if method.startswith('collapsed_bank_'):
  decay={'995':.995,'999':.999,'9995':.9995}[method.rsplit('_',1)[1]]
  mem=arch.CollapsedEventLikelihoodBank(cfg,initial,decay,previous.joint.CompressedExclusiveEventPosteriorMemoryV01)
  scores={};traces={};seen=set()
  for i,(key,value) in enumerate(events):
   mem.observe(key,value,i);seen.add(key)
   if (i+1)%128==0:traces[i+1]=mem.rates_estimate()
   if i+1 in snapshots:
    hit=[];seen_hit=[]
    for subject,target in snapshots[i+1]:
     pred=mem.query(subject);ok=int(pred==target);hit.append(ok)
     if subject in seen:seen_hit.append(ok)
    scores[i+1]={'accuracy':statistics.mean(hit),'seen_accuracy':statistics.mean(seen_hit) if seen_hit else None,'coverage':len(seen)/cfg['subjects']}
  return scores,traces,mem.state_bytes_estimate(),{}
 return previous.evaluate(cfg,profile,initial,method,events,snapshots)

def stat(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs),'per_seed':xs}
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_collapsed_likelihood_bank_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text())
 validation=validate_predictive_formula();methods=cfg['methods'];out={'config':cfg,'validation':validation,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'calibration':{},'summary':{},'rate_traces':{}}
 cal={}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];pool=[base.generate_static(cfg,s,e,profile['initial_revision'],profile['initial_noise'],sampling) for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])]
   est=base.estimate_rates(cfg,pool,.004);cal[cond]=est;out['calibration'][cond]={'true':{'revision':profile['initial_revision'],'noise':profile['initial_noise']},'estimated':est}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];initial=cal[cond]
   store={m:{cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods};seen={m:{cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods};coverage={cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']};times={m:[] for m in methods};states={m:[] for m in methods};rd={}
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=previous.previous.generate(cfg,seed,ep,profile,sampling)
     for method in methods:
      t=time.perf_counter();scores,traces,state,_=evaluate(cfg,profile,initial,method,events,snapshots);times[method].append(time.perf_counter()-t);states[method].append(state)
      for cp,v in scores.items():
       store[method][cp][seed].append(v['accuracy']);seen[method][cp][seed].append(v['seen_accuracy'])
       if method=='last_write':coverage[cp][seed].append(v['coverage'])
      for cp,rates in traces.items():
       x=rd.setdefault(method,{}).setdefault(str(cp),{'r':{s:[] for s in cfg['evaluation_seeds']},'n':{s:[] for s in cfg['evaluation_seeds']}})
       x['r'][seed].append(rates['revision_probability']);x['n'][seed].append(rates['noise_probability'])
   out['summary'][cond]={}
   for method in methods:
    out['summary'][cond][method]={}
    for cp in cfg['checkpoint_updates']:
     out['summary'][cond][method][str(cp)]={'accuracy':stat([statistics.mean(store[method][cp][s]) for s in cfg['evaluation_seeds']]),'seen_accuracy':stat([statistics.mean(seen[method][cp][s]) for s in cfg['evaluation_seeds']]),'coverage_mean':statistics.mean([statistics.mean(coverage[cp][s]) for s in cfg['evaluation_seeds']])}
    out['summary'][cond][method]['median_seconds_per_episode']=statistics.median(times[method]);out['summary'][cond][method]['state_bytes_mean']=statistics.mean(states[method])
   out['rate_traces'][cond]={m:{cp:{'revision':previous.available_stat(v['r']),'noise':previous.available_stat(v['n'])} for cp,v in bytime.items()} for m,bytime in rd.items()}
 crit=cfg['predeclared_criteria'];cp=str(cfg['phase_updates']+crit['first_shift_plus_updates']);within=gain=0;state_ratio=time_ratio=0
 for cond in out['summary']:
  primary='collapsed_bank_995';a=out['summary'][cond][primary][cp]['accuracy']['mean'];full=out['summary'][cond]['full_exact_bank_995'][cp]['accuracy']['mean'];window=out['summary'][cond]['top2_window_512_128'][cp]['accuracy']['mean']
  within+=int(a>=full-crit['accuracy_gap_to_full_bank_pp']/100);gain+=int(a>=window+.01)
  state_ratio=max(state_ratio,out['summary'][cond][primary]['state_bytes_mean']/out['summary'][cond]['top2_frozen']['state_bytes_mean'])
  time_ratio=max(time_ratio,out['summary'][cond][primary]['median_seconds_per_episode']/out['summary'][cond]['top2_window_512_128']['median_seconds_per_episode'])
 out['predeclared_criteria_check']={'primary_within_3pp_full_bank_conditions':within,'primary_gain_1pp_over_window_conditions':gain,'primary_max_state_multiple_of_top2':state_ratio,'primary_max_time_multiple_of_window':time_ratio,'passed':within>=crit['min_conditions_within_full_bank_gap'] and gain>=crit['min_conditions_gain_1pp_over_window'] and state_ratio<=crit['max_state_multiple_of_single_top2'] and time_ratio<=crit['max_episode_time_multiple_of_window'],'criteria':crit}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 compact={'raw':path.relative_to(ROOT).as_posix(),'validation':validation,'criteria':out['predeclared_criteria_check'],'accuracy':{c:{m:{cp:round(out['summary'][c][m][cp]['accuracy']['mean'],4) for cp in ['1536','2560','3072']} for m in methods} for c in out['summary']},'runtime_state':{m:{'ms':round(statistics.mean(out['summary'][c][m]['median_seconds_per_episode'] for c in out['summary'])*1000,2),'bytes':round(statistics.mean(out['summary'][c][m]['state_bytes_mean'] for c in out['summary']))} for m in methods}}
 print(json.dumps(compact,indent=2))
if __name__=='__main__':main()
