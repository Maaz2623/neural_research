"""Compare online memory rules for persistent revisions vs transient noise."""
from __future__ import annotations
import csv,importlib.util,json,platform,random,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('memories',ROOT/'architectures/experimental/event_driven_relational_v02.py');mm=importlib.util.module_from_spec(spec);spec.loader.exec_module(mm)
def stat(x):return {'mean':statistics.mean(x),'sd':statistics.stdev(x),'per_seed':x}
def episode(cfg,seed,index,profile):
 rng=random.Random(seed*891011+index*37);truth=[rng.randrange(cfg['values']) for _ in range(cfg['subjects'])];events=[];ever_revised=set();last_noise=set()
 for step in range(cfg['updates_per_episode']):
  key=rng.randrange(cfg['subjects']);u=rng.random();pr=profile['revision_probability'];pn=profile['noise_probability']
  if u<pr:
   old=truth[key];v=rng.randrange(cfg['values']-1);v+=int(v>=old);truth[key]=v;observed=v;ever_revised.add(key);is_noise=False
  elif u<pr+pn:
   observed=rng.randrange(cfg['values']-1);observed+=int(observed>=truth[key]);is_noise=True
  else:observed=truth[key];is_noise=False
  events.append((key,observed,is_noise));last_noise.discard(key)
  if is_noise:last_noise.add(key)
 queries=[(k,v) for k,v in enumerate(truth)]
 return events,queries,ever_revised,last_noise
def make_mem(method,cfg,profile):
 if method=='last_write':return mm.LastWriteRelationalMemory()
 if method=='brn_sparse_v11':return mm.AdaptiveSparseBayesianRelationalNeuronV11(1,cfg['subjects'],1,cfg['values'],profile['revision_probability'],profile['noise_probability'],.0005)
 if method=='event_confirm_threshold_2':return mm.EventDrivenRelationalNeuronV04(1,cfg['subjects'],1,2,cfg['event_memory']['evidence_window'])
 if method=='event_confirm_threshold_3':return mm.EventDrivenRelationalNeuronV04(1,cfg['subjects'],1,3,cfg['event_memory']['evidence_window'])
 if method=='adaptive_event_v09':return mm.AdaptiveEventMemoryV09(1,cfg['subjects'],1,cfg['values'],cfg['event_memory']['evidence_window'],profile['revision_probability'],profile['noise_probability'],cfg['event_memory']['forgetting'])
 raise ValueError(method)
def run_episode(cfg,profile,method,events,queries):
 mem=make_mem(method,cfg,profile);t=time.perf_counter()
 for step,(key,value,_) in enumerate(events):
  e={'kind':'observe','context':0,'subject':key,'relation':0,'value':value}
  if method=='last_write':mem.observe(e)
  else:mem.step(e,step)
 elapsed=time.perf_counter()-t;pred=[]
 for key,target in queries:
  e={'kind':'query','context':0,'subject':key,'relation':0}
  pred.append(mem.query(e) if method=='last_write' else mem.step(e,len(events)+key))
 return {'correct':[int(p==target) for p,(_,target) in zip(pred,queries)],'predictions':pred,'update_seconds':elapsed,'state_bytes':mem.state_bytes_estimate(),'writes':getattr(mem,'writes',None)}
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_event_confirm_memory_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text());raw={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform()},'episodes':[],'summary':{},'paired':{}}
 for prof in cfg['profiles']:
  per={m:{s:[] for s in cfg['seeds']} for m in cfg['methods']};meta={m:[] for m in cfg['methods']};categories={m:{'unchanged_clean':[],'revised_clean':[],'noisy_final':[],'unseen':[]} for m in cfg['methods']}
  for seed in cfg['seeds']:
   for ep in range(cfg['episodes_per_seed_profile']):
    events,queries,revised,noisy=episode(cfg,seed,ep,prof);seen={k for k,_,_ in events};
    for method in cfg['methods']:
     out=run_episode(cfg,prof,method,events,queries);acc=statistics.mean(out['correct']);per[method][seed].append(acc);meta[method].append((out['update_seconds'],out['state_bytes']))
     for i,(key,target) in enumerate(queries):
      group='unseen' if key not in seen else 'noisy_final' if key in noisy else 'revised_clean' if key in revised else 'unchanged_clean';categories[method][group].append(out['correct'][i])
     raw['episodes'].append({'profile':prof['name'],'seed':seed,'episode':ep,'method':method,'accuracy':acc,'update_seconds':out['update_seconds'],'state_bytes':out['state_bytes'],'writes':out['writes']})
  raw['summary'][prof['name']]={};
  for method in cfg['methods']:
   sm={s:statistics.mean(vals) for s,vals in per[method].items()};times=[x[0] for x in meta[method]];states=[x[1] for x in meta[method]]
   raw['summary'][prof['name']][method]={'accuracy':stat(list(sm.values())),'update_seconds_per_episode_mean':statistics.mean(times),'state_bytes_mean':statistics.mean(states),'categories':{g:{'n':len(v),'accuracy':statistics.mean(v) if v else None} for g,v in categories[method].items()}}
  lw={s:statistics.mean(per['last_write'][s]) for s in cfg['seeds']};raw['paired'][prof['name']]={}
  for method in cfg['methods']:
   if method=='last_write':continue
   diff=[statistics.mean(per[method][s])-lw[s] for s in cfg['seeds']];raw['paired'][prof['name']][f'{method}_minus_last_write']=stat(diff)
 raw['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());high=raw['paired']['high_noise_balanced_revision']['event_confirm_threshold_2_minus_last_write'];clean=raw['paired']['low_noise_balanced_revision']['event_confirm_threshold_2_minus_last_write'];crit=cfg['criterion'];wins=sum(x>0 for x in high['per_seed']);raw['criterion_met']=bool(high['mean']>=crit['high_noise_min_gain'] and wins>=crit['high_noise_min_positive_seeds'] and clean['mean']>=crit['low_noise_min_gain']);raw['criterion_check']={'high_noise_gain':high['mean'],'high_noise_positive_seeds':wins,'low_noise_gain':clean['mean'],'passed':raw['criterion_met'],'predeclared':crit}
 stamp=time.strftime('%Y%m%d_%H%M%S');rawp=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";rawp.write_text(json.dumps(raw,indent=2),encoding='utf-8');print(json.dumps({'raw':str(rawp.relative_to(ROOT)),'criterion':raw['criterion_check'],'summary':raw['summary'],'paired':raw['paired']},indent=2))
if __name__=='__main__':main()
