"""Zipf-key robustness test with paired seeds and repeated interleaved timings."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time,os,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
brn=load('brn_module',Path('architectures/experimental/event_driven_relational_v02.py'))
exact=load('exact_module',Path('architectures/experimental/exact_event_posterior_memory_v01.py'))
fast=load('fast_compressed',Path('architectures/experimental/compressed_event_posterior_memory_v03.py'))

def episode(cfg,seed,index,profile):
 rng=random.Random(seed*891011+index*37);v=cfg['values'];n=cfg['subjects'];truth=[rng.randrange(v) for _ in range(n)]
 weights=[(k+1)**(-cfg['key_sampling']['alpha']) for k in range(n)]
 events=[];revised=set();last_noise=set()
 for _ in range(cfg['updates_per_episode']):
  key=rng.choices(range(n),weights=weights,k=1)[0];u=rng.random();r=profile['revision_probability'];noise=profile['noise_probability']
  if u<r:
   old=truth[key];z=rng.randrange(v-1);new=z+int(z>=old);truth[key]=new;observed=new;revised.add(key);is_noise=False
  elif u<r+noise:
   z=rng.randrange(v-1);observed=z+int(z>=truth[key]);is_noise=True
  else:observed=truth[key];is_noise=False
  events.append((key,observed,is_noise));last_noise.discard(key)
  if is_noise:last_noise.add(key)
 return events,list(enumerate(truth)),revised,last_noise

def make(m,cfg,p):
 args=(1,cfg['subjects'],1,cfg['values'])
 if m=='last_write':return brn.LastWriteRelationalMemory()
 if m=='brn_known_rate_v10':return brn.SparseBayesianRelationalNeuronV10(*args,p['revision_probability'],p['noise_probability'])
 if m=='brn_online_rate_v11':return brn.AdaptiveSparseBayesianRelationalNeuronV11(*args,p['revision_probability'],p['noise_probability'],.0005)
 if m=='event_confirm_threshold_2':return brn.EventDrivenRelationalNeuronV04(1,cfg['subjects'],1,2,512)
 if m=='exact_event_posterior_v01':return exact.ExactEventPosteriorMemoryV01(*args,p['revision_probability'],p['noise_probability'])
 if m=='fast_v03_top2':return fast.FastCompressedEventPosteriorMemoryV03(*args,p['revision_probability'],p['noise_probability'],2)
 if m=='fast_v03_top4':return fast.FastCompressedEventPosteriorMemoryV03(*args,p['revision_probability'],p['noise_probability'],4)
 raise ValueError(m)

def evaluate(cfg,p,m,event_dicts,queries,seen,timed):
 mem=make(m,cfg,p);t0=time.perf_counter() if timed else 0.
 for i,e in enumerate(event_dicts):mem.observe(e) if m=='last_write' else mem.step(e,i)
 elapsed=time.perf_counter()-t0 if timed else 0.
 if not timed:return elapsed,None,None,mem.state_bytes_estimate()
 correct=[];seen_correct=[]
 for key,target in queries:
  q={'kind':'query','context':0,'subject':key,'relation':0}
  pred=mem.query(q) if m=='last_write' else mem.step(q,len(event_dicts)+key)
  value=int(pred==target);correct.append(value)
  if key in seen:seen_correct.append(value)
 return elapsed,statistics.mean(correct),statistics.mean(seen_correct) if seen_correct else None,mem.state_bytes_estimate()

def stat(x):return {'mean':statistics.mean(x),'sd':statistics.stdev(x),'per_seed':x}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_top2_zipf_confirm_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
 out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'summary':{},'paired':{},'episodes':0}
 for p in cfg['profiles']:
  eps=[]
  for seed in cfg['seeds']:
   for ep in range(cfg['episodes_per_seed_profile']):
    events,queries,_,_=episode(cfg,seed,ep,p);seen={k for k,_,_ in events}
    ev=[{'kind':'observe','context':0,'subject':k,'relation':0,'value':v} for k,v,_ in events]
    eps.append((seed,queries,ev,seen))
  all_acc={m:{s:[] for s in cfg['seeds']} for m in cfg['methods']};seen_acc={m:{s:[] for s in cfg['seeds']} for m in cfg['methods']};times={m:[] for m in cfg['methods']};states={m:[] for m in cfg['methods']}
  for m in cfg['methods']:evaluate(cfg,p,m,eps[0][2][:32],eps[0][1],set(),False)
  shuffler=random.Random(82731)
  for rep in range(cfg['timing_repeats']):
   for seed,queries,events,seen in eps:
    order=cfg['methods'][:];shuffler.shuffle(order)
    for m in order:
     elapsed,acc,seenacc,size=evaluate(cfg,p,m,events,queries,seen,True);times[m].append(elapsed);states[m].append(size)
     if rep==0:all_acc[m][seed].append(acc);seen_acc[m][seed].append(seenacc)
    out['episodes']+=1
  out['summary'][p['name']]={}
  for m in cfg['methods']:
   vals=[statistics.mean(all_acc[m][s]) for s in cfg['seeds']];seenvals=[statistics.mean(seen_acc[m][s]) for s in cfg['seeds']]
   out['summary'][p['name']][m]={'accuracy':stat(vals),'seen_key_accuracy':stat(seenvals),'coverage_mean':statistics.mean([len(z[3])/cfg['subjects'] for z in eps]),'update_seconds_per_episode_median':statistics.median(times[m]),'update_seconds_per_episode_mean':statistics.mean(times[m]),'state_bytes_mean':statistics.mean(states[m])}
  out['paired'][p['name']]={}
  for m in cfg['methods']:
   if m=='brn_known_rate_v10':continue
   diffs=[statistics.mean(all_acc[m][s])-statistics.mean(all_acc['brn_known_rate_v10'][s]) for s in cfg['seeds']]
   out['paired'][p['name']][m+'_minus_brn_known_rate_v10']=stat(diffs)
 c=cfg['predeclared_criterion'];p=c['primary_profile'];m=c['candidate'];b=c['baseline'];guard=out['paired'][c['guard_profile']][m+'_minus_'+b];d=out['paired'][p][m+'_minus_'+b]
 ratio=out['summary'][p][m]['update_seconds_per_episode_median']/out['summary'][p][b]['update_seconds_per_episode_median'];state=out['summary'][p][m]['state_bytes_mean']
 out['criterion_check']={'primary_gain':d['mean'],'positive_seeds':sum(x>0 for x in d['per_seed']),'guard_gain':guard['mean'],'state_bytes':state,'runtime_ratio':ratio,'passed':d['mean']>=c['min_mean_accuracy_gain'] and sum(x>0 for x in d['per_seed'])>=c['min_positive_seeds'] and guard['mean']>=-c['max_guard_regression'] and state<=c['max_state_bytes'] and ratio<=c['max_median_runtime_ratio_to_baseline'],'predeclared':c}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'criterion_check':out['criterion_check'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
