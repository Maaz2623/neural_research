"""Fresh, paired, repeated-timing comparison for compressed relational memory."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time,os,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('event_runner',Path('scripts/run_m08_event_confirm_memory_v01.py'))
brn=load('brn_module',Path('architectures/experimental/event_driven_relational_v02.py'))
exact=load('exact_module',Path('architectures/experimental/exact_event_posterior_memory_v01.py'))
fast=load('fast_compressed',Path('architectures/experimental/compressed_event_posterior_memory_v03.py'))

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

def evaluate(cfg,p,m,event_dicts,queries,timed):
 mem=make(m,cfg,p);t0=time.perf_counter() if timed else 0.
 for i,e in enumerate(event_dicts):
  mem.observe(e) if m=='last_write' else mem.step(e,i)
 elapsed=time.perf_counter()-t0 if timed else 0.
 if not timed:return elapsed,None,mem.state_bytes_estimate()
 correct=[]
 for key,target in queries:
  q={'kind':'query','context':0,'subject':key,'relation':0}
  pred=mem.query(q) if m=='last_write' else mem.step(q,len(event_dicts)+key)
  correct.append(int(pred==target))
 return elapsed,statistics.mean(correct),mem.state_bytes_estimate()

def stat(x):return {'mean':statistics.mean(x),'sd':statistics.stdev(x),'per_seed':x}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_top2_matched_budget_v01.json')
 cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
 out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'summary':{},'paired':{},'episodes':0}
 for p in cfg['profiles']:
  episodes=[]
  for seed in cfg['seeds']:
   for ep in range(cfg['episodes_per_seed_profile']):
    events,queries,_,_=base.episode(cfg,seed,ep,p)
    ev=[{'kind':'observe','context':0,'subject':k,'relation':0,'value':v} for k,v,_ in events]
    episodes.append((seed,queries,ev))
  acc={m:{s:[] for s in cfg['seeds']} for m in cfg['methods']};times={m:[] for m in cfg['methods']};states={m:[] for m in cfg['methods']}
  # Warm each implementation on a disposable episode, outside measurements.
  for m in cfg['methods']:evaluate(cfg,p,m,episodes[0][2][:32],episodes[0][1],False)
  order_rng=random.Random(77331)
  for rep in range(cfg['timing_repeats']):
   for idx,(seed,queries,events) in enumerate(episodes):
    methods=cfg['methods'][:];order_rng.shuffle(methods)
    for m in methods:
     elapsed,accuracy,size=evaluate(cfg,p,m,events,queries,True);times[m].append(elapsed);states[m].append(size)
     if rep==0:acc[m][seed].append(accuracy)
    out['episodes']+=1
  out['summary'][p['name']]={}
  for m in cfg['methods']:
   seedmeans=[statistics.mean(acc[m][s]) for s in cfg['seeds']]
   out['summary'][p['name']][m]={'accuracy':stat(seedmeans),'update_seconds_per_episode_mean':statistics.mean(times[m]),'update_seconds_per_episode_median':statistics.median(times[m]),'state_bytes_mean':statistics.mean(states[m]),'timing_samples':len(times[m])}
  out['paired'][p['name']]={}
  for m in cfg['methods']:
   if m=='brn_known_rate_v10':continue
   diffs=[statistics.mean(acc[m][s])-statistics.mean(acc['brn_known_rate_v10'][s]) for s in cfg['seeds']]
   out['paired'][p['name']][m+'_minus_brn_known_rate_v10']=stat(diffs)
 crit=cfg['predeclared_criterion'];p=crit['primary_profile'];m=crit['candidate'];b=crit['baseline'];g=crit['guard_profile'];primary=out['paired'][p][m+'_minus_'+b];guard=out['paired'][g][m+'_minus_'+b]
 runtime=out['summary'][p][m]['update_seconds_per_episode_median']/out['summary'][p][b]['update_seconds_per_episode_median'];state=out['summary'][p][m]['state_bytes_mean']
 out['criterion_check']={'primary_gain':primary['mean'],'positive_seeds':sum(x>0 for x in primary['per_seed']),'guard_gain':guard['mean'],'state_bytes':state,'runtime_ratio':runtime,'passed':primary['mean']>=crit['min_mean_accuracy_gain'] and sum(x>0 for x in primary['per_seed'])>=crit['min_positive_seeds'] and guard['mean']>=-crit['max_guard_regression'] and state<=crit['max_state_bytes'] and runtime<=crit['max_median_runtime_ratio_to_baseline'],'predeclared':crit}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'criterion_check':out['criterion_check'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
