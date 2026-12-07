"""Paired speed/accuracy test of low-allocation compressed posterior V0.3."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time,os,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('event_runner',Path('scripts/run_m08_event_confirm_memory_v01.py'))
brn=load('brn_module',Path('architectures/experimental/event_driven_relational_v02.py'))
exact=load('exact_module',Path('architectures/experimental/exact_event_posterior_memory_v01.py'))
old=load('old_comp',Path('architectures/experimental/compressed_event_posterior_memory_v02.py'))
new=load('new_comp',Path('architectures/experimental/compressed_event_posterior_memory_v03.py'))

def replay_equivalence():
 rng=random.Random(99071);v=16;events=[(rng.randrange(8),rng.randrange(v)) for _ in range(300)]
 checks={}
 for k in (2,4):
  a=old.CompressedEventPosteriorMemoryV02(1,8,1,v,.10,.40,k);b=new.FastCompressedEventPosteriorMemoryV03(1,8,1,v,.10,.40,k);mismatches=0
  for t,(subject,value) in enumerate(events):
   e={'kind':'observe','context':0,'subject':subject,'relation':0,'value':value};a.step(e,t);b.step(e,t)
   for s in range(8):
    q={'kind':'query','context':0,'subject':s,'relation':0}
    mismatches+=int(a.step(q,t)!=b.step(q,t))
  if mismatches:raise AssertionError(f'V03 differs from V02 for K={k}: {mismatches} queries')
  checks[str(k)]={'events':len(events),'query_mismatches':mismatches}
 return {'passed':True,'checks':checks}

def make(m,cfg,p):
 args=(1,cfg['subjects'],1,cfg['values'])
 if m=='last_write':return brn.LastWriteRelationalMemory()
 if m=='brn_known_rate_v10':return brn.SparseBayesianRelationalNeuronV10(*args,p['revision_probability'],p['noise_probability'])
 if m=='exact_event_posterior_v01':return exact.ExactEventPosteriorMemoryV01(*args,p['revision_probability'],p['noise_probability'])
 if m.endswith('top2'):k=2
 elif m.endswith('top4'):k=4
 else:raise ValueError(m)
 cls=old.CompressedEventPosteriorMemoryV02 if m.startswith('compressed_') else new.FastCompressedEventPosteriorMemoryV03
 return cls(*args,p['revision_probability'],p['noise_probability'],k)

def run(cfg,p,m,events,queries):
 mem=make(m,cfg,p);start=time.perf_counter()
 for i,(key,val,_) in enumerate(events):
  e={'kind':'observe','context':0,'subject':key,'relation':0,'value':val}
  mem.observe(e) if m=='last_write' else mem.step(e,i)
 elapsed=time.perf_counter()-start;correct=[]
 for key,target in queries:
  e={'kind':'query','context':0,'subject':key,'relation':0}
  pred=mem.query(e) if m=='last_write' else mem.step(e,len(events)+key)
  correct.append(int(pred==target))
 return statistics.mean(correct),elapsed,mem.state_bytes_estimate()
def stat(x):return {'mean':statistics.mean(x),'sd':statistics.stdev(x),'per_seed':x}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_fast_compressed_posterior_v03.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text())
 check=replay_equivalence();out={'config':cfg,'validation':check,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'summary':{},'paired':{}}
 for p in cfg['profiles']:
  scores={m:{s:[] for s in cfg['seeds']} for m in cfg['methods']};times={m:[] for m in cfg['methods']};states={m:[] for m in cfg['methods']}
  for seed in cfg['seeds']:
   for ep in range(cfg['episodes_per_seed_profile']):
    events,queries,_,_=base.episode(cfg,seed,ep,p)
    for m in cfg['methods']:
     acc,elapsed,size=run(cfg,p,m,events,queries);scores[m][seed].append(acc);times[m].append(elapsed);states[m].append(size)
  out['summary'][p['name']]={}
  for m in cfg['methods']:
   out['summary'][p['name']][m]={'accuracy':stat([statistics.mean(scores[m][s]) for s in cfg['seeds']]),'update_seconds_per_episode_mean':statistics.mean(times[m]),'update_seconds_per_episode_median':statistics.median(times[m]),'state_bytes_mean':statistics.mean(states[m])}
  out['paired'][p['name']]={}
  for k in (2,4):
   oldm=f'compressed_v02_top{k}';newm=f'fast_v03_top{k}'
   out['paired'][p['name']][newm+'_minus_'+oldm]=stat([statistics.mean(scores[newm][s])-statistics.mean(scores[oldm][s]) for s in cfg['seeds']])
   out['paired'][p['name']][newm+'_time_ratio_to_'+oldm]=statistics.mean(times[newm])/statistics.mean(times[oldm])
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2))
 print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'validation':check,'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
