"""Unlabeled rate calibration followed by held-out relational-memory tests."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time,os,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
brn=load('brn_module',Path('architectures/experimental/event_driven_relational_v02.py'))
exact=load('exact_module',Path('architectures/experimental/exact_event_posterior_memory_v01.py'))
fast=load('fast_compressed',Path('architectures/experimental/compressed_event_posterior_memory_v03.py'))

def draw_key(rng,cfg,sampling):
 if sampling['distribution']=='uniform':return rng.randrange(cfg['subjects'])
 weights=[(k+1)**(-sampling['alpha']) for k in range(cfg['subjects'])]
 return rng.choices(range(cfg['subjects']),weights=weights,k=1)[0]

def generate(cfg,seed,index,profile,sampling):
 rng=random.Random(seed*891011+index*37);V=cfg['values'];K=cfg['subjects']
 truth=[rng.randrange(V) for _ in range(K)];events=[];revised=set();noisy=set()
 for _ in range(cfg['updates_per_episode']):
  key=draw_key(rng,cfg,sampling);u=rng.random();r=profile['revision_probability'];n=profile['noise_probability']
  if u<r:
   old=truth[key];z=rng.randrange(V-1);value=z+int(z>=old);truth[key]=value;revised.add(key);is_noise=False
  elif u<r+n:
   z=rng.randrange(V-1);value=z+int(z>=truth[key]);is_noise=True
  else:value=truth[key];is_noise=False
  events.append((key,value,is_noise));noisy.discard(key)
  if is_noise:noisy.add(key)
 return events,list(enumerate(truth)),revised,noisy

def estimate_rates(cfg,profile,sampling):
 V=cfg['values'];matches={1:[0,0],2:[0,0]};total_updates=0
 for seed in cfg['calibration_seeds']:
  for ep in range(cfg['calibration_episodes_per_seed']):
   events,_,_,_=generate(cfg,seed,ep,profile,sampling);by_key=[[] for _ in range(cfg['subjects'])]
   for k,v,_ in events:by_key[k].append(v)
   total_updates+=len(events)
   for seq in by_key:
    for lag in (1,2):
     n=max(0,len(seq)-lag);matches[lag][0]+=sum(seq[i]==seq[i+lag] for i in range(n));matches[lag][1]+=n
 base=1.0/V;scale=1.0-base
 q1=matches[1][0]/matches[1][1] if matches[1][1] else base
 q2=matches[2][0]/matches[2][1] if matches[2][1] else base
 c1=max(1e-6,(q1-base)/scale);c2=max(1e-6,(q2-base)/scale)
 # Under symmetric revision and corruption channels:
 # c_d = b^2 * a^d; a=1-r*V/(V-1), b=1-n*V/(V-1).
 a=max(.01,min(.999,c2/c1))
 b2=max(1e-6,min(.999999,c1/a));b=b2**.5
 rhat=(1-a)*(V-1)/V;nhat=(1-b)*(V-1)/V
 rhat=max(.001,min(.85,rhat));nhat=max(.001,min(.85,nhat))
 return {'revision_probability':rhat,'noise_probability':nhat,'observed_match_lag1':q1,'observed_match_lag2':q2,'lag1_pairs':matches[1][1],'lag2_pairs':matches[2][1],'calibration_updates':total_updates}

def make(method,cfg,true_rates,estimated_rates):
 args=(1,cfg['subjects'],1,cfg['values']);r=true_rates['revision_probability'];n=true_rates['noise_probability'];re=estimated_rates['revision_probability'];ne=estimated_rates['noise_probability']
 if method=='last_write':return brn.LastWriteRelationalMemory()
 if method=='event_confirm_threshold_2':return brn.EventDrivenRelationalNeuronV04(1,cfg['subjects'],1,2,512)
 if method=='brn_known_rate_v10':return brn.SparseBayesianRelationalNeuronV10(*args,r,n)
 if method=='brn_estimated_rate_v10':return brn.SparseBayesianRelationalNeuronV10(*args,re,ne)
 if method=='brn_online_estimated_rate_v11':return brn.AdaptiveSparseBayesianRelationalNeuronV11(*args,re,ne,.0005)
 if method=='exact_oracle_v01':return exact.ExactEventPosteriorMemoryV01(*args,r,n)
 if method=='top2_oracle_v03':return fast.FastCompressedEventPosteriorMemoryV03(*args,r,n,2)
 if method=='top2_estimated_v03':return fast.FastCompressedEventPosteriorMemoryV03(*args,re,ne,2)
 raise ValueError(method)

def evaluate(cfg,p,true_rates,estimated_rates,method,event_dicts,queries,timed):
 mem=make(method,cfg,true_rates,estimated_rates);t=time.perf_counter() if timed else 0.
 for i,e in enumerate(event_dicts):mem.observe(e) if method=='last_write' else mem.step(e,i)
 elapsed=time.perf_counter()-t if timed else 0.
 if not timed:return elapsed,None,mem.state_bytes_estimate()
 answers=[]
 for k,target in queries:
  q={'kind':'query','context':0,'subject':k,'relation':0};pred=mem.query(q) if method=='last_write' else mem.step(q,len(event_dicts)+k)
  answers.append(int(pred==target))
 return elapsed,statistics.mean(answers),mem.state_bytes_estimate()

def stat(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs),'per_seed':xs}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_unknown_rate_top2_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
 out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'calibration':{},'summary':{},'paired':{}}
 for sampling in cfg['key_sampling']:
  for p in cfg['profiles']:
   key=sampling['name']+'__'+p['name'];est=estimate_rates(cfg,p,sampling)
   truth={'revision_probability':p['revision_probability'],'noise_probability':p['noise_probability']};out['calibration'][key]={'true_rates':truth,'estimated_rates':est}
   eps=[]
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed']):
     events,queries,_,_=generate(cfg,seed,ep,p,sampling);ev=[{'kind':'observe','context':0,'subject':k,'relation':0,'value':v} for k,v,_ in events]
     eps.append((seed,queries,ev))
   acc={m:{s:[] for s in cfg['evaluation_seeds']} for m in cfg['methods']};times={m:[] for m in cfg['methods']};states={m:[] for m in cfg['methods']}
   for m in cfg['methods']:evaluate(cfg,p,truth,est,m,eps[0][2][:32],eps[0][1],False)
   order_rng=random.Random(92731)
   for rep in range(cfg['timing_repeats']):
    for seed,queries,ev in eps:
     order=cfg['methods'][:];order_rng.shuffle(order)
     for m in order:
      elapsed,accuracy,size=evaluate(cfg,p,truth,est,m,ev,queries,True);times[m].append(elapsed);states[m].append(size)
      if rep==0:acc[m][seed].append(accuracy)
   out['summary'][key]={}
   for m in cfg['methods']:
    out['summary'][key][m]={'accuracy':stat([statistics.mean(acc[m][s]) for s in cfg['evaluation_seeds']]),'update_seconds_per_episode_median':statistics.median(times[m]),'update_seconds_per_episode_mean':statistics.mean(times[m]),'state_bytes_mean':statistics.mean(states[m])}
   out['paired'][key]={}
   for m in cfg['methods']:
    if m=='brn_known_rate_v10':continue
    out['paired'][key][m+'_minus_brn_known_rate_v10']=stat([statistics.mean(acc[m][s])-statistics.mean(acc['brn_known_rate_v10'][s]) for s in cfg['evaluation_seeds']])
   out['paired'][key]['top2_estimated_minus_top2_oracle']=stat([statistics.mean(acc['top2_estimated_v03'][s])-statistics.mean(acc['top2_oracle_v03'][s]) for s in cfg['evaluation_seeds']])
 c=cfg['predeclared_criteria'];rate_errors=[];gaps=[];runtime_ok=True
 for key,v in out['calibration'].items():
  rate_errors += [abs(v['estimated_rates'][x]-v['true_rates'][x]) for x in ('revision_probability','noise_probability')]
  est=out['summary'][key]['top2_estimated_v03']['accuracy']['mean'];oracle=out['summary'][key]['top2_oracle_v03']['accuracy']['mean'];gaps.append(oracle-est)
  runtime_ok &= out['summary'][key]['top2_estimated_v03']['update_seconds_per_episode_median']<=c['max_runtime_ratio_to_known_brn']*out['summary'][key]['brn_known_rate_v10']['update_seconds_per_episode_median']
 ratepass=max(abs(out['calibration'][k]['estimated_rates']['revision_probability']-out['calibration'][k]['true_rates']['revision_probability']) for k in out['calibration'])<=c['max_revision_rate_absolute_error'] and max(abs(out['calibration'][k]['estimated_rates']['noise_probability']-out['calibration'][k]['true_rates']['noise_probability']) for k in out['calibration'])<=c['max_noise_rate_absolute_error']
 out['criterion_check']={'all_rate_errors_within_0_05':ratepass,'max_oracle_to_estimated_accuracy_gap':max(gaps),'all_accuracy_gaps_within_0_02':max(gaps)<=c['estimated_top2_max_accuracy_gap_to_oracle'],'runtime_within_limit':runtime_ok,'passed':ratepass and max(gaps)<=c['estimated_top2_max_accuracy_gap_to_oracle'] and runtime_ok,'predeclared':c}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'criterion_check':out['criterion_check'],'calibration':out['calibration'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
