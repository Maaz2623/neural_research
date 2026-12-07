"""Calibration sample-size sweep under uniform and two Zipf key distributions."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time,os,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
brn=load('brn',Path('architectures/experimental/event_driven_relational_v02.py'))
joint=load('joint',Path('architectures/experimental/exclusive_event_posterior_memory_v02.py'))

def key_draw(rng,cfg,sampling):
 if sampling['distribution']=='uniform':return rng.randrange(cfg['subjects'])
 return rng.choices(range(cfg['subjects']),weights=[(k+1)**(-sampling['alpha']) for k in range(cfg['subjects'])],k=1)[0]
def generate(cfg,seed,ep,p,sampling):
 rng=random.Random(seed*891011+ep*37);V=cfg['values'];K=cfg['subjects'];truth=[rng.randrange(V) for _ in range(K)];events=[]
 for _ in range(cfg['updates_per_episode']):
  k=key_draw(rng,cfg,sampling);u=rng.random();r=p['revision_probability'];n=p['noise_probability']
  if u<r:
   old=truth[k];z=rng.randrange(V-1);y=z+int(z>=old);truth[k]=y
  elif u<r+n:
   z=rng.randrange(V-1);y=z+int(z>=truth[k])
  else:y=truth[k]
  events.append((k,y))
 return events,list(enumerate(truth))
def moments(V,r,n):
 c=1-r-n;a=r/(V-1);b=n/(V-1);t=(r+n)/(V-1)
 q1=c*c+(V-1)*(a*c+b*t)
 wy=(1-r)*c+r*t;wo=a*c+(1-r+(V-2)*a)*t
 q2=c*wy+(V-1)*(a*wy+b*wo)
 return q1,q2
def estimate_from_pool(cfg,p,pool_by_seed,num_eps):
 V=cfg['values'];counts={1:[0,0],2:[0,0]}
 for events in (episode for seed_pool in pool_by_seed for episode in seed_pool[:num_eps]):
  seqs=[[] for _ in range(cfg['subjects'])]
  for k,y in events:seqs[k].append(y)
  for seq in seqs:
   for lag in (1,2):
    pairs=len(seq)-lag
    if pairs>0:counts[lag][0]+=sum(seq[i]==seq[i+lag] for i in range(pairs));counts[lag][1]+=pairs
 q1=counts[1][0]/counts[1][1];q2=counts[2][0]/counts[2][1]
 best=(float('inf'),None,None);step=.004
 for ri in range(1,201):
  r=ri*step
  for ni in range(1,int((.95-r)/step)+1):
   n=ni*step;a,b=moments(V,r,n);loss=(a-q1)**2+(b-q2)**2
   if loss<best[0]:best=(loss,r,n)
 return {'revision_probability':best[1],'noise_probability':best[2],'observed_lag1_match':q1,'observed_lag2_match':q2,'lag1_pairs':counts[1][1],'lag2_pairs':counts[2][1]}
def make(name,cfg,p,rates):
 args=(1,cfg['subjects'],1,cfg['values']);r=p['revision_probability'];n=p['noise_probability']
 if name=='last_write':return brn.LastWriteRelationalMemory()
 if name=='brn_oracle':return brn.SparseBayesianRelationalNeuronV10(*args,r,n)
 if name=='joint_exact_oracle':return joint.ExclusiveEventPosteriorMemoryV02(*args,r,n)
 if name=='joint_top2_oracle':return joint.CompressedExclusiveEventPosteriorMemoryV01(*args,r,n,2)
 if name.startswith('joint_top2_cal'):
  e=rates[int(name.removeprefix('joint_top2_cal'))];return joint.CompressedExclusiveEventPosteriorMemoryV01(*args,e['revision_probability'],e['noise_probability'],2)
 raise ValueError(name)
def run(cfg,p,rates,name,events,queries):
 mem=make(name,cfg,p,rates);t=time.perf_counter()
 for i,(k,y) in enumerate(events):
  e={'kind':'observe','context':0,'subject':k,'relation':0,'value':y};mem.observe(e) if name=='last_write' else mem.step(e,i)
 elapsed=time.perf_counter()-t;seen={k for k,_ in events};all_ok=[];seen_ok=[]
 for k,target in queries:
  q={'kind':'query','context':0,'subject':k,'relation':0};pred=mem.query(q) if name=='last_write' else mem.step(q,len(events)+k);ok=int(pred==target);all_ok.append(ok)
  if k in seen:seen_ok.append(ok)
 return statistics.mean(all_ok),statistics.mean(seen_ok) if seen_ok else None,elapsed,mem.state_bytes_estimate(),len(seen)/cfg['subjects']
def stat(x):return {'mean':statistics.mean(x),'sd':statistics.stdev(x),'per_seed':x}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_unknown_rate_robustness_v03.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text())
 out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'calibration':{},'summary':{},'paired':{}}
 for sampling in cfg['key_sampling']:
  for p in cfg['profiles']:
   cond=sampling['name']+'__'+p['name'];pool=[[generate(cfg,s,e,p,sampling)[0] for e in range(cfg['max_calibration_episodes_per_seed'])] for s in cfg['calibration_seeds']]
   estimates={N:estimate_from_pool(cfg,p,pool,N) for N in cfg['calibration_sizes_per_seed']};out['calibration'][cond]={'true_rates':{'revision_probability':p['revision_probability'],'noise_probability':p['noise_probability']},'estimates_by_episodes_per_seed':estimates}
   evals=[]
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed']):
     ev,q=generate(cfg,seed,ep,p,sampling);evals.append((seed,ev,q))
   names=['last_write','brn_oracle','joint_exact_oracle','joint_top2_oracle']+[f'joint_top2_cal{N}' for N in cfg['calibration_sizes_per_seed']]
   scores={m:{s:[] for s in cfg['evaluation_seeds']} for m in names};seen_scores={m:{s:[] for s in cfg['evaluation_seeds']} for m in names};times={m:[] for m in names};states={m:[] for m in names};coverage=[]
   for seed,events,queries in evals:
    for m in names:
     if m.startswith('joint_top2_cal'):N=int(m.removeprefix('joint_top2_cal'));rate={N:estimates[N]}
     else:rate={}
     acc,seenacc,elapsed,state,cov=run(cfg,p,rate,m,events,queries);scores[m][seed].append(acc);seen_scores[m][seed].append(seenacc);times[m].append(elapsed);states[m].append(state);coverage.append(cov)
   out['summary'][cond]={}
   for m in names:
    out['summary'][cond][m]={'accuracy':stat([statistics.mean(scores[m][s]) for s in cfg['evaluation_seeds']]),'seen_key_accuracy':stat([statistics.mean(seen_scores[m][s]) for s in cfg['evaluation_seeds']]),'update_seconds_per_episode_median':statistics.median(times[m]),'state_bytes_mean':statistics.mean(states[m])}
   out['summary'][cond]['coverage_mean']=statistics.mean(coverage)
   out['paired'][cond]={}
   for N in cfg['calibration_sizes_per_seed']:
    m=f'joint_top2_cal{N}'
    out['paired'][cond][m+'_minus_oracle_top2']=stat([statistics.mean(scores[m][s])-statistics.mean(scores['joint_top2_oracle'][s]) for s in cfg['evaluation_seeds']])
   out['paired'][cond]['joint_top2_oracle_minus_brn']=stat([statistics.mean(scores['joint_top2_oracle'][s])-statistics.mean(scores['brn_oracle'][s]) for s in cfg['evaluation_seeds']])
 c=cfg['predeclared_criteria'];minimum=None;checks={}
 for cond,cal in out['calibration'].items():
  truth=cal['true_rates'];checks[cond]={}
  for N,e in cal['estimates_by_episodes_per_seed'].items():
   err=max(abs(e[x]-truth[x]) for x in truth);name=f'joint_top2_cal{N}';s=out['summary'][cond];gap=max(0.,s['joint_top2_oracle']['accuracy']['mean']-s[name]['accuracy']['mean']);runtime=s[name]['update_seconds_per_episode_median']/s['brn_oracle']['update_seconds_per_episode_median'];state=s[name]['state_bytes_mean']
   passed=err<=c['max_each_rate_error'] and gap<=c['max_accuracy_loss_to_oracle_top2'] and state<=c['max_state_bytes']
   checks[cond][str(N)]={'max_rate_error':err,'accuracy_loss_to_oracle':gap,'runtime_ratio_descriptive_only':runtime,'state_bytes':state,'passed':passed}
 for N in cfg['calibration_sizes_per_seed']:
  if all(checks[cond][str(N)]['passed'] for cond in checks):minimum=N;break
 out['criterion_check']={'condition_checks':checks,'minimum_episodes_per_calibration_seed_passing_all_conditions':minimum,'passed_any_size':minimum is not None,'predeclared':c}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'criterion':out['criterion_check'],'calibration':out['calibration'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
