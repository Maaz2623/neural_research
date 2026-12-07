"""Corrected unlabeled calibration for exclusive revision/corruption events."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time,os,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
brn=load('brn',Path('architectures/experimental/event_driven_relational_v02.py'))
oldtop=load('oldtop',Path('architectures/experimental/compressed_event_posterior_memory_v03.py'))
joint=load('joint',Path('architectures/experimental/exclusive_event_posterior_memory_v02.py'))

def key_draw(rng,cfg,sampling):
 if sampling['distribution']=='uniform':return rng.randrange(cfg['subjects'])
 weights=[(k+1)**(-sampling['alpha']) for k in range(cfg['subjects'])]
 return rng.choices(range(cfg['subjects']),weights=weights,k=1)[0]

def generate(cfg,seed,index,p,sampling):
 rng=random.Random(seed*891011+index*37);V=cfg['values'];K=cfg['subjects']
 truth=[rng.randrange(V) for _ in range(K)];events=[]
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
 c=1-r-n;a=r/(V-1);b=n/(V-1);s=c;t=(r+n)/(V-1)
 q1=c*s+(V-1)*(a*s+b*t)
 wy=(1-r)*s+r*t;wo=a*s+(1-r+(V-2)*a)*t
 q2=c*wy+(V-1)*(a*wy+b*wo)
 return q1,q2

def estimate(cfg,p,sampling):
 V=cfg['values'];counts={1:[0,0],2:[0,0]}
 for seed in cfg['calibration_seeds']:
  for ep in range(cfg['calibration_episodes_per_seed']):
   ev,_=generate(cfg,seed,ep,p,sampling);seqs=[[] for _ in range(cfg['subjects'])]
   for k,y in ev:seqs[k].append(y)
   for seq in seqs:
    for lag in (1,2):
     pairs=len(seq)-lag
     if pairs>0:
      counts[lag][0]+=sum(seq[i]==seq[i+lag] for i in range(pairs));counts[lag][1]+=pairs
 q1=counts[1][0]/counts[1][1];q2=counts[2][0]/counts[2][1]
 best=(float('inf'),None,None,None,None);step=.002
 for ri in range(1,401):
  r=ri*step
  for ni in range(1,int((.95-r)/step)+1):
   n=ni*step;m1,m2=moments(V,r,n);loss=(m1-q1)**2+(m2-q2)**2
   if loss<best[0]:best=(loss,r,n,m1,m2)
 _,rhat,nhat,m1,m2=best
 return {'revision_probability':rhat,'noise_probability':nhat,'observed_lag1_match':q1,'observed_lag2_match':q2,'predicted_lag1_match':m1,'predicted_lag2_match':m2,'lag1_pairs':counts[1][1],'lag2_pairs':counts[2][1]}

def make(m,cfg,p,e):
 args=(1,cfg['subjects'],1,cfg['values']);r=p['revision_probability'];n=p['noise_probability'];re=e['revision_probability'];ne=e['noise_probability']
 if m=='last_write':return brn.LastWriteRelationalMemory()
 if m=='brn_oracle_v10':return brn.SparseBayesianRelationalNeuronV10(*args,r,n)
 if m=='brn_estimated_v10':return brn.SparseBayesianRelationalNeuronV10(*args,re,ne)
 if m=='brn_online_estimated_v11':return brn.AdaptiveSparseBayesianRelationalNeuronV11(*args,re,ne,.0005)
 if m=='independent_top2_oracle_v03':return oldtop.FastCompressedEventPosteriorMemoryV03(*args,r,n,2)
 if m=='joint_exact_oracle_v02':return joint.ExclusiveEventPosteriorMemoryV02(*args,r,n)
 if m=='joint_exact_estimated_v02':return joint.ExclusiveEventPosteriorMemoryV02(*args,re,ne)
 if m=='joint_top2_oracle_v01':return joint.CompressedExclusiveEventPosteriorMemoryV01(*args,r,n,2)
 if m=='joint_top2_estimated_v01':return joint.CompressedExclusiveEventPosteriorMemoryV01(*args,re,ne,2)
 raise ValueError(m)

def evaluate(cfg,p,e,m,events,queries,timed):
 mem=make(m,cfg,p,e);t0=time.perf_counter() if timed else 0.
 for i,event in enumerate(events):mem.observe(event) if m=='last_write' else mem.step(event,i)
 elapsed=time.perf_counter()-t0 if timed else 0.
 if not timed:return elapsed,None,mem.state_bytes_estimate()
 correct=[]
 for k,target in queries:
  q={'kind':'query','context':0,'subject':k,'relation':0};pred=mem.query(q) if m=='last_write' else mem.step(q,len(events)+k)
  correct.append(int(pred==target))
 return elapsed,statistics.mean(correct),mem.state_bytes_estimate()
def stat(x):return {'mean':statistics.mean(x),'sd':statistics.stdev(x),'per_seed':x}

def matrix_moment_check(V,r,n):
 c=1-r-n;a=r/(V-1);b=n/(V-1)
 A=[[0.]*V for _ in range(V)];T=[[0.]*V for _ in range(V)]
 for u in range(V):
  for z in range(V):
   T[u][z]=(1-r) if u==z else r/(V-1)
   if u==0 and z==0:A[u][z]=c
   elif u!=0 and z==0:A[u][z]=a
   elif u==z and u!=0:A[u][z]=b
 def mul(X,Y):return [[sum(X[i][k]*Y[k][j] for k in range(V)) for j in range(V)] for i in range(V)]
 explicit1=sum(map(sum,mul(A,A)));explicit2=sum(map(sum,mul(mul(A,T),A)))
 predicted=moments(V,r,n)
 return {'formula':predicted,'explicit_matrix':[explicit1,explicit2],'max_error':max(abs(predicted[0]-explicit1),abs(predicted[1]-explicit2))}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_unknown_rate_top2_v02.json')
 cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
 checks={str(r):matrix_moment_check(cfg['values'],r,.40) for r in (.10,.25)}
 if max(v['max_error'] for v in checks.values())>1e-10:raise AssertionError('lag moment formula failed matrix check')
 out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'moment_formula_check':checks,'calibration':{},'summary':{},'paired':{}}
 for sampling in cfg['key_sampling']:
  for p in cfg['profiles']:
   key=sampling['name']+'__'+p['name'];est=estimate(cfg,p,sampling);out['calibration'][key]={'true_rates':{'revision_probability':p['revision_probability'],'noise_probability':p['noise_probability']},'estimated_rates':est}
   eps=[]
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed']):
     events,queries=generate(cfg,seed,ep,p,sampling)
     ed=[{'kind':'observe','context':0,'subject':k,'relation':0,'value':y} for k,y in events]
     eps.append((seed,queries,ed))
   scores={m:{s:[] for s in cfg['evaluation_seeds']} for m in cfg['methods']};times={m:[] for m in cfg['methods']};states={m:[] for m in cfg['methods']}
   for m in cfg['methods']:evaluate(cfg,p,est,m,eps[0][2][:32],eps[0][1],False)
   order_rng=random.Random(118271)
   for rep in range(cfg['timing_repeats']):
    for seed,queries,ed in eps:
     order=cfg['methods'][:];order_rng.shuffle(order)
     for m in order:
      elapsed,accuracy,size=evaluate(cfg,p,est,m,ed,queries,True);times[m].append(elapsed);states[m].append(size)
      if rep==0:scores[m][seed].append(accuracy)
   out['summary'][key]={}
   for m in cfg['methods']:
    out['summary'][key][m]={'accuracy':stat([statistics.mean(scores[m][s]) for s in cfg['evaluation_seeds']]),'update_seconds_per_episode_median':statistics.median(times[m]),'update_seconds_per_episode_mean':statistics.mean(times[m]),'state_bytes_mean':statistics.mean(states[m])}
   out['paired'][key]={}
   for m in cfg['methods']:
    if m=='brn_oracle_v10':continue
    out['paired'][key][m+'_minus_brn_oracle_v10']=stat([statistics.mean(scores[m][s])-statistics.mean(scores['brn_oracle_v10'][s]) for s in cfg['evaluation_seeds']])
   out['paired'][key]['joint_top2_estimated_minus_joint_top2_oracle']=stat([statistics.mean(scores['joint_top2_estimated_v01'][s])-statistics.mean(scores['joint_top2_oracle_v01'][s]) for s in cfg['evaluation_seeds']])
 c=cfg['criteria'];rate_errors=[];gaps=[];runtime_ok=True
 for key,v in out['calibration'].items():
  rate_errors.extend([abs(v['estimated_rates'][x]-v['true_rates'][x]) for x in ('revision_probability','noise_probability')])
  oracle=out['summary'][key]['joint_top2_oracle_v01'];candidate=out['summary'][key]['joint_top2_estimated_v01']
  gaps.append(oracle['accuracy']['mean']-candidate['accuracy']['mean'])
  runtime_ok &= candidate['update_seconds_per_episode_median']<=c['max_runtime_ratio_to_oracle_brn']*out['summary'][key]['brn_oracle_v10']['update_seconds_per_episode_median']
 state_ok=all(out['summary'][key]['joint_top2_estimated_v01']['state_bytes_mean']<=c['max_state_bytes'] for key in out['summary'])
 out['criterion_check']={'max_rate_error':max(rate_errors),'rates_within_0_05':max(rate_errors)<=c['max_each_rate_error'],'max_accuracy_gap_to_oracle':max(gaps),'accuracy_within_0_02':max(gaps)<=c['max_estimated_top2_gap_to_joint_oracle'],'runtime_within_limit':runtime_ok,'state_within_limit':state_ok,'passed':max(rate_errors)<=c['max_each_rate_error'] and max(gaps)<=c['max_estimated_top2_gap_to_joint_oracle'] and runtime_ok and state_ok,'predeclared':c}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
 stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json"
 path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'criteria':out['criterion_check'],'moments':checks,'calibration':out['calibration'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
