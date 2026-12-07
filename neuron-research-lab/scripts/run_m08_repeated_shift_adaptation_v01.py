"""Window/refresh sweep and Beta-Bernoulli BOCPD for repeated rate shifts."""
from __future__ import annotations
import importlib.util,json,math,os,platform,statistics,sys,time,random
from array import array
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('single_shift',Path('scripts/run_m08_post_calibration_rate_shift_v01.py'))
brn=base.brn;joint=base.joint

def schedule(profile,i,phase):
 return profile['rates'][min(i//phase,len(profile['rates'])-1)]

def generate(cfg,seed,episode,profile,sampling):
 rng=random.Random(seed*891011+episode*37);truth=[rng.randrange(cfg['values']) for _ in range(cfg['subjects'])]
 events=[];snapshots={};checkpoints=set(cfg['checkpoint_updates']);total=3*cfg['phase_updates']
 for i in range(total):
  r,n=schedule(profile,i,cfg['phase_updates']);k=base.key_draw(rng,cfg,sampling);u=rng.random()
  if u<r:
   old=truth[k];z=rng.randrange(cfg['values']-1);y=z+int(z>=old);truth[k]=y
  elif u<r+n:
   z=rng.randrange(cfg['values']-1);y=z+int(z>=truth[k])
  else:y=truth[k]
  events.append((k,y))
  if i+1 in checkpoints:snapshots[i+1]=list(enumerate(truth))
 return events,snapshots

def moments_to_rates(cfg,q1,q2,step=.01):
 V=cfg['values'];best=(float('inf'),None,None)
 for ri in range(1,int(.8/step)+1):
  r=ri*step
  for ni in range(1,int((.95-r)/step)+1):
   n=ni*step;a,b=base.moments(V,r,n);loss=(a-q1)**2+(b-q2)**2
   if loss<best[0]:best=(loss,r,n)
 return {'revision_probability':best[1],'noise_probability':best[2]}

def chunk_log_evidence(successes,trials,alpha,beta):
 # Beta-binomial marginal likelihood; the binomial coefficient is common to
 # every run-length hypothesis and cancels in posterior normalization.
 failures=trials-successes
 return math.lgamma(alpha+successes)+math.lgamma(beta+failures)-math.lgamma(alpha+beta+trials)-math.lgamma(alpha)-math.lgamma(beta)+math.lgamma(alpha+beta)

class MomentBOCPD:
 """BOCPD on per-key lag-1/lag-2 equality rates (composite likelihood)."""
 def __init__(self,cfg,initial_rates,settings):
  self.cfg=cfg;self.hazard=settings['hazard'];self.max_run=settings['max_run_chunks']
  self.reset_alpha=settings['reset_prior_alpha'];self.initial_strength=settings['initial_prior_strength']
  q1,q2=base.moments(cfg['values'],initial_rates['revision_probability'],initial_rates['noise_probability'])
  self.probs=[1.0];self.params=[(self.initial_strength*q1,self.initial_strength*(1-q1),self.initial_strength*q2,self.initial_strength*(1-q2))]
  self.last1=bytearray(cfg['subjects']);self.last2=bytearray(cfg['subjects']);self.depth=bytearray(cfg['subjects']);self.max_bytes=0
 def _log_chunk_predictive(self,params,s1,n1,s2,n2):
  a,b,c,d=params
  return chunk_log_evidence(s1,n1,a,b)+chunk_log_evidence(s2,n2,c,d)
 def update(self,counts):
  s1,n1,s2,n2=counts;oldp=self.probs;oldpar=self.params;H=self.hazard
  reset=(self.reset_alpha,self.reset_alpha,self.reset_alpha,self.reset_alpha)
  prior_pred=math.exp(self._log_chunk_predictive(reset,s1,n1,s2,n2))
  growth=[0.0]*self.max_run;gparams=[reset]*self.max_run
  for run,(p,par) in enumerate(zip(oldp,oldpar)):
   pred=math.exp(self._log_chunk_predictive(par,s1,n1,s2,n2))
   dest=min(run+1,self.max_run);slot=dest-1
   mass=p*(1-H)*pred
   if mass:
    old=growth[slot]
    if old==0:gparams[slot]=(par[0]+s1,par[1]+n1-s1,par[2]+s2,par[3]+n2-s2)
    else:
     # Equal run length can receive both a capped tail and its predecessor.
     # Retain the higher-mass segment's sufficient statistics deterministically.
     if mass>old:gparams[slot]=(par[0]+s1,par[1]+n1-s1,par[2]+s2,par[3]+n2-s2)
    growth[slot]=old+mass
  cp_mass=sum(oldp)*H*prior_pred
  newp=[cp_mass]+growth
  newparams=[(self.reset_alpha+s1,self.reset_alpha+n1-s1,self.reset_alpha+s2,self.reset_alpha+n2-s2)]+gparams
  z=sum(newp)
  if z<=0 or not math.isfinite(z):
   # Numerical underflow fallback: retain the prior run distribution.
   self.probs=[1.0]+[0.0]*min(self.max_run,len(oldp));self.params=[newparams[0]]+oldpar[:self.max_run];return
  self.probs=[x/z for x in newp];self.params=newparams
  self.max_bytes=max(self.max_bytes,self.state_bytes_estimate())
 def rates(self):
  q1=q2=0.0;mass=0.0
  for p,(a,b,c,d) in zip(self.probs,self.params):
   q1+=p*a/(a+b);q2+=p*c/(c+d);mass+=p
  return moments_to_rates(self.cfg,q1/mass,q2/mass)
 def state_bytes_estimate(self):
  return sys.getsizeof(self.probs)+sum(sys.getsizeof(x) for x in self.probs)+sys.getsizeof(self.params)+sum(sys.getsizeof(x)+sum(sys.getsizeof(v) for v in x) for x in self.params)+sum(sys.getsizeof(x) for x in (self.last1,self.last2,self.depth))

def event_moments(events,detector):
 s1=n1=s2=n2=0
 for k,y in events:
  if detector.depth[k]>=1:
   n1+=1;s1+=int(y==detector.last1[k]-1)
  if detector.depth[k]>=2:
   n2+=1;s2+=int(y==detector.last2[k]-1)
  detector.last2[k]=detector.last1[k];detector.last1[k]=y+1;detector.depth[k]=min(2,detector.depth[k]+1)
 return s1,n1,s2,n2

def make_ring(window):
 return bytearray(window),bytearray(window),0,0
def ordered_ring(ring):
 keys,vals,pos,count=ring
 start=(pos-count)%len(keys)
 return [(keys[(start+j)%len(keys)],vals[(start+j)%len(vals)]) for j in range(count)]
def ring_add(ring,k,y):
 keys,vals,pos,count=ring;keys[pos]=k;vals[pos]=y;pos=(pos+1)%len(keys);count=min(len(keys),count+1)
 return keys,vals,pos,count

def build(method,cfg,profile,initial_rates):
 if method=='last_write':return brn.LastWriteRelationalMemory(),None,None
 if method=='brn_online_noise':
  mem=brn.AdaptiveSparseBayesianRelationalNeuronV11(1,cfg['subjects'],1,cfg['values'],initial_rates['revision_probability'],initial_rates['noise_probability'],.0005);return mem,None,None
 if method=='top2_frozen':return joint.CompressedExclusiveEventPosteriorMemoryV01(1,cfg['subjects'],1,cfg['values'],initial_rates['revision_probability'],initial_rates['noise_probability'],2),None,None
 if method=='top2_phase_oracle':return joint.CompressedExclusiveEventPosteriorMemoryV01(1,cfg['subjects'],1,cfg['values'],*profile['rates'][0],2),None,None
 if method.startswith('top2_window_'):
  spec=next(x for x in cfg['window_refresh_sweep'] if method==f"top2_window_{x['window']}_{x['interval']}")
  mem=joint.CompressedExclusiveEventPosteriorMemoryV01(1,cfg['subjects'],1,cfg['values'],initial_rates['revision_probability'],initial_rates['noise_probability'],2)
  return mem,make_ring(spec['window']),None
 if method=='top2_bocpd':
  mem=joint.CompressedExclusiveEventPosteriorMemoryV01(1,cfg['subjects'],1,cfg['values'],initial_rates['revision_probability'],initial_rates['noise_probability'],2)
  return mem,None,MomentBOCPD(cfg,initial_rates,cfg['bocpd'])
 raise ValueError(method)

def method_interval(name,cfg):
 if name.startswith('top2_window_'):
  return next(x['interval'] for x in cfg['window_refresh_sweep'] if name==f"top2_window_{x['window']}_{x['interval']}")
 if name=='top2_bocpd':return cfg['bocpd']['chunk_size']
 return None

def evaluate(cfg,profile,initial_rates,method,events,snapshots):
 mem,ring,detector=build(method,cfg,profile,initial_rates);interval=method_interval(method,cfg)
 cp_index={cp:i for i,cp in enumerate(cfg['checkpoint_updates'])};scores={};rates_trace={};chunk=[];seen=set()
 window=next((x['window'] for x in cfg['window_refresh_sweep'] if method==f"top2_window_{x['window']}_{x['interval']}"),0)
 for i,(k,y) in enumerate(events):
  phase=i//cfg['phase_updates']
  if method=='top2_phase_oracle' and i>0 and i%cfg['phase_updates']==0:
   r,n=schedule(profile,i,cfg['phase_updates']);base.set_rates(mem,r,n)
  e={'kind':'observe','context':0,'subject':k,'relation':0,'value':y}
  mem.observe(e) if method=='last_write' else mem.step(e,i);seen.add(k)
  if ring is not None:ring=ring_add(ring,k,y)
  if detector is not None:chunk.append((k,y))
  if interval and (i+1)%interval==0:
   if ring is not None:
    rates=base.estimate_rates(cfg,ordered_ring(ring),step=.01)
    if rates:base.set_rates(mem,rates['revision_probability'],rates['noise_probability']);rates_trace[i+1]=rates
   elif detector is not None:
    stats=event_moments(chunk,detector);chunk=[];detector.update(stats);rates=detector.rates();base.set_rates(mem,rates['revision_probability'],rates['noise_probability']);rates_trace[i+1]=rates
  cp=i+1
  if cp in cp_index:
   truth=snapshots[cp];all_ok=[];seen_ok=[]
   for key,target in truth:
    q={'kind':'query','context':0,'subject':key,'relation':0};pred=mem.query(q) if method=='last_write' else mem.step(q,cp+key)
    hit=int(pred==target);all_ok.append(hit)
    if key in seen:seen_ok.append(hit)
   scores[cp]={'accuracy':statistics.mean(all_ok),'seen_accuracy':statistics.mean(seen_ok) if seen_ok else None,'coverage':len(seen)/cfg['subjects']}
 state=mem.state_bytes_estimate()
 if ring is not None:state+=sys.getsizeof(ring[0])+sys.getsizeof(ring[1])+sys.getsizeof(ring)
 if detector is not None:state+=detector.state_bytes_estimate()
 return scores,rates_trace,state,detector

def available_stat(seed_values):
 values=[statistics.mean(xs) for xs in seed_values.values() if xs]
 return {'mean':statistics.mean(values),'sd':statistics.stdev(values) if len(values)>1 else 0.0,'per_seed':values,'seeds_available':len(values)}

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_repeated_shift_adaptation_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text())
 sweep_methods=[f"top2_window_{x['window']}_{x['interval']}" for x in cfg['window_refresh_sweep']]
 methods=cfg['methods'];assert all(m in methods for m in sweep_methods)
 out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'calibration':{},'summary':{},'rate_traces':{},'detector_diagnostics':{}}
 cal={}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   key=sampling['name']+'__'+profile['name'];pool=[base.generate_static(cfg,s,e,profile['initial_revision'],profile['initial_noise'],sampling) for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])]
   est=base.estimate_rates(cfg,pool,.004);cal[key]=est;out['calibration'][key]={'truth':{'revision':profile['initial_revision'],'noise':profile['initial_noise']},'estimate':est}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];initial=cal[sampling['name']+'__'+profile['name']]
   store={m:{cp:{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
   seen={m:{cp:{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
   coverage={cp:{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']};times={m:[] for m in methods};states={m:[] for m in methods};traces={}
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=generate(cfg,seed,ep,profile,sampling)
     for m in methods:
      t=time.perf_counter();scores,trace,state,det=evaluate(cfg,profile,initial,m,events,snapshots);times[m].append(time.perf_counter()-t);states[m].append(state)
      for cp,val in scores.items():
       store[m][cp][seed].append(val['accuracy']);seen[m][cp][seed].append(val['seen_accuracy'])
       if m=='last_write':coverage[cp][seed].append(val['coverage'])
      if m in sweep_methods or m=='top2_bocpd':
       for cp,rates in trace.items():
        traces.setdefault(m,{}).setdefault(str(cp),{'r':{s:[] for s in cfg['evaluation_seeds']},'n':{s:[] for s in cfg['evaluation_seeds']}})
        traces[m][str(cp)]['r'][seed].append(rates['revision_probability']);traces[m][str(cp)]['n'][seed].append(rates['noise_probability'])
      if det is not None:out['detector_diagnostics'].setdefault(cond,{'mean_state_bytes':[],'max_run_chunks':[]});out['detector_diagnostics'][cond]['mean_state_bytes'].append(det.state_bytes_estimate());out['detector_diagnostics'][cond]['max_run_chunks'].append(max(range(len(det.probs)),key=det.probs.__getitem__))
   out['rate_traces'][cond]={m:{t:{'revision':available_stat(v['r']),'noise':available_stat(v['n'])} for t,v in by_time.items()} for m,by_time in traces.items()}
   out['summary'][cond]={}
   for m in methods:
    out['summary'][cond][m]={}
    for cp in cfg['checkpoint_updates']:
     out['summary'][cond][m][str(cp)]={'accuracy':base.stat([statistics.mean(store[m][cp][s]) for s in cfg['evaluation_seeds']]),'seen_accuracy':base.stat([statistics.mean(seen[m][cp][s]) for s in cfg['evaluation_seeds']]),'coverage_mean':statistics.mean([statistics.mean(coverage[cp][s]) for s in cfg['evaluation_seeds']])}
    out['summary'][cond][m]['median_seconds_per_episode']=statistics.median(times[m]);out['summary'][cond][m]['state_bytes_mean']=statistics.mean(states[m])
 c=cfg['predeclared_criteria'];target=c['target_checkpoint_after_each_shift'];recover=within=0
 # Recovery checks use the first shifted regime's +512 checkpoint and known target rates.
 for cond in out['summary']:
  profile=next(p for p in cfg['profiles'] if cond.endswith(p['name']))
  cp=cfg['phase_updates']+target;true_r,true_n=profile['rates'][1]
  est=out['rate_traces'][cond].get('top2_bocpd',{}).get(str(cp))
  if est and abs(est['revision']['mean']-true_r)<=c['rate_tolerance'] and abs(est['noise']['mean']-true_n)<=c['rate_tolerance']:recover+=1
  if abs(out['summary'][cond]['top2_bocpd'][str(cp)]['accuracy']['mean']-out['summary'][cond]['top2_phase_oracle'][str(cp)]['accuracy']['mean'])<=c['accuracy_gap_to_phase_oracle_pp']/100:within+=1
 top2_states=[out['summary'][cond]['top2_frozen']['state_bytes_mean'] for cond in out['summary']]
 cpd_states=[out['summary'][cond]['top2_bocpd']['state_bytes_mean'] for cond in out['summary']]
 state_multiple=max(a/b for a,b in zip(cpd_states,top2_states))
 out['predeclared_criteria_check']={'rate_recovered_conditions_for_primary_detector':recover,'accuracy_within_2pp_conditions_for_primary_detector':within,'max_detector_state_multiple_of_top2':state_multiple,'passed':recover>=c['min_conditions_rate_recovered'] and within>=c['min_conditions_accuracy_within_gap'] and state_multiple<=c['max_estimator_state_multiple_of_top2'],'criteria':c}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 compact={'raw':path.relative_to(ROOT).as_posix(),'criterion_check':out['predeclared_criteria_check'],'calibration':out['calibration'],'accuracy':{cond:{m:{str(cp):round(out['summary'][cond][m][str(cp)]['accuracy']['mean'],4) for cp in [1024,1536,2048,2560,3072]} for m in methods} for cond in out['summary']},'rate_traces':{cond:{t:{'revision':v['revision']['mean'],'revision_sd':v['revision']['sd'],'noise':v['noise']['mean'],'noise_sd':v['noise']['sd']} for t,v in out['rate_traces'][cond].get('top2_bocpd',{}).items()} for cond in out['rate_traces']}}
 print(json.dumps(compact,indent=2))
if __name__=='__main__':main()
