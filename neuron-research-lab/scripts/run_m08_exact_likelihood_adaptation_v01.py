"""Exact per-key event-likelihood bank with discounted rate evidence."""
from __future__ import annotations
import importlib.util,json,os,platform,statistics,sys,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
previous=load('repeated_shift',Path('scripts/run_m08_repeated_shift_adaptation_v01.py'))
base=previous.base;brn=previous.brn;joint=previous.joint

class ExactEventLikelihoodBank:
 """Bayesian ensemble of exact exclusive-event filters with evidence decay."""
 def __init__(self,cfg,initial_rates,decay):
  self.subjects=cfg['subjects'];self.values=cfg['values'];self.decay=float(decay)
  pairs=[]
  for r in cfg['candidate_revision_rates']:
   for n in cfg['candidate_noise_rates']:
    if r+n<.95:pairs.append((r,n))
  self.rates=np.asarray(pairs,dtype=np.float64);self.k=len(pairs);self.slots=self.subjects
  self.revisions=self.rates[:,0];self.noises=self.rates[:,1]
  self.cleans=1.-self.revisions-self.noises
  self.a=self.revisions/(self.values-1);self.b=self.noises/(self.values-1)
  sd=cfg['prior_rate_sd']
  logprior=-.5*((self.revisions-initial_rates['revision_probability'])/sd)**2-.5*((self.noises-initial_rates['noise_probability'])/sd)**2
  logprior-=np.max(logprior);self.log_prior=logprior-np.log(np.exp(logprior).sum())
  self.log_weights=self.log_prior.copy()
  self.beliefs=np.zeros((self.k,self.slots,self.values),dtype=np.float32)
  self.seen=bytearray(self.slots);self.updates=0
 def observe(self,key,value):
  if not self.seen[key]:
   self.beliefs[:,key,value]=1.-self.noises
   for y in range(self.values):
    if y!=value:self.beliefs[:,key,y]=self.noises/(self.values-1)
   log_likelihood=np.full(self.k,-np.log(self.values),dtype=np.float64);self.seen[key]=1
  else:
   rows=self.beliefs[:,key,:]
   py=rows[:,value].astype(np.float64);other=1.-py
   yes=py*self.cleans+other*self.a
   likelihood=yes+other*self.b
   rows*= (self.b/np.maximum(likelihood,1e-300)).astype(np.float32)[:,None]
   rows[:,value]=(yes/np.maximum(likelihood,1e-300)).astype(np.float32)
   log_likelihood=np.log(np.maximum(likelihood,1e-300))
  self.log_weights=self.log_prior+self.decay*(self.log_weights-self.log_prior)+log_likelihood
  self.log_weights-=np.max(self.log_weights)
  self.updates+=1
 def weights(self):
  x=np.exp(self.log_weights-np.max(self.log_weights));return x/x.sum()
 def rates_estimate(self):
  w=self.weights();return {'revision_probability':float(w@self.revisions),'noise_probability':float(w@self.noises)}
 def query(self,key):
  if not self.seen[key]:return None
  pooled=self.weights()@self.beliefs[:,key,:].astype(np.float64)
  return int(np.argmax(pooled))
 def state_bytes_estimate(self):
  return int(self.beliefs.nbytes+self.rates.nbytes+self.log_weights.nbytes+self.log_prior.nbytes+self.seen.__sizeof__())

def build(method,cfg,profile,initial):
 if method.startswith('top2_exactbank_'):
  decay={'995':.995,'999':.999,'9995':.9995}[method.rsplit('_',1)[1]]
  return ExactEventLikelihoodBank(cfg,initial,decay)
 if method=='last_write':return brn.LastWriteRelationalMemory()
 if method=='brn_online_noise':return brn.AdaptiveSparseBayesianRelationalNeuronV11(1,cfg['subjects'],1,cfg['values'],initial['revision_probability'],initial['noise_probability'],.0005)
 if method=='top2_frozen':return joint.CompressedExclusiveEventPosteriorMemoryV01(1,cfg['subjects'],1,cfg['values'],initial['revision_probability'],initial['noise_probability'],2)
 if method=='top2_phase_oracle':return joint.CompressedExclusiveEventPosteriorMemoryV01(1,cfg['subjects'],1,cfg['values'],*profile['rates'][0],2)
 if method=='top2_window_512_128' or method=='top2_bocpd':
  return None
 raise ValueError(method)

def evaluate(cfg,profile,initial,method,events,snapshots):
 if method in ('top2_window_512_128','top2_bocpd'):
  scores,traces,state,_=previous.evaluate(cfg,profile,initial,method,events,snapshots)
  return scores,traces,state
 mem=build(method,cfg,profile,initial);scores={};traces={};seen=set()
 for i,(key,value) in enumerate(events):
  if method=='top2_phase_oracle' and i>0 and i%cfg['phase_updates']==0:
   r,n=previous.schedule(profile,i,cfg['phase_updates']);base.set_rates(mem,r,n)
  if method=='last_write':
   mem.observe({'kind':'observe','context':0,'subject':key,'relation':0,'value':value})
  elif method.startswith('top2_exactbank_'):
   mem.observe(key,value)
   if (i+1)%128==0:traces[i+1]=mem.rates_estimate()
  else:
   mem.step({'kind':'observe','context':0,'subject':key,'relation':0,'value':value},i)
  seen.add(key)
  if i+1 in snapshots:
   hits=[];seen_hits=[]
   for subject,target in snapshots[i+1]:
    if method=='last_write':prediction=mem.query({'context':0,'subject':subject,'relation':0})
    elif method.startswith('top2_exactbank_'):prediction=mem.query(subject)
    else:prediction=mem.step({'kind':'query','context':0,'subject':subject,'relation':0},i+1+subject)
    hit=int(prediction==target);hits.append(hit)
    if subject in seen:seen_hits.append(hit)
   scores[i+1]={'accuracy':statistics.mean(hits),'seen_accuracy':statistics.mean(seen_hits) if seen_hits else None,'coverage':len(seen)/cfg['subjects']}
 state=mem.state_bytes_estimate() if hasattr(mem,'state_bytes_estimate') else mem.state_bytes_estimate()
 return scores,traces,state

def stat(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs),'per_seed':xs}
def validate_filter():
 cfg={'subjects':4,'values':5,'candidate_revision_rates':[.1],'candidate_noise_rates':[.2],'prior_rate_sd':.15}
 bank=ExactEventLikelihoodBank(cfg,{'revision_probability':.1,'noise_probability':.2},1.0)
 dense=joint.ExclusiveEventPosteriorMemoryV02(1,4,1,5,.1,.2)
 stream=[(0,2),(1,1),(0,4),(0,2),(3,0),(1,4),(0,4),(3,1),(1,4),(3,1)]
 max_error=0.0
 for i,(k,y) in enumerate(stream):
  bank.observe(k,y);dense.step({'kind':'observe','context':0,'subject':k,'relation':0,'value':y},i)
  for subject in range(4):
   if dense.seen[subject]:
    offset=subject*5
    err=max(abs(float(bank.beliefs[0,subject,z])-float(dense.posterior[offset+z])) for z in range(5));max_error=max(max_error,err)
    if err>2e-6:raise AssertionError(f'exact bank filter mismatch {err}')
 return {'single_candidate_max_posterior_error':max_error,'tolerance':2e-6,'steps':len(stream),'passed':True}

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_exact_likelihood_adaptation_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text())
 validation=validate_filter();out={'config':cfg,'validation':validation,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'calibration':{},'summary':{},'rate_traces':{},'paired':{}}
 methods=cfg['methods'];cal={}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   key=sampling['name']+'__'+profile['name'];pool=[base.generate_static(cfg,s,e,profile['initial_revision'],profile['initial_noise'],sampling) for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])]
   est=base.estimate_rates(cfg,pool,.004);cal[key]=est;out['calibration'][key]={'true':{'revision':profile['initial_revision'],'noise':profile['initial_noise']},'estimated':est}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];initial=cal[cond];store={m:{cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods};seen={m:{cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods};coverage={cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']};times={m:[] for m in methods};states={m:[] for m in methods};rate_store={}
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=previous.generate(cfg,seed,ep,profile,sampling)
     for method in methods:
      t=time.perf_counter();scores,traces,state=evaluate(cfg,profile,initial,method,events,snapshots);times[method].append(time.perf_counter()-t);states[method].append(state)
      for cp,v in scores.items():
       store[method][cp][seed].append(v['accuracy']);seen[method][cp][seed].append(v['seen_accuracy'])
       if method=='last_write':coverage[cp][seed].append(v['coverage'])
      for cp,rates in traces.items():
       entry=rate_store.setdefault(method,{}).setdefault(str(cp),{'r':{s:[] for s in cfg['evaluation_seeds']},'n':{s:[] for s in cfg['evaluation_seeds']}})
       entry['r'][seed].append(rates['revision_probability']);entry['n'][seed].append(rates['noise_probability'])
   out['summary'][cond]={}
   for method in methods:
    out['summary'][cond][method]={}
    for cp in cfg['checkpoint_updates']:
     out['summary'][cond][method][str(cp)]={'accuracy':stat([statistics.mean(store[method][cp][s]) for s in cfg['evaluation_seeds']]),'seen_accuracy':stat([statistics.mean(seen[method][cp][s]) for s in cfg['evaluation_seeds']]),'coverage_mean':statistics.mean([statistics.mean(coverage[cp][s]) for s in cfg['evaluation_seeds']])}
    out['summary'][cond][method]['median_seconds_per_episode']=statistics.median(times[method]);out['summary'][cond][method]['state_bytes_mean']=statistics.mean(states[method])
   out['rate_traces'][cond]={m:{cp:{'revision':stat([statistics.mean(x) for x in v['r'].values() if x]),'noise':stat([statistics.mean(x) for x in v['n'].values() if x])} for cp,v in bytime.items()} for m,bytime in rate_store.items()}
 # Predeclared primary: exact bank decay .999, first shift +512, compared to phase oracle and moment BOCPD.
 cfgc=cfg['predeclared_criteria'];cp=str(cfg['phase_updates']+cfgc['first_shift_plus_updates']);within=gain=0;maxstate=0
 for cond in out['summary']:
  x=out['summary'][cond]['top2_exactbank_999'][cp]['accuracy']['mean'];oracle=out['summary'][cond]['top2_phase_oracle'][cp]['accuracy']['mean'];moment=out['summary'][cond]['top2_bocpd'][cp]['accuracy']['mean']
  within+=int(x>=oracle-cfgc['accuracy_gap_to_phase_oracle_pp']/100);gain+=int(x>=moment+.01)
  maxstate=max(maxstate,out['summary'][cond]['top2_exactbank_999']['state_bytes_mean'])
 out['predeclared_criteria_check']={'primary_conditions_within_2pp_oracle':within,'primary_conditions_1pp_over_moment_bocpd':gain,'primary_max_state_bytes':maxstate,'passed':within>=cfgc['min_conditions_within_accuracy_gap'] and gain>=cfgc['min_conditions_with_1pp_gain_over_moment_bocpd'] and maxstate<=cfgc['max_state_bytes'],'criteria':cfgc}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'validation':validation,'criteria':out['predeclared_criteria_check'],'final_accuracy':{c:{m:round(out['summary'][c][m]['3072']['accuracy']['mean'],4) for m in methods} for c in out['summary']},'shift_recovery_accuracy':{c:{m:round(out['summary'][c][m]['1536']['accuracy']['mean'],4) for m in methods} for c in out['summary']},'rates':{c:{m:{t:(round(v['revision']['mean'],3),round(v['noise']['mean'],3)) for t,v in bytime.items() if t in ['1536','2560']} for m,bytime in out['rate_traces'][c].items()} for c in out['rate_traces']}},indent=2))
if __name__=='__main__':main()
