"""Pruned top-2 exact-event hypothesis bank under off-grid rate changes."""
from __future__ import annotations
import importlib.util,json,os,platform,statistics,sys,time,copy
from array import array
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
previous=load('repeat_v01',Path('scripts/run_m08_repeated_shift_adaptation_v01.py'))
earlier=load('exactbank_v01',Path('architectures/experimental/exact_event_likelihood_bank_v01.py'))
base=previous.base;brn=previous.brn;joint=previous.joint

def clone_memory(cfg,source,r,n):
 out=joint.CompressedExclusiveEventPosteriorMemoryV01(1,cfg['subjects'],1,cfg['values'],r,n,2)
 out.ids=bytearray(source.ids);out.probs=array('f',source.probs);out.residual=array('f',source.residual);out.seen=bytearray(source.seen)
 base.set_rates(out,r,n)
 return out

class PrunedLikelihoodBank:
 """Top-M compressed candidate filters; dormant candidates score via the leading state.

When a dormant candidate enters the active set, its slot beliefs are warm-started
from the strongest active candidate. This is an explicit approximation that lets
the model retain rate hypotheses without storing a full belief table for each.
"""
 def __init__(self,cfg,initial_rates,active_count):
  self.cfg=cfg;self.subjects=cfg['subjects'];self.values=cfg['values'];self.decay=cfg['evidence_decay'];self.active_count=active_count
  pairs=[(r,n) for r in cfg['candidate_revision_rates'] for n in cfg['candidate_noise_rates'] if r+n<.95]
  self.rates=np.asarray(pairs,dtype=np.float32);self.k=len(pairs)
  self.revisions=self.rates[:,0].astype(np.float64);self.noises=self.rates[:,1].astype(np.float64)
  sd=cfg['prior_rate_sd'];lp=-.5*((self.revisions-initial_rates['revision_probability'])/sd)**2-.5*((self.noises-initial_rates['noise_probability'])/sd)**2
  lp-=np.max(lp);self.log_prior=lp-np.log(np.exp(lp).sum());self.log_weights=self.log_prior.copy()
  self.active={};self.promotions=0;self.switches=0;self.update_count=0;self.seen=bytearray(self.subjects)
  for idx in np.argsort(self.log_weights)[-active_count:]:
   r,n=self.rates[idx];self.active[int(idx)]=joint.CompressedExclusiveEventPosteriorMemoryV01(1,self.subjects,1,self.values,float(r),float(n),2)
 def weights(self):
  z=np.exp(self.log_weights-np.max(self.log_weights));return z/z.sum()
 def rates_estimate(self):
  w=self.weights();return {'revision_probability':float(w@self.revisions),'noise_probability':float(w@self.noises)}
 def _py(self,mem,key,value):
  if not mem.seen[key]:return 1.0/self.values
  slot=key;offset=slot*mem.k;a=mem.ids[offset];b=mem.ids[offset+1]
  if a==value+1:return float(mem.probs[offset])
  if b==value+1:return float(mem.probs[offset+1])
  occupied=int(bool(a))+int(bool(b));return float(mem.residual[slot])/max(1,self.values-occupied)
 def observe(self,key,value):
  if not self.active:raise RuntimeError('candidate bank has no active state')
  active_before=dict(self.active);w=self.weights()
  donor_id=max(active_before,key=lambda i:w[i]);donor=active_before[donor_id]
  py_shared=self._py(donor,key,value);other=1.-py_shared
  predictive=py_shared*(1.-self.revisions-self.noises)+other*(self.revisions+self.noises)/(self.values-1)
  log_likelihood=np.log(np.maximum(predictive,1e-300))
  for idx,mem in active_before.items():
   py=self._py(mem,key,value);r=float(self.rates[idx,0]);n=float(self.rates[idx,1])
   log_likelihood[idx]=np.log(max(py*(1.-r-n)+(1.-py)*(r+n)/(self.values-1),1e-300))
  self.log_weights=self.log_prior+self.decay*(self.log_weights-self.log_prior)+log_likelihood
  self.log_weights-=np.max(self.log_weights);new_w=self.weights()
  target=set(active_before)
  margin=float(self.cfg['active_switch_log_margin'])
  while True:
   dormant=set(range(self.k))-target
   if not dormant:break
   candidate=max(dormant,key=lambda i:self.log_weights[i])
   weakest=min(target,key=lambda i:self.log_weights[i])
   if self.log_weights[candidate]>self.log_weights[weakest]+margin:
    target.remove(weakest);target.add(candidate)
   else:break
  entrants=target-set(active_before)
  donor_snapshot=clone_memory(self.cfg,donor,float(self.rates[donor_id,0]),float(self.rates[donor_id,1])) if entrants else None
  for idx in list(active_before):
   if idx in target:active_before[idx].step({'kind':'observe','context':0,'subject':key,'relation':0,'value':value},self.update_count)
  new_active={idx:active_before[idx] for idx in active_before if idx in target}
  for idx in entrants:
   r,n=map(float,self.rates[idx]);mem=clone_memory(self.cfg,donor_snapshot,r,n)
   mem.step({'kind':'observe','context':0,'subject':key,'relation':0,'value':value},self.update_count)
   new_active[idx]=mem;self.promotions+=1
  if target!=set(active_before):self.switches+=1
  self.active=new_active;self.seen[key]=1;self.update_count+=1
 def query(self,key):
  if not self.active or not self.seen[key]:return None
  w=self.weights();pooled=np.zeros(self.values,dtype=np.float64);norm=0.
  for idx,mem in self.active.items():
   wi=w[idx];norm+=wi;slot=key;offset=slot*mem.k;a=mem.ids[offset];b=mem.ids[offset+1]
   occupied=int(bool(a))+int(bool(b));res=float(mem.residual[slot])/max(1,self.values-occupied)
   pooled+=wi*res
   if a:pooled[int(a)-1]+=wi*(float(mem.probs[offset])-res)
   if b:pooled[int(b)-1]+=wi*(float(mem.probs[offset+1])-res)
  if norm>0:pooled/=norm
  return int(np.argmax(pooled))
 def state_bytes_estimate(self):
  return int(self.rates.nbytes+self.log_prior.nbytes+self.log_weights.nbytes+sys.getsizeof(self.active)+sum(sys.getsizeof(i)+sys.getsizeof(m)+m.state_bytes_estimate() for i,m in self.active.items())+sys.getsizeof(self.seen))

def evaluate(cfg,profile,initial,method,events,snapshots):
 if method=='full_exact_bank_995':
  mem=earlier.ExactEventLikelihoodBank(cfg,initial,.995);bank='dense'
 elif method.startswith('top2_pruned_'):
  mem=PrunedLikelihoodBank(cfg,initial,int(method.rsplit('_',1)[1]));bank='pruned'
 else:
  scores,traces,state,_=previous.evaluate(cfg,profile,initial,method,events,snapshots);return scores,traces,state,{}
 scores={};traces={};seen=set()
 for i,(key,value) in enumerate(events):
  if bank=='dense':mem.observe(key,value)
  else:mem.observe(key,value)
  seen.add(key)
  if (i+1)%128==0:traces[i+1]=mem.rates_estimate()
  if i+1 in snapshots:
   hits=[];seen_hits=[]
   for subject,target in snapshots[i+1]:
    pred=mem.query(subject);hit=int(pred==target);hits.append(hit)
    if subject in seen:seen_hits.append(hit)
   scores[i+1]={'accuracy':statistics.mean(hits),'seen_accuracy':statistics.mean(seen_hits) if seen_hits else None,'coverage':len(seen)/cfg['subjects']}
 diag={'promotions':getattr(mem,'promotions',0),'active_switches':getattr(mem,'switches',0),'active_count':getattr(mem,'active_count',mem.k),'candidate_count':mem.k}
 return scores,traces,mem.state_bytes_estimate(),diag

def available_stat(seed_values):
 vals=[statistics.mean(x) for x in seed_values.values() if x]
 return {'mean':statistics.mean(vals),'sd':statistics.stdev(vals) if len(vals)>1 else 0.0,'per_seed':vals,'seeds_available':len(vals)}

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_pruned_likelihood_bank_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text())
 methods=cfg['methods'];out={'config':cfg,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'calibration':{},'summary':{},'rate_traces':{},'diagnostics':{}}
 cal={}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   condition=sampling['name']+'__'+profile['name'];pool=[base.generate_static(cfg,s,e,profile['initial_revision'],profile['initial_noise'],sampling) for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])]
   est=base.estimate_rates(cfg,pool,.004);cal[condition]=est;out['calibration'][condition]={'true':{'revision':profile['initial_revision'],'noise':profile['initial_noise']},'estimated':est}
 for sampling in cfg['key_sampling']:
  for profile in cfg['profiles']:
   cond=sampling['name']+'__'+profile['name'];initial=cal[cond]
   store={m:{cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods};seen={m:{cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods};coverage={cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']};times={m:[] for m in methods};states={m:[] for m in methods};rate_data={};diags={m:[] for m in methods}
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=previous.generate(cfg,seed,ep,profile,sampling)
     for method in methods:
      t=time.perf_counter();scores,traces,state,diag=evaluate(cfg,profile,initial,method,events,snapshots);times[method].append(time.perf_counter()-t);states[method].append(state);diags[method].append(diag)
      for cp,v in scores.items():
       store[method][cp][seed].append(v['accuracy']);seen[method][cp][seed].append(v['seen_accuracy'])
       if method=='last_write':coverage[cp][seed].append(v['coverage'])
      for cp,rates in traces.items():
       entry=rate_data.setdefault(method,{}).setdefault(str(cp),{'r':{s:[] for s in cfg['evaluation_seeds']},'n':{s:[] for s in cfg['evaluation_seeds']}})
       entry['r'][seed].append(rates['revision_probability']);entry['n'][seed].append(rates['noise_probability'])
   out['summary'][cond]={}
   for method in methods:
    out['summary'][cond][method]={}
    for cp in cfg['checkpoint_updates']:
     out['summary'][cond][method][str(cp)]={'accuracy':base.stat([statistics.mean(store[method][cp][s]) for s in cfg['evaluation_seeds']]),'seen_accuracy':base.stat([statistics.mean(seen[method][cp][s]) for s in cfg['evaluation_seeds']]),'coverage_mean':statistics.mean([statistics.mean(coverage[cp][s]) for s in cfg['evaluation_seeds']])}
    out['summary'][cond][method]['median_seconds_per_episode']=statistics.median(times[method]);out['summary'][cond][method]['state_bytes_mean']=statistics.mean(states[method]);out['diagnostics'].setdefault(cond,{})[method]={'mean_promotions':statistics.mean([x.get('promotions',0) for x in diags[method]]),'mean_active_switches':statistics.mean([x.get('active_switches',0) for x in diags[method]]),'active_count':diags[method][0].get('active_count'),'candidate_count':diags[method][0].get('candidate_count')}
   out['rate_traces'][cond]={m:{cp:{'revision':available_stat(v['r']),'noise':available_stat(v['n'])} for cp,v in bytime.items()} for m,bytime in rate_data.items()}
 c=cfg['predeclared_criteria'];checkpoint=str(cfg['phase_updates']+c['first_shift_plus_updates']);within=gain=0;state_ratio=0
 for cond in out['summary']:
  a=out['summary'][cond]['top2_pruned_6'][checkpoint]['accuracy']['mean'];full=out['summary'][cond]['full_exact_bank_995'][checkpoint]['accuracy']['mean'];window=out['summary'][cond]['top2_window_512_128'][checkpoint]['accuracy']['mean']
  within+=int(a>=full-c['accuracy_gap_to_full_bank_pp']/100);gain+=int(a>=window+.01)
  state_ratio=max(state_ratio,out['summary'][cond]['top2_pruned_6']['state_bytes_mean']/out['summary'][cond]['top2_frozen']['state_bytes_mean'])
 out['predeclared_criteria_check']={'primary_within_3pp_full_bank_conditions':within,'primary_gain_1pp_over_window_conditions':gain,'primary_max_state_multiple_of_top2':state_ratio,'passed':within>=c['min_conditions_within_full_bank_gap'] and gain>=c['min_conditions_gain_1pp_over_window'] and state_ratio<=c['max_state_multiple_of_single_top2'],'criteria':c}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 compact={'raw':path.relative_to(ROOT).as_posix(),'criteria':out['predeclared_criteria_check'],'accuracy':{cond:{m:{cp:round(out['summary'][cond][m][cp]['accuracy']['mean'],4) for cp in ['1536','2560','3072']} for m in methods} for cond in out['summary']},'runtime_state':{m:{'ms_per_episode':round(statistics.mean(out['summary'][cond][m]['median_seconds_per_episode'] for cond in out['summary'])*1000,2),'state_bytes':round(statistics.mean(out['summary'][cond][m]['state_bytes_mean'] for cond in out['summary']))} for m in methods}}
 print(json.dumps(compact,indent=2))
if __name__=='__main__':main()
