"""Shared top-2 memory with a discounted Bayesian bank over event rates."""
import sys
import numpy as np

class CollapsedEventLikelihoodBank:
 """Rate hypotheses share one top-2 latent memory, avoiding K memory tables."""
 def __init__(self,cfg,initial_rates,decay,memory_class):
  self.values=cfg['values'];self.subjects=cfg['subjects'];self.decay=float(decay)
  self.memory=memory_class(1,self.subjects,1,self.values,initial_rates['revision_probability'],initial_rates['noise_probability'],2)
  pairs=[(r,n) for r in cfg['candidate_revision_rates'] for n in cfg['candidate_noise_rates'] if r+n<.95]
  self.rates=np.asarray(pairs,dtype=np.float32);self.revisions=self.rates[:,0].astype(np.float64);self.noises=self.rates[:,1].astype(np.float64);self.k=len(pairs)
  sd=cfg['prior_rate_sd'];lp=-.5*((self.revisions-initial_rates['revision_probability'])/sd)**2-.5*((self.noises-initial_rates['noise_probability'])/sd)**2
  lp-=np.max(lp);self.log_prior=lp-np.log(np.exp(lp).sum());self.log_weights=self.log_prior.copy()
  self.updates=0
 def _p_observed_under_shared_state(self,key,value):
  mem=self.memory
  if not mem.seen[key]:return 1.0/self.values
  offset=key*mem.k;a=mem.ids[offset];b=mem.ids[offset+1]
  if a==value+1:return float(mem.probs[offset])
  if b==value+1:return float(mem.probs[offset+1])
  return float(mem.residual[key])/max(1,self.values-int(bool(a))-int(bool(b)))
 def observe(self,key,value,step_index=0):
  p=self._p_observed_under_shared_state(key,value);other=1.-p
  likelihood=p*(1.-self.revisions-self.noises)+other*(self.revisions+self.noises)/(self.values-1)
  self.log_weights=self.log_prior+self.decay*(self.log_weights-self.log_prior)+np.log(np.maximum(likelihood,1e-300))
  self.log_weights-=np.max(self.log_weights);weights=self.weights()
  r=float(weights@self.revisions);n=float(weights@self.noises)
  self.memory.p_noise=n;self.memory.p_revision=r;self.memory.p_repeat=1.-r-n
  self.memory.r=r;self.memory.n=n;self.memory.c=1.-r-n;self.memory.rev=r/(self.values-1);self.memory.noise=n/(self.values-1)
  self.memory.step({'kind':'observe','context':0,'subject':key,'relation':0,'value':value},step_index);self.updates+=1
 def weights(self):
  x=np.exp(self.log_weights-np.max(self.log_weights));return x/x.sum()
 def rates_estimate(self):
  w=self.weights();return {'revision_probability':float(w@self.revisions),'noise_probability':float(w@self.noises)}
 def query(self,key):
  return self.memory.step({'kind':'query','context':0,'subject':key,'relation':0},self.updates+key)
 def state_bytes_estimate(self):
  return int(self.memory.state_bytes_estimate()+self.rates.nbytes+self.log_prior.nbytes+self.log_weights.nbytes+sys.getsizeof(self))
