"""Exact candidate-bank filters for mutually exclusive revision/noise events."""
import sys
import numpy as np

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

