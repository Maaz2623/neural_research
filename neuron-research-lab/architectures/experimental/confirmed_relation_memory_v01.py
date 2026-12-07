"""Per-key confirmation gate over a shared adaptive relational posterior."""
from __future__ import annotations
import sys
from array import array
import numpy as np

class ConfirmedRelationMemoryV01:
    """Delay writes of out-of-support observations until they recur locally.

    Rate evidence is updated on every event. A value outside a key's retained
    top-2 support is held as a pending relation; after enough matching events,
    its observations are applied to the relational posterior. Pending values
    expire after a bounded number of observations of that key.
    """
    def __init__(self,cfg,initial_rates,memory_class,confirm_repetitions):
        from architectures.experimental.collapsed_event_likelihood_bank_v01 import CollapsedEventLikelihoodBank
        self.cfg=cfg;self.subjects=cfg['subjects'];self.values=cfg['values'];self.confirm=int(confirm_repetitions)
        self.timeout=int(cfg['pending_timeout']);self.bank=CollapsedEventLikelihoodBank(cfg,initial_rates,cfg['evidence_decay'],memory_class)
        S=self.subjects
        self.pending_value=bytearray(S);self.pending_support=bytearray(S);self.pending_age=bytearray(S)
        self.pending_r=array('f',[0.])*S;self.pending_n=array('f',[0.])*S
        self.updates=0;self.gated=0;self.commits=0;self.expired=0;self.replaced=0

    def _update_rate_posterior(self,key,value):
        model=self.bank;p=model._p_observed_under_shared_state(key,value);other=1.-p
        likelihood=p*(1.-model.revisions-model.noises)+other*(model.revisions+model.noises)/(model.values-1)
        model.log_weights=model.log_prior+model.decay*(model.log_weights-model.log_prior)+np.log(np.maximum(likelihood,1e-300))
        model.log_weights-=np.max(model.log_weights);w=model.weights();r=float(w@model.revisions);n=float(w@model.noises)
        return r,n

    def _write(self,key,value,r,n,step):
        mem=self.bank.memory;mem.p_noise=n;mem.p_revision=r;mem.p_repeat=1.-r-n
        mem.r=r;mem.n=n;mem.c=1.-r-n;mem.rev=r/(self.values-1);mem.noise=n/(self.values-1)
        mem.step({'kind':'observe','context':0,'subject':key,'relation':0,'value':value},step)

    def observe(self,key,value):
        mem=self.bank.memory;off=key*mem.k
        in_support=(not mem.seen[key]) or value+1 in (mem.ids[off],mem.ids[off+1])
        r,n=self._update_rate_posterior(key,value);age=int(self.pending_age[key])
        if age:self.pending_age[key]=min(255,age+1)
        if age and self.pending_age[key]>self.timeout:
            self.pending_value[key]=0;self.pending_support[key]=0;self.pending_age[key]=0;self.expired+=1
            age=0
        pending=self.pending_value[key]-1
        if pending>=0 and value==pending:
            self.pending_support[key]+=1;self.gated+=1
            if self.pending_support[key]>=self.confirm:
                prior_count=int(self.pending_support[key])-1
                for j in range(prior_count):
                    self._write(key,pending,float(self.pending_r[key]),float(self.pending_n[key]),self.updates-prior_count+j)
                self._write(key,value,r,n,self.updates);self.pending_value[key]=0;self.pending_support[key]=0
                self.pending_age[key]=0;self.commits+=1;self.updates+=1;self.bank.updates+=1
                return {'action':'commit','rate_revision':r,'rate_noise':n}
            self.updates+=1;self.bank.updates+=1
            return {'action':'hold','rate_revision':r,'rate_noise':n}
        if pending>=0 and not in_support and value!=pending:
            self.replaced+=1
        if not in_support:
            self.pending_value[key]=value+1;self.pending_support[key]=1;self.pending_age[key]=1
            self.pending_r[key]=r;self.pending_n[key]=n;self.gated+=1
            self.updates+=1;self.bank.updates+=1
            return {'action':'pending','rate_revision':r,'rate_noise':n}
        self.pending_value[key]=0;self.pending_support[key]=0;self.pending_age[key]=0
        self._write(key,value,r,n,self.updates);self.updates+=1;self.bank.updates+=1
        return {'action':'write','rate_revision':r,'rate_noise':n}

    def query(self,key):return self.bank.query(key)
    def rates_estimate(self):return self.bank.rates_estimate()
    def state_bytes_estimate(self):
        return int(self.bank.state_bytes_estimate()+sum(sys.getsizeof(x) for x in (self.pending_value,self.pending_support,self.pending_age,self.pending_r,self.pending_n))+sys.getsizeof(self))
