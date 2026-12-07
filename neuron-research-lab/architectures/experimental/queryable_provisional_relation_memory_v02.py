"""Queryable provisional relation memory using per-key log odds."""
from __future__ import annotations
import sys, math
from array import array
import numpy as np

class QueryableProvisionalRelationMemoryV02:
    """Maintain stable top-2 memory plus a queryable, rate-weighted candidate.

    Unsupported observations never block the stable update path. Per-key
    evidence updates log odds for candidate-is-current-relation versus
    candidate-is-noise. Queries mix the stable posterior and candidate delta
    using the resulting posterior probability.
    """
    def __init__(self,cfg,initial_rates,memory_class):
        from architectures.experimental.collapsed_event_likelihood_bank_v01 import CollapsedEventLikelihoodBank
        self.cfg=cfg;self.values=cfg['values'];self.subjects=cfg['subjects'];self.decay=float(cfg['provisional_evidence_decay'])
        self.bank=CollapsedEventLikelihoodBank(cfg,initial_rates,cfg['evidence_decay'],memory_class)
        S=self.subjects;self.candidate=bytearray(S);self.support=bytearray(S)
        self.log_odds=array('f',[0.])*S;self.updates=0;self.created=0;self.switches=0

    def _rates(self):return self.bank.rates_estimate()
    def _update_rate_posterior(self,key,value):
        model=self.bank;p=model._p_observed_under_shared_state(key,value);other=1.-p
        likelihood=p*(1.-model.revisions-model.noises)+other*(model.revisions+model.noises)/(model.values-1)
        model.log_weights=model.log_prior+model.decay*(model.log_weights-model.log_prior)+np.log(np.maximum(likelihood,1e-300))
        model.log_weights-=np.max(model.log_weights);w=model.weights()
        return float(w@model.revisions),float(w@model.noises)
    def _write(self,key,value,r,n):
        mem=self.bank.memory;mem.p_noise=n;mem.p_revision=r;mem.p_repeat=1.-r-n
        mem.r=r;mem.n=n;mem.c=1.-r-n;mem.rev=r/(self.values-1);mem.noise=n/(self.values-1)
        mem.step({'kind':'observe','context':0,'subject':key,'relation':0,'value':value},self.updates)
    def observe(self,key,value):
        mem=self.bank.memory;off=key*mem.k
        support=(not mem.seen[key]) or value+1 in (mem.ids[off],mem.ids[off+1])
        # Rate evidence always advances. Out-of-support values remain
        # queryable as provisional evidence without contaminating stable top-2.
        r,n=self._update_rate_posterior(key,value)
        r=max(1e-6,min(.95,r));n=max(1e-6,min(.95,n))
        old=self.candidate[key]-1
        if old>=0:
            # Evidence is retained but decays across events. A repeat of the
            # candidate is more likely under a true new relation than noise.
            self.log_odds[key]*=self.decay
            if value==old:
                self.log_odds[key]+=math.log(max(1e-9,1-r-n))-math.log(max(1e-9,n/(self.values-1)))
                self.support[key]=min(255,self.support[key]+1)
            elif support:
                self.log_odds[key]+=math.log(max(1e-9,(r+n)/(self.values-1)))-math.log(max(1e-9,1-r-n))
            else:
                # A different unsupported value begins a new hypothesis.
                self.switches+=1;self.candidate[key]=value+1;self.support[key]=1
                self.log_odds[key]=math.log(r)-math.log(n);self.created+=1
        elif not support:
            self.candidate[key]=value+1;self.support[key]=1
            # For a particular unseen destination, revision and noise have
            # equal 1/(V-1) factors; their rate ratio sets prior odds.
            self.log_odds[key]=math.log(r)-math.log(n);self.created+=1
        if support:self._write(key,value,r,n)
        self.bank.updates+=1
        self.updates+=1
        return {'candidate_active':self.candidate[key]!=0,'support':int(self.support[key])}

    def query(self,key):
        base=self.bank.query(key);candidate=self.candidate[key]-1
        if candidate<0:return base
        odds=max(-30.,min(30.,float(self.log_odds[key])))
        weight=1./(1.+math.exp(-odds))
        if candidate==base:return base
        # Conservative posterior mixture: take the base mode's categorical
        # mass and candidate hypothesis mass; return the larger component.
        mem=self.bank.memory;off=key*mem.k
        base_prob=0.
        if mem.ids[off]==base+1:base_prob=float(mem.probs[off])
        elif mem.ids[off+1]==base+1:base_prob=float(mem.probs[off+1])
        else:base_prob=float(mem.residual[key])/max(1,self.values-int(bool(mem.ids[off]))-int(bool(mem.ids[off+1])))
        return candidate if weight>(1.-weight)*base_prob else base

    def rates_estimate(self):return self.bank.rates_estimate()
    def state_bytes_estimate(self):
        return int(self.bank.state_bytes_estimate()+sum(sys.getsizeof(x) for x in (self.candidate,self.support,self.log_odds))+sys.getsizeof(self))
