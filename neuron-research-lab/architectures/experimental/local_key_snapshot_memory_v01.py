"""Packed key-local posterior snapshots with one shared rate estimator."""
from __future__ import annotations
import math,sys
from array import array
import numpy as np

class LocalKeySnapshotMemoryV01:
    """Branch only a key's top-2 state when its calibrated local loss jumps."""
    def __init__(self,cfg,initial_rates,memory_class,cap,threshold):
        from architectures.experimental.collapsed_event_likelihood_bank_v01 import CollapsedEventLikelihoodBank
        self.cfg=cfg;self.values=cfg['values'];self.subjects=cfg['subjects'];self.cap=int(cap)
        self.block_size=int(cfg['local_block_size']);self.cooldown=int(cfg['local_branch_cooldown'])
        self.threshold=float(threshold);self.decay=float(cfg['local_snapshot_score_decay'])
        self.penalty=float(cfg['local_snapshot_log_prior_penalty']);self.temperature=float(cfg['local_query_temperature'])
        self.memory=CollapsedEventLikelihoodBank(cfg,initial_rates,cfg['evidence_decay'],memory_class)
        S=self.subjects;C=self.cap;B=self.block_size
        self.snap_count=bytearray(S);self.snap_ids=bytearray(S*C*2);self.snap_probs=array('f',[0.])*(S*C*2)
        self.snap_residual=array('f',[0.])*(S*C);self.snap_seen=bytearray(S*C)
        self.snap_r=array('f',[0.])*(S*C);self.snap_n=array('f',[0.])*(S*C);self.snap_odds=array('f',[0.])*(S*C)
        self.local_count=array('I',[0])*S;self.block_loss=array('f',[0.])*S;self.block_log_ratio=array('f',[0.])*S
        self.start_ids=bytearray(S*2);self.start_probs=array('f',[0.])*(S*2);self.start_residual=array('f',[0.])*S
        self.start_seen=bytearray(S);self.start_r=array('f',[0.])*S;self.start_n=array('f',[0.])*S
        self.previous_mean=array('f',[0.])*S;self.has_previous=bytearray(S)
        self.last_branch=array('i',[-self.cooldown])*S
        self.updates=0;self.branch_count=0;self.pre_shift_branches=0;self.keys_branched=bytearray(S)
        self.branches=[] # audit only; excluded from deployed-state estimate

    def _current(self,key,rates=None):
        mem=self.memory.memory;offset=key*mem.k
        if rates is None:rates={'revision_probability':mem.r,'noise_probability':mem.n}
        return (int(mem.ids[offset]),int(mem.ids[offset+1]),float(mem.probs[offset]),float(mem.probs[offset+1]),
                float(mem.residual[key]),int(mem.seen[key]),float(rates['revision_probability']),float(rates['noise_probability']))

    @staticmethod
    def _latent_probability(state,value,V):
        a,b,pa,pb,residual,seen,_,_=state
        if not seen:return 1.0/V
        if a==value+1:return pa
        if b==value+1:return pb
        return residual/max(1,V-int(bool(a))-int(bool(b)))

    def _probability(self,state,value):
        py=self._latent_probability(state,value,self.values);r,n=state[6],state[7]
        return max(py*(1-r-n)+(1-py)*(r+n)/(self.values-1),1e-300)

    def _save_block_start(self,key,state):
        a,b,pa,pb,res,seen,r,n=state;off=key*2
        self.start_ids[off]=a;self.start_ids[off+1]=b;self.start_probs[off]=pa;self.start_probs[off+1]=pb
        self.start_residual[key]=res;self.start_seen[key]=seen;self.start_r[key]=r;self.start_n[key]=n

    def _block_start(self,key):
        off=key*2
        return (self.start_ids[off],self.start_ids[off+1],float(self.start_probs[off]),float(self.start_probs[off+1]),
                float(self.start_residual[key]),int(self.start_seen[key]),float(self.start_r[key]),float(self.start_n[key]))

    def _snapshot_state(self,key,index):
        slot=key*self.cap+index;off=slot*2
        return (self.snap_ids[off],self.snap_ids[off+1],float(self.snap_probs[off]),float(self.snap_probs[off+1]),
                float(self.snap_residual[slot]),int(self.snap_seen[slot]),float(self.snap_r[slot]),float(self.snap_n[slot]))

    def _store_snapshot(self,key,index,state,odds):
        slot=key*self.cap+index;off=slot*2;a,b,pa,pb,res,seen,r,n=state
        self.snap_ids[off]=a;self.snap_ids[off+1]=b;self.snap_probs[off]=pa;self.snap_probs[off+1]=pb
        self.snap_residual[slot]=res;self.snap_seen[slot]=seen;self.snap_r[slot]=r;self.snap_n[slot]=n;self.snap_odds[slot]=odds

    def observe(self,key,value):
        current=self._current(key);p_current=self._probability(current,value);log_current=math.log(p_current)
        count=int(self.snap_count[key])
        for j in range(count):
            slot=key*self.cap+j;old=self._snapshot_state(key,j)
            self.snap_odds[slot]=self.decay*self.snap_odds[slot]+math.log(self._probability(old,value))-log_current
        local=int(self.local_count[key])
        if local%self.block_size==0:
            self._save_block_start(key,current);self.block_log_ratio[key]=0.
        self.block_log_ratio[key]+=math.log(self._probability(self._block_start(key),value))-log_current
        self.block_loss[key]+=-log_current
        self.memory.observe(key,value,self.updates);self.updates+=1;local+=1;self.local_count[key]=local
        branched=False
        if local%self.block_size==0:
            mean=float(self.block_loss[key]/self.block_size);previous=float(self.previous_mean[key]);jump=mean-previous if self.has_previous[key] else 0.
            if self.has_previous[key] and jump>self.threshold and local-int(self.last_branch[key])>=self.cooldown and self.cap>0:
                start=self._block_start(key);odds=-self.penalty+float(self.block_log_ratio[key])
                if count<self.cap:index=count;self.snap_count[key]=count+1;branched=True
                else:
                    index=min(range(count),key=lambda j:self.snap_odds[key*self.cap+j])
                    if odds>float(self.snap_odds[key*self.cap+index]):branched=True
                if branched:
                    self._store_snapshot(key,index,start,odds);self.last_branch[key]=local;self.branch_count+=1;self.keys_branched[key]=1
                    if self.updates<=self.cfg['phase_updates']:self.pre_shift_branches+=1
                    self.branches.append({'update':self.updates,'key':key,'jump':jump,'log_odds':odds})
            self.previous_mean[key]=mean;self.has_previous[key]=1;self.block_loss[key]=0.;self.block_log_ratio[key]=0.
        return {'branch_created':branched}

    def _distribution(self,state):
        a,b,pa,pb,resid,seen,_,_=state
        if not seen:return np.full(self.values,1/self.values,dtype=np.float64)
        base=resid/max(1,self.values-int(bool(a))-int(bool(b)));p=np.full(self.values,base,dtype=np.float64)
        if a:p[a-1]+=pa-base
        if b:p[b-1]+=pb-base
        return p

    def query(self,key):
        count=int(self.snap_count[key])
        if not count:return self.memory.query(key)
        scores=np.empty(count+1,dtype=np.float64);scores[0]=0.
        for j in range(count):scores[j+1]=float(self.snap_odds[key*self.cap+j])
        scores*=self.temperature;scores-=np.max(scores);weights=np.exp(scores);weights/=weights.sum()
        posterior=weights[0]*self._distribution(self._current(key))
        for j in range(count):posterior+=weights[j+1]*self._distribution(self._snapshot_state(key,j))
        return int(np.argmax(posterior))

    def state_bytes_estimate(self):
        arrays=(self.snap_count,self.snap_ids,self.snap_probs,self.snap_residual,self.snap_seen,self.snap_r,self.snap_n,self.snap_odds,
                self.local_count,self.block_loss,self.block_log_ratio,self.start_ids,self.start_probs,self.start_residual,
                self.start_seen,self.start_r,self.start_n,self.previous_mean,self.has_previous,self.last_branch,self.keys_branched)
        return int(self.memory.state_bytes_estimate()+sum(sys.getsizeof(x) for x in arrays)+sys.getsizeof(self))
