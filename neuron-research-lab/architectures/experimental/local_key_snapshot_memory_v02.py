"""Dynamically packed per-key posterior snapshots with one shared rate model."""
from __future__ import annotations
import math,sys
from array import array
import numpy as np

class LocalKeySnapshotMemoryV02:
    """Branch one key's state on calibrated local surprise; allocate only on branch."""
    def __init__(self,cfg,initial_rates,memory_class,cap,threshold):
        from architectures.experimental.collapsed_event_likelihood_bank_v01 import CollapsedEventLikelihoodBank
        self.cfg=cfg;self.values=cfg['values'];self.subjects=cfg['subjects'];self.cap=int(cap)
        self.block_size=int(cfg['local_block_size']);self.cooldown=int(cfg['local_branch_cooldown'])
        self.threshold=float(threshold);self.decay=float(cfg['local_snapshot_score_decay'])
        self.penalty=float(cfg['local_snapshot_log_prior_penalty']);self.temperature=float(cfg['local_query_temperature'])
        self.memory=CollapsedEventLikelihoodBank(cfg,initial_rates,cfg['evidence_decay'],memory_class)
        self.snap_head=array('i',[-1])*self.subjects;self.snap_count=bytearray(self.subjects);self.snap_next=array('i')
        self.snap_ids=bytearray();self.snap_probs=array('f');self.snap_residual=array('f');self.snap_seen=bytearray()
        self.snap_r=array('f');self.snap_n=array('f');self.snap_odds=array('f')
        S=self.subjects;B=self.block_size
        self.local_count=array('I',[0])*S;self.block_loss=array('f',[0.])*S;self.block_log_ratio=array('f',[0.])*S
        self.start_ids=bytearray(S*2);self.start_probs=array('f',[0.])*(S*2);self.start_residual=array('f',[0.])*S
        self.start_seen=bytearray(S);self.start_r=array('f',[0.])*S;self.start_n=array('f',[0.])*S
        self.previous_mean=array('f',[0.])*S;self.has_previous=bytearray(S);self.last_branch=array('i',[-self.cooldown])*S
        self.updates=0;self.branch_count=0;self.pre_shift_branches=0;self.keys_branched=bytearray(S);self.branches=[]

    def _current(self,key):
        mem=self.memory.memory;off=key*mem.k
        return (int(mem.ids[off]),int(mem.ids[off+1]),float(mem.probs[off]),float(mem.probs[off+1]),float(mem.residual[key]),int(mem.seen[key]),float(mem.r),float(mem.n))
    @staticmethod
    def _latent_probability(state,value,V):
        a,b,pa,pb,resid,seen,_,_=state
        if not seen:return 1.0/V
        if a==value+1:return pa
        if b==value+1:return pb
        return resid/max(1,V-int(bool(a))-int(bool(b)))
    def _probability(self,state,value):
        py=self._latent_probability(state,value,self.values);r,n=state[6],state[7]
        return max(py*(1-r-n)+(1-py)*(r+n)/(self.values-1),1e-300)
    def _save_start(self,key,state):
        a,b,pa,pb,res,seen,r,n=state;off=key*2
        self.start_ids[off]=a;self.start_ids[off+1]=b;self.start_probs[off]=pa;self.start_probs[off+1]=pb
        self.start_residual[key]=res;self.start_seen[key]=seen;self.start_r[key]=r;self.start_n[key]=n
    def _start(self,key):
        off=key*2
        return (self.start_ids[off],self.start_ids[off+1],float(self.start_probs[off]),float(self.start_probs[off+1]),
                float(self.start_residual[key]),int(self.start_seen[key]),float(self.start_r[key]),float(self.start_n[key]))
    def _snapshot(self,index):
        off=index*2
        return (self.snap_ids[off],self.snap_ids[off+1],float(self.snap_probs[off]),float(self.snap_probs[off+1]),
                float(self.snap_residual[index]),int(self.snap_seen[index]),float(self.snap_r[index]),float(self.snap_n[index]))
    def _append_snapshot(self,state,odds):
        a,b,pa,pb,res,seen,r,n=state;self.snap_ids.extend((a,b));self.snap_probs.extend((pa,pb))
        self.snap_residual.append(res);self.snap_seen.append(seen);self.snap_r.append(r);self.snap_n.append(n);self.snap_odds.append(odds)
        return len(self.snap_odds)-1
    def _replace_snapshot(self,index,state,odds):
        a,b,pa,pb,res,seen,r,n=state;off=index*2
        self.snap_ids[off]=a;self.snap_ids[off+1]=b;self.snap_probs[off]=pa;self.snap_probs[off+1]=pb
        self.snap_residual[index]=res;self.snap_seen[index]=seen;self.snap_r[index]=r;self.snap_n[index]=n;self.snap_odds[index]=odds

    def observe(self,key,value):
        current=self._current(key);p_current=self._probability(current,value);log_current=math.log(p_current)
        index=int(self.snap_head[key])
        while index>=0:
            old=self._snapshot(index);self.snap_odds[index]=self.decay*self.snap_odds[index]+math.log(self._probability(old,value))-log_current
            index=self.snap_next[index]
        local=int(self.local_count[key])
        if local%self.block_size==0:self._save_start(key,current);self.block_log_ratio[key]=0.
        self.block_log_ratio[key]+=math.log(self._probability(self._start(key),value))-log_current
        self.block_loss[key]+=-log_current
        self.memory.observe(key,value,self.updates);self.updates+=1;local+=1;self.local_count[key]=local
        branched=False
        if local%self.block_size==0:
            mean=float(self.block_loss[key]/self.block_size);jump=mean-float(self.previous_mean[key]) if self.has_previous[key] else 0.
            if self.has_previous[key] and jump>self.threshold and local-int(self.last_branch[key])>=self.cooldown and self.cap:
                start=self._start(key);odds=-self.penalty+float(self.block_log_ratio[key]);count=int(self.snap_count[key])
                if count<self.cap:
                    idx=self._append_snapshot(start,odds);self.snap_next.append(self.snap_head[key]);self.snap_head[key]=idx
                    self.snap_count[key]=count+1;branched=True
                else:
                    idx=int(self.snap_head[key]);weak=idx
                    while idx>=0:
                        if self.snap_odds[idx]<self.snap_odds[weak]:weak=idx
                        idx=self.snap_next[idx]
                    if odds>self.snap_odds[weak]:self._replace_snapshot(weak,start,odds);branched=True
                if branched:
                    self.last_branch[key]=local;self.branch_count+=1;self.keys_branched[key]=1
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
        indexes=[];idx=int(self.snap_head[key])
        while idx>=0:indexes.append(idx);idx=self.snap_next[idx]
        if not indexes:return self.memory.query(key)
        scores=np.asarray([0.]+[float(self.snap_odds[i]) for i in indexes],dtype=np.float64)*self.temperature
        scores-=np.max(scores);weights=np.exp(scores);weights/=weights.sum();posterior=weights[0]*self._distribution(self._current(key))
        for w,index in zip(weights[1:],indexes):posterior+=w*self._distribution(self._snapshot(index))
        return int(np.argmax(posterior))
    def state_bytes_estimate(self):
        arrays=(self.snap_head,self.snap_count,self.snap_next,self.snap_ids,self.snap_probs,self.snap_residual,self.snap_seen,self.snap_r,self.snap_n,self.snap_odds,
          self.local_count,self.block_loss,self.block_log_ratio,self.start_ids,self.start_probs,self.start_residual,
          self.start_seen,self.start_r,self.start_n,self.previous_mean,self.has_previous,self.last_branch,self.keys_branched)
        return int(self.memory.state_bytes_estimate()+sum(sys.getsizeof(x) for x in arrays)+sys.getsizeof(self))
