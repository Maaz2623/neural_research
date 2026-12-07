"""Global change detection with sparse, per-key pre-shift snapshots."""
from __future__ import annotations
import math,sys
from array import array
import numpy as np

class GlobalShiftKeySnapshotsV03:
    """Detect a global event shift, snapshotting only keys touched in that block."""
    def __init__(self,cfg,initial_rates,memory_class,cap,threshold):
        from architectures.experimental.collapsed_event_likelihood_bank_v01 import CollapsedEventLikelihoodBank
        self.cfg=cfg;self.values=cfg['values'];self.subjects=cfg['subjects'];self.cap=int(cap)
        self.window=int(cfg['global_detector_window']);self.threshold=float(threshold)
        self.decay=float(cfg['snapshot_score_decay']);self.penalty=float(cfg['snapshot_log_prior_penalty']);self.temperature=float(cfg['query_temperature'])
        self.memory=CollapsedEventLikelihoodBank(cfg,initial_rates,cfg['evidence_decay'],memory_class)
        S=self.subjects
        self.head=array('i',[-1])*S;self.count=bytearray(S);self.nxt=array('i')
        self.snap_ids=bytearray();self.snap_probs=array('f');self.snap_resid=array('f');self.snap_seen=bytearray()
        self.snap_r=array('f');self.snap_n=array('f');self.snap_odds=array('f')
        self.back_ids=bytearray(S*2);self.back_probs=array('f',[0.])*(S*2);self.back_resid=array('f',[0.])*S
        self.back_seen=bytearray(S);self.back_r=array('f',[0.])*S;self.back_n=array('f',[0.])*S
        self.block_surprise=0.;self.block_evidence=array('d',[0.])*S
        self.touched=bytearray(S);self.touched_keys=[];self.block_count=0;self.previous_block_mean=None
        self.updates=0;self.branch_count=0;self.pre_shift_global_triggers=0;self.global_jumps=[];self.branches=[]
        self._save_boundary()

    def _state(self,key):
        mem=self.memory.memory;off=key*mem.k
        return (int(mem.ids[off]),int(mem.ids[off+1]),float(mem.probs[off]),float(mem.probs[off+1]),float(mem.residual[key]),int(mem.seen[key]),float(mem.r),float(mem.n))
    def _boundary_state(self,key):
        off=key*2
        return (self.back_ids[off],self.back_ids[off+1],float(self.back_probs[off]),float(self.back_probs[off+1]),
          float(self.back_resid[key]),int(self.back_seen[key]),float(self.back_r[key]),float(self.back_n[key]))
    def _save_boundary(self):
        for key in range(self.subjects):
            state=self._state(key);a,b,pa,pb,res,seen,r,n=state;off=key*2
            self.back_ids[off]=a;self.back_ids[off+1]=b;self.back_probs[off]=pa;self.back_probs[off+1]=pb
            self.back_resid[key]=res;self.back_seen[key]=seen;self.back_r[key]=r;self.back_n[key]=n
    def _latent_p(self,state,value):
        a,b,pa,pb,res,seen,_,_=state
        if not seen:return 1./self.values
        if a==value+1:return pa
        if b==value+1:return pb
        return res/max(1,self.values-int(bool(a))-int(bool(b)))
    def _event_p(self,state,value):
        py=self._latent_p(state,value);r,n=state[6],state[7]
        return max(py*(1-r-n)+(1-py)*(r+n)/(self.values-1),1e-300)
    def _snap_state(self,index):
        off=index*2
        return (self.snap_ids[off],self.snap_ids[off+1],float(self.snap_probs[off]),float(self.snap_probs[off+1]),
          float(self.snap_resid[index]),int(self.snap_seen[index]),float(self.snap_r[index]),float(self.snap_n[index]))
    def _add_snap(self,key,state,odds):
        a,b,pa,pb,res,seen,r,n=state;idx=len(self.snap_odds);self.snap_ids.extend((a,b));self.snap_probs.extend((pa,pb))
        self.snap_resid.append(res);self.snap_seen.append(seen);self.snap_r.append(r);self.snap_n.append(n);self.snap_odds.append(odds)
        self.nxt.append(self.head[key]);self.head[key]=idx;self.count[key]+=1
    def _replace_snap(self,index,state,odds):
        a,b,pa,pb,res,seen,r,n=state;off=index*2
        self.snap_ids[off]=a;self.snap_ids[off+1]=b;self.snap_probs[off]=pa;self.snap_probs[off+1]=pb
        self.snap_resid[index]=res;self.snap_seen[index]=seen;self.snap_r[index]=r;self.snap_n[index]=n;self.snap_odds[index]=odds

    def observe(self,key,value):
        current=self._state(key);pcur=self._event_p(current,value);logcur=math.log(pcur)
        idx=int(self.head[key])
        while idx>=0:
            old=self._snap_state(idx);self.snap_odds[idx]=self.decay*self.snap_odds[idx]+math.log(self._event_p(old,value))-logcur
            idx=self.nxt[idx]
        if not self.touched[key]:self.touched[key]=1;self.touched_keys.append(key)
        self.block_evidence[key]+=math.log(self._event_p(self._boundary_state(key),value))-logcur
        self.block_surprise+=-logcur
        self.memory.observe(key,value,self.updates);self.updates+=1;self.block_count+=1
        triggered=False;jump=0.
        if self.block_count==self.window:
            mean=self.block_surprise/self.window
            if self.previous_block_mean is not None:
                jump=mean-self.previous_block_mean;self.global_jumps.append({'update':self.updates,'jump':jump})
                if jump>self.threshold and self.cap:
                    if self.updates<=self.cfg['phase_updates']:self.pre_shift_global_triggers+=1
                    for subject in self.touched_keys:
                        state=self._boundary_state(subject);odds=-self.penalty+float(self.block_evidence[subject]);count=int(self.count[subject])
                        created=False
                        if count<self.cap:self._add_snap(subject,state,odds);created=True
                        else:
                            idx=int(self.head[subject]);weak=idx
                            while idx>=0:
                                if self.snap_odds[idx]<self.snap_odds[weak]:weak=idx
                                idx=self.nxt[idx]
                            if odds>self.snap_odds[weak]:self._replace_snap(weak,state,odds);created=True
                        if created:
                            triggered=True
                            self.branch_count+=1
                            self.branches.append({'update':self.updates,'key':subject,'jump':jump,'log_odds':odds})
            self.previous_block_mean=mean;self.block_surprise=0.;self.block_count=0
            for subject in self.touched_keys:self.block_evidence[subject]=0.;self.touched[subject]=0
            self.touched_keys.clear();self._save_boundary()
        return {'global_jump':jump,'snapshot_created':triggered}

    def _distribution(self,state):
        a,b,pa,pb,res,seen,_,_=state
        if not seen:return np.full(self.values,1/self.values,dtype=np.float64)
        base=res/max(1,self.values-int(bool(a))-int(bool(b)));p=np.full(self.values,base,dtype=np.float64)
        if a:p[a-1]+=pa-base
        if b:p[b-1]+=pb-base
        return p
    def query(self,key):
        if not self.count[key]:return self.memory.query(key)
        indexes=[];idx=int(self.head[key])
        while idx>=0:indexes.append(idx);idx=self.nxt[idx]
        scores=np.asarray([0.]+[float(self.snap_odds[i]) for i in indexes],dtype=np.float64)*self.temperature
        scores-=np.max(scores);w=np.exp(scores);w/=w.sum();posterior=w[0]*self._distribution(self._state(key))
        for wi,i in zip(w[1:],indexes):posterior+=wi*self._distribution(self._snap_state(i))
        return int(np.argmax(posterior))
    def rates_estimate(self):return self.memory.rates_estimate()
    def state_bytes_estimate(self):
        arrays=(self.head,self.count,self.nxt,self.snap_ids,self.snap_probs,self.snap_resid,self.snap_seen,self.snap_r,self.snap_n,self.snap_odds,
          self.back_ids,self.back_probs,self.back_resid,self.back_seen,self.back_r,self.back_n,self.block_evidence,self.touched)
        return int(self.memory.state_bytes_estimate()+sum(sys.getsizeof(x) for x in arrays)+sys.getsizeof(self.touched_keys)+sum(sys.getsizeof(k) for k in self.touched_keys)+sys.getsizeof(self))
