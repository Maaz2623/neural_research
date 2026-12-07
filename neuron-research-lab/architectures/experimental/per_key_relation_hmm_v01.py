> **Superseded for this synthetic benchmark:** this version models revision followed by independent observation noise. The dataset generator instead selects mutually exclusive revision/noise/stable events. See corrected V04: `experiments/milestone_08/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.md`. Historical implementation, raw result, and measurements remain preserved for audit.

"""Per-key categorical Bayes filter for relation revision plus observation noise."""
from __future__ import annotations
import sys
import numpy as np

class PerKeyRelationHMMV01:
    """Factorized exact filter when relations evolve independently per key.

    Each key stores P(z_k | its observations), where z_k is its current latent
    relation. An event applies a revision transition, then a noisy categorical
    observation likelihood. This is not an event-count heuristic: the stored
    state is a normalized posterior over all values.
    """
    def __init__(self,subjects,values,revision_probability,noise_probability,dtype=np.float32,top_m=None):
        self.subjects=int(subjects);self.values=int(values)
        self.dtype=np.dtype(dtype);self.top_m=None if top_m is None else int(top_m)
        if self.top_m is not None and not 1<=self.top_m<=self.values:raise ValueError('top_m must be within the value vocabulary')
        if self.top_m is None or self.top_m==self.values:
            self.belief=np.full((subjects,values),1./values,dtype=self.dtype)
            self.sparse_ids=self.sparse_probs=self.residual=None
        else:
            if values>255:raise ValueError('sparse uint8 ids support at most 255 values')
            self.belief=None
            self.sparse_ids=np.tile(np.arange(self.top_m,dtype=np.uint8),(subjects,1))
            self.sparse_probs=np.full((subjects,self.top_m),1./values,dtype=self.dtype)
            self.residual=np.full(subjects,(values-self.top_m)/values,dtype=self.dtype)
        self.seen=bytearray(subjects);self.set_rates(revision_probability,noise_probability)
        self.updates=0
    def set_rates(self,r,n):
        if r<0 or n<0 or r+n>=1:raise ValueError('rates must be nonnegative and sum below one')
        self.r=float(r);self.n=float(n)
        V=self.values
        self.same_transition=1.-self.r;self.other_transition=self.r/(V-1)
        self.same_observation=1.-self.n;self.other_observation=self.n/(V-1)
    def observe(self,key,value):
        if self.belief is None:
            p=np.full(self.values,float(self.residual[key])/max(1,self.values-self.top_m),dtype=np.float64)
            p[self.sparse_ids[key]]=self.sparse_probs[key].astype(np.float64)
        else:p=self.belief[key].astype(np.float64)
        # z' = z with 1-r, otherwise uniformly choose one of V-1 relations.
        predicted=p*self.same_transition+(1.-p)*self.other_transition
        predicted*=self.other_observation
        predicted[value]=((p[value]*self.same_transition+(1.-p[value])*self.other_transition)*self.same_observation)
        normalizer=predicted.sum()
        posterior=predicted/max(normalizer,1e-300)
        if self.belief is not None and self.top_m is not None and self.top_m<self.values:
            keep=np.argpartition(posterior,-self.top_m)[-self.top_m:]
            sparse=np.zeros(self.values,dtype=np.float64);sparse[keep]=posterior[keep]
            posterior=sparse/max(sparse.sum(),1e-300)
        if self.belief is not None:self.belief[key]=posterior.astype(self.dtype)
        else:
            keep=np.argpartition(posterior,-self.top_m)[-self.top_m:]
            keep=keep[np.argsort(posterior[keep])[::-1]]
            omitted=np.ones(self.values,dtype=bool);omitted[keep]=False
            self.sparse_ids[key]=keep.astype(np.uint8);self.sparse_probs[key]=posterior[keep].astype(self.dtype)
            self.residual[key]=posterior[omitted].sum()
        self.seen[key]=1;self.updates+=1
    def query(self,key):
        if self.belief is not None:return int(np.argmax(self.belief[key]))
        j=int(np.argmax(self.sparse_probs[key]));best=float(self.sparse_probs[key,j]);omitted=self.residual[key]/max(1,self.values-self.top_m)
        if omitted>best:
            mask=np.ones(self.values,dtype=bool);mask[self.sparse_ids[key]]=False
            return int(np.flatnonzero(mask)[0])
        return int(self.sparse_ids[key,j])
    def posterior(self,key):
        if self.belief is not None:return self.belief[key].copy()
        p=np.full(self.values,float(self.residual[key])/max(1,self.values-self.top_m),dtype=np.float32);p[self.sparse_ids[key]]=self.sparse_probs[key];return p
    def state_bytes_estimate(self):
        arrays=self.belief.nbytes if self.belief is not None else self.sparse_ids.nbytes+self.sparse_probs.nbytes+self.residual.nbytes
        return int(arrays+sys.getsizeof(self.seen)+sys.getsizeof(self))

class DirectSparseRelationHMMV02(PerKeyRelationHMMV01):
    """Top-m-plus-uniform-tail filter without dense reconstruction on updates."""
    def observe(self,key,value):
        if self.belief is not None or self.top_m is None or self.top_m>=self.values:
            return super().observe(key,value)
        V=self.values;m=self.top_m;ids=self.sparse_ids[key].astype(np.int64)
        probs=self.sparse_probs[key].astype(np.float64);tail_count=V-m
        tail=float(self.residual[key])/tail_count
        A=1.-self.r-self.r/(V-1);B=self.r/(V-1);other_obs=self.n/(V-1);same_obs=1.-self.n
        q_exp=A*probs+B;q_tail=A*tail+B
        tracked={int(v):i for i,v in enumerate(ids)}
        in_tracked=value in tracked
        exp_weights=np.empty(m,dtype=np.float64)
        for i,v in enumerate(ids):exp_weights[i]=q_exp[i]*(same_obs if v==value else other_obs)
        if in_tracked:
            normalizer=float(exp_weights.sum()+tail_count*q_tail*other_obs)
        else:
            normalizer=float(exp_weights.sum()+q_tail*same_obs+max(0,tail_count-1)*q_tail*other_obs)
        free=[]
        if not in_tracked:free.append(value)
        for v in range(V):
            if v not in tracked:
                if v not in free:free.append(v)
                if len(free)>=m+(0 if in_tracked else 1):break
        cand_ids=np.concatenate((ids,np.asarray(free,dtype=np.int64)))
        cand_weights=np.concatenate((exp_weights,np.asarray([q_tail*(same_obs if v==value else other_obs) for v in free],dtype=np.float64)))
        keep=np.argpartition(cand_weights,-m)[-m:]
        kept_ids=cand_ids[keep];kept_probs=cand_weights[keep]/max(normalizer,1e-300)
        order=np.argsort(kept_probs)[::-1];kept_ids=kept_ids[order];kept_probs=kept_probs[order]
        self.sparse_ids[key]=kept_ids.astype(np.uint8);self.sparse_probs[key]=kept_probs.astype(self.dtype)
        self.residual[key]=max(0.,1.-float(self.sparse_probs[key].astype(np.float64).sum()))
        self.seen[key]=1;self.updates+=1
    def query(self,key):
        if self.belief is not None:return super().query(key)
        vals=self.sparse_probs[key].astype(np.float64);best=float(vals.max());tracked_id=int(self.sparse_ids[key][np.flatnonzero(vals==best).min()])
        tail=float(self.residual[key])/max(1,self.values-self.top_m)
        absent=0
        tracked=set(int(x) for x in self.sparse_ids[key])
        while absent in tracked:absent+=1
        return absent if tail>best or (tail==best and absent<tracked_id) else tracked_id

def validate_filter():
    m=PerKeyRelationHMMV01(1,3,.2,.3)
    p=np.asarray([.2,.5,.3]);r=.2;n=.3;x=1
    pred=np.asarray([p[z]*(1-r)+sum(p[j]*r/2 for j in range(3) if j!=z) for z in range(3)])
    like=np.asarray([1-n if z==x else n/2 for z in range(3)])
    expected=pred*like;expected/=expected.sum();m.belief[0]=p;m.observe(0,x)
    err=float(np.max(np.abs(m.belief[0]-expected)))
    return {'brute_force_posterior_max_error':err,'passed':err<1e-7,'prior':p.tolist(),'observation':x,'posterior':m.belief[0].tolist()}

def validate_direct_sparse():
    reference=PerKeyRelationHMMV01(5,16,.1,.15,top_m=4)
    direct=DirectSparseRelationHMMV02(5,16,.1,.15,top_m=4)
    rng=np.random.default_rng(7319);max_error=0.;mismatches=0
    for i in range(1200):
        r,n=((.1,.15),(.32,.2),(.27,.42))[min(i//400,2)]
        reference.set_rates(r,n);direct.set_rates(r,n)
        key=int(rng.integers(5));value=int(rng.integers(16))
        reference.observe(key,value);direct.observe(key,value)
        for k in range(5):
            max_error=max(max_error,float(np.max(np.abs(reference.posterior(k)-direct.posterior(k)))))
            mismatches+=int(reference.query(k)!=direct.query(k))
    return {'steps':1200,'posterior_max_error_vs_dense_reconstruction':max_error,'query_mismatches':mismatches,'passed':max_error<1e-6 and mismatches==0}
