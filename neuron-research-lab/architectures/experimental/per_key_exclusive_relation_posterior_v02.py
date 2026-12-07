"""Per-key posterior filter matching mutually exclusive revision/noise events."""
from __future__ import annotations
import sys
import numpy as np

class DenseExclusiveRelationPosteriorV02:
    """Exact categorical posterior under one mutually exclusive event/channel."""
    def __init__(self,subjects,values,revision_probability,noise_probability,dtype=np.float32):
        self.subjects=int(subjects);self.values=int(values);self.dtype=np.dtype(dtype)
        self.belief=np.zeros((subjects,values),dtype=self.dtype);self.seen=bytearray(subjects);self.updates=0
        self.set_rates(revision_probability,noise_probability)
    def set_rates(self,r,n):
        if r<0 or n<0 or r+n>=1:raise ValueError('invalid revision/noise rates')
        self.r=float(r);self.n=float(n);self.clean=1.-self.r-self.n
        self.revision_other=self.r/(self.values-1);self.noise_other=self.n/(self.values-1)
    def observe(self,key,value):
        if not self.seen[key]:
            self.belief[key].fill(self.noise_other);self.belief[key,value]=1.-self.n;self.seen[key]=1
        else:
            row=self.belief[key].astype(np.float64);old=float(row[value])
            row*=self.noise_other
            row[value]=old*self.clean+(1.-old)*self.revision_other
            row/=max(float(row.sum()),1e-300);self.belief[key]=row.astype(self.dtype)
        self.updates+=1
    def query(self,key):return int(np.argmax(self.belief[key]))
    def posterior(self,key):return self.belief[key].copy()
    def state_bytes_estimate(self):return int(self.belief.nbytes+sys.getsizeof(self.seen)+sys.getsizeof(self))

class BatchedDenseExclusiveRelationPosteriorV01(DenseExclusiveRelationPosteriorV02):
    """Vectorize updates across independent keys within a fixed-rate block.

    Per-key event order is preserved. Reordering events from distinct keys is
    exact only while r/n are fixed and no shared online statistic is updated.
    """
    def observe_phase(self,keys,values):
        keys=np.asarray(keys,dtype=np.int64);values=np.asarray(values,dtype=np.int64)
        if keys.size!=values.size:raise ValueError('keys and values lengths differ')
        if not keys.size:return
        order=np.argsort(keys,kind='stable');sk=keys[order];sv=values[order]
        counts=np.bincount(sk,minlength=self.subjects);starts=np.cumsum(counts)-counts
        pos=np.arange(len(sk))-starts[sk];hist=np.full((self.subjects,int(counts.max())), -1,dtype=np.int32);hist[sk,pos]=sv
        A=self.clean;rev=self.revision_other;noise=self.noise_other
        for t in range(hist.shape[1]):
            active=np.flatnonzero(counts>t);ys=hist[active,t]
            first=active[np.logical_not(np.frombuffer(self.seen,dtype=np.uint8)[active].astype(bool))]
            if first.size:
                fy=hist[first,t];self.belief[first,:]=noise;self.belief[first,fy]=1.-self.n
                for k in first:self.seen[int(k)]=1
            upd=active[np.frombuffer(self.seen,dtype=np.uint8)[active].astype(bool)]
            if t==0 and first.size:upd=np.setdiff1d(upd,first,assume_unique=True)
            if upd.size:
                uy=hist[upd,t];rows=self.belief[upd].astype(np.float64);rr=np.arange(len(upd));old=rows[rr,uy].copy()
                rows*=noise;rows[rr,uy]=old*A+(1.-old)*rev;rows/=np.maximum(rows.sum(axis=1,keepdims=True),1e-300)
                self.belief[upd]=rows.astype(self.dtype)
        self.updates+=len(keys)

class DirectSparseExclusiveRelationPosteriorV02:
    """Top-m IDs plus uniform tail; update directly without a dense vector."""
    def __init__(self,subjects,values,revision_probability,noise_probability,top_m=4,dtype=np.float32):
        self.subjects=int(subjects);self.values=int(values);self.top_m=int(top_m);self.dtype=np.dtype(dtype)
        if not 1<=self.top_m<self.values or self.values>255:raise ValueError('invalid sparse dimensions')
        self.ids=np.tile(np.arange(self.top_m,dtype=np.uint8),(subjects,1));self.probs=np.full((subjects,self.top_m),1./values,dtype=self.dtype)
        self.residual=np.full(subjects,(values-self.top_m)/values,dtype=self.dtype);self.seen=bytearray(subjects);self.updates=0
        self.set_rates(revision_probability,noise_probability)
    def set_rates(self,r,n):
        if r<0 or n<0 or r+n>=1:raise ValueError('invalid revision/noise rates')
        self.r=float(r);self.n=float(n);self.clean=1.-self.r-self.n
        self.revision_other=self.r/(self.values-1);self.noise_other=self.n/(self.values-1)
    def observe(self,key,value):
        V=self.values;m=self.top_m;ids=self.ids[key].astype(np.int64);probs=self.probs[key].astype(np.float64)
        if not self.seen[key]:
            keep=[value]+[v for v in range(V) if v!=value][:m-1]
            self.ids[key]=np.asarray(keep,dtype=np.uint8);self.probs[key,0]=1.-self.n
            if m>1:self.probs[key,1:]=self.n/(V-1)
            self.residual[key]=(V-m)*self.n/(V-1);self.seen[key]=1;self.updates+=1;return
        tail_count=V-m;tail=float(self.residual[key])/tail_count;tracked={int(v):i for i,v in enumerate(ids)};in_support=value in tracked
        py=float(probs[tracked[value]]) if in_support else tail
        wy=py*self.clean+(1.-py)*self.revision_other
        other_weights=probs*self.noise_other
        if in_support:other_weights[tracked[value]]=wy
        other_mass=(float(probs.sum())-py+tail_count*tail) if in_support else (float(probs.sum())+(tail_count-1)*tail)
        total=wy+other_mass*self.noise_other
        free=[]
        if not in_support:free.append(value)
        for v in range(V):
            if v not in tracked and v not in free:
                free.append(v)
                if len(free)>=(m+(0 if in_support else 1)):break
        free_weights=np.asarray([wy if v==value else tail*self.noise_other for v in free],dtype=np.float64)
        cand_ids=np.concatenate((ids,np.asarray(free,dtype=np.int64)))
        cand_weights=np.concatenate((other_weights,free_weights))
        keep=np.argpartition(cand_weights,-m)[-m:];keep=keep[np.argsort(cand_weights[keep])[::-1]]
        chosen=cand_weights[keep]/max(total,1e-300)
        self.ids[key]=cand_ids[keep].astype(np.uint8);self.probs[key]=chosen.astype(self.dtype)
        self.residual[key]=max(0.,1.-float(self.probs[key].astype(np.float64).sum()));self.seen[key]=1;self.updates+=1
    def query(self,key):
        vals=self.probs[key].astype(np.float64);best=float(vals.max());idx=int(np.flatnonzero(vals==best).min());best_id=int(self.ids[key,idx])
        tail=float(self.residual[key])/max(1,self.values-self.top_m);absent=0;tracked=set(int(x) for x in self.ids[key])
        while absent in tracked:absent+=1
        return absent if tail>best or (tail==best and absent<best_id) else best_id
    def posterior(self,key):
        p=np.full(self.values,float(self.residual[key])/max(1,self.values-self.top_m),dtype=np.float32);p[self.ids[key]]=self.probs[key];return p
    def state_bytes_estimate(self):return int(sum(sys.getsizeof(x) for x in (self.ids,self.probs,self.residual,self.seen))+sys.getsizeof(self))

def validate_exclusive_filter():
    dense=DenseExclusiveRelationPosteriorV02(1,5,.2,.3)
    prior=np.asarray([.05,.1,.5,.25,.1]);dense.belief[0]=prior;dense.seen[0]=1
    r,n=.2,.3;y=1;old=prior[y];expected=prior*n/4;expected[y]=old*(1-r-n)+(1-old)*r/4;expected/=expected.sum()
    dense.set_rates(r,n);dense.observe(0,y);err=float(np.max(np.abs(expected-dense.posterior(0))))
    return {'brute_force_posterior_max_error':err,'passed':err<1e-7,'expected':expected.tolist(),'actual':dense.posterior(0).tolist()}

def validate_sparse_against_reference(steps=1600):
    values=19;m=5;dense=DenseExclusiveRelationPosteriorV02(4,values,.1,.15);sparse=DirectSparseExclusiveRelationPosteriorV02(4,values,.1,.15,m)
    ref_ids=np.tile(np.arange(m,dtype=np.uint8),(4,1));ref_probs=np.full((4,m),1./values,dtype=np.float32);ref_resid=np.full(4,(values-m)/values,dtype=np.float32)
    ref_seen=bytearray(4);rng=np.random.default_rng(21917);maxerr=0.;mismatch=0
    for i in range(steps):
        r,n=((.1,.15),(.32,.2),(.27,.42))[min(i//(steps//3),2)];k=int(rng.integers(4));y=int(rng.integers(values))
        dense.set_rates(r,n);sparse.set_rates(r,n)
        dense.observe(k,y);sparse.observe(k,y)
        rp=np.full(values,float(ref_resid[k])/(values-m),dtype=np.float64);rp[ref_ids[k]]=ref_probs[k]
        if not ref_seen[k]:rp.fill(n/(values-1));rp[y]=1-n;ref_seen[k]=1
        else:
            old=float(rp[y]);rp*=n/(values-1);rp[y]=old*(1-r-n)+(1-old)*r/(values-1);rp/=rp.sum()
        keep=np.argpartition(rp,-m)[-m:];ref_ids[k]=keep.astype(np.uint8);ref_probs[k]=rp[keep].astype(np.float32);ref_resid[k]=max(0.,1-float(ref_probs[k].sum()))
        for q in range(4):
            material=np.full(values,float(ref_resid[q])/(values-m),dtype=np.float32);material[ref_ids[q]]=ref_probs[q]
            maxerr=max(maxerr,float(np.max(np.abs(material-sparse.posterior(q)))));mismatch+=int(int(np.argmax(material))!=sparse.query(q))
    return {'steps':steps,'sparse_max_posterior_error_vs_topm_reference':maxerr,'query_mismatches':mismatch,'passed':maxerr<1e-6 and mismatch==0}

def validate_batched_serial():
    rng=np.random.default_rng(771);serial=DenseExclusiveRelationPosteriorV02(37,23,.12,.2);batch=BatchedDenseExclusiveRelationPosteriorV01(37,23,.12,.2)
    total=0
    for r,n in ((.12,.2),(.31,.16),(.08,.4)):
        keys=rng.integers(0,37,size=1300);vals=rng.integers(0,23,size=1300)
        serial.set_rates(r,n);batch.set_rates(r,n)
        for k,y in zip(keys,vals):serial.observe(int(k),int(y))
        batch.observe_phase(keys,vals);total+=len(keys)
    err=float(np.max(np.abs(serial.belief-batch.belief)))
    return {'events':total,'max_posterior_error_vs_serial':err,'query_mismatches':sum(serial.query(k)!=batch.query(k) for k in range(37)),'passed':err<2e-6}
