"""Exact Bayesian filter for mutually exclusive revision/noise events."""
from __future__ import annotations
import sys
from array import array


class ExclusiveEventPosteriorMemoryV02:
    """Dense posterior for the generator's exclusive event semantics.

    Per observation exactly one occurs: revise to a different value (r),
    corrupt the observation while latent value stays fixed (n), or emit the
    unchanged latent value (1-r-n).
    """
    version="EXCLUSIVE-EVENT-POSTERIOR-V0.2"
    def __init__(self,contexts,subjects,relations,values,revision_probability,noise_probability):
        if values<2 or revision_probability<0 or noise_probability<0 or revision_probability+noise_probability>=1:raise ValueError("invalid dimensions or rates")
        self.subjects=subjects;self.relations=relations;self.slots=contexts*subjects*relations;self.values=values
        self.r=float(revision_probability);self.n=float(noise_probability);self.c=1.-self.r-self.n
        self.posterior=array('f',[0.])*(self.slots*values);self.seen=bytearray(self.slots)
    def _index(self,e):return (e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def step(self,event,step_index=0):
        s=self._index(event);a=s*self.values;V=self.values
        if event['kind']=='query':
            if not self.seen[s]:return None
            return max(range(V),key=lambda z:self.posterior[a+z])
        y=int(event['value'])
        if not self.seen[s]:
            off=self.n/(V-1)
            for z in range(V):self.posterior[a+z]=(1.-self.n) if z==y else off
            self.seen[s]=1;return None
        old=list(self.posterior[a:a+V]);total=0.;r_mass=self.r/(V-1);n_mass=self.n/(V-1)
        weights=[]
        for z,p in enumerate(old):
            w=p*self.c+(1.-p)*r_mass if z==y else p*n_mass
            weights.append(w);total+=w
        if total<=0:raise FloatingPointError("posterior normalization failed")
        for z,w in enumerate(weights):self.posterior[a+z]=w/total
        return None
    def state_bytes_estimate(self):return sys.getsizeof(self.posterior)+sys.getsizeof(self.seen)


class CompressedExclusiveEventPosteriorMemoryV01:
    """Top-K plus uniform residual filter for exclusive event channels."""
    version="COMPRESSED-EXCLUSIVE-EVENT-POSTERIOR-V0.1"
    def __init__(self,contexts,subjects,relations,values,revision_probability,noise_probability,top_k=2):
        if not 1<=top_k<values:raise ValueError("top_k must be in [1, values-1]")
        if revision_probability<0 or noise_probability<0 or revision_probability+noise_probability>=1:raise ValueError("invalid rates")
        self.subjects=subjects;self.relations=relations;self.slots=contexts*subjects*relations
        self.values=values;self.k=top_k;self.r=float(revision_probability);self.n=float(noise_probability);self.c=1.-self.r-self.n
        self.ids=bytearray(self.slots*top_k);self.probs=array('f',[0.])*(self.slots*top_k);self.residual=array('f',[0.])*self.slots;self.seen=bytearray(self.slots)
        self.rev=self.r/(values-1);self.noise=self.n/(values-1)
    def _index(self,e):return (e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def step(self,event,step_index=0):
        s=self._index(event);a=s*self.k;V=self.values
        if event['kind']=='query':
            if not self.seen[s]:return None
            best=int(self.ids[a])-1;bp=float(self.probs[a])
            for j in range(1,self.k):
                if self.probs[a+j]>bp:best=int(self.ids[a+j])-1;bp=float(self.probs[a+j])
            if self.residual[s]/(V-self.k)>bp:
                z=0
                while any(self.ids[a+j]==z+1 for j in range(self.k)):z+=1
                return z
            return best
        y=int(event['value'])
        if not self.seen[s]:
            self.ids[a]=y+1;self.probs[a]=1.-self.n;chosen=1;off=self.noise
            for z in range(V):
                if z!=y and chosen<self.k:self.ids[a+chosen]=z+1;self.probs[a+chosen]=off;chosen+=1
            self.residual[s]=(V-self.k)*off;self.seen[s]=1;return None
        ids=[int(self.ids[a+j])-1 for j in range(self.k)];probs=[float(self.probs[a+j]) for j in range(self.k)]
        y_pos=ids.index(y) if y in ids else -1
        if y_pos<0:ids.append(y);probs.append(float(self.residual[s])/(V-self.k))
        weights=[];total=0.
        for z,p in zip(ids,probs):
            w=p*self.c+(1.-p)*self.rev if z==y else p*self.noise
            weights.append(w);total+=w
        other_count=V-len(ids);other_w=float(self.residual[s])/(V-self.k)*self.noise;total+=other_count*other_w
        order=sorted(range(len(ids)),key=lambda j:(-weights[j],ids[j]))[:self.k]
        retained=0.
        for j,pos in enumerate(order):self.ids[a+j]=ids[pos]+1;self.probs[a+j]=weights[pos]/total;retained+=weights[pos]
        self.residual[s]=max(0.,(total-retained)/total);return None
    def state_bytes_estimate(self):return sum(sys.getsizeof(x) for x in (self.ids,self.probs,self.residual,self.seen))
