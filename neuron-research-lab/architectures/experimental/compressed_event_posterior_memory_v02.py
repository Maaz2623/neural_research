"""Top-k plus uniform residual approximation to the exact event posterior."""
from __future__ import annotations
import sys
from array import array


class CompressedEventPosteriorMemoryV02:
    """Store K exact posterior entries and aggregate all remaining mass.

    The latent transition and observation emission remain exact. Only the
    posterior representation is approximated: values outside the retained
    top-K set share residual mass uniformly.
    """
    version = "COMPRESSED-EVENT-POSTERIOR-V0.2"

    def __init__(self, contexts, subjects, relations, values, revision_probability, noise_probability, top_k=2):
        if not 1 <= top_k < values:
            raise ValueError("top_k must be in [1, values-1]")
        if not 0 <= revision_probability < 1 or not 0 <= noise_probability < 1 or revision_probability+noise_probability>=1:
            raise ValueError("invalid rates")
        self.subjects=subjects;self.relations=relations;self.slots=contexts*subjects*relations
        self.values=values;self.k=top_k;self.r=float(revision_probability);self.n=float(noise_probability)
        count=self.slots*top_k
        self.ids=bytearray(count) # value + 1; zero is an unused entry
        self.probs=array('f',[0.0])*count
        self.residual=array('f',[0.0])*self.slots
        self.seen=bytearray(self.slots)

    def _index(self,e):return (e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def _slot(self,s):
        a=s*self.k
        return [(int(self.ids[a+j])-1,float(self.probs[a+j])) for j in range(self.k) if self.ids[a+j]]
    def step(self,event,step_index=0):
        s=self._index(event);a=s*self.k
        if event['kind']=='query':
            if not self.seen[s]:return None
            pairs=self._slot(s);best=max(pairs,key=lambda x:x[1])
            residual_n=self.values-len(pairs)
            if residual_n and self.residual[s]/residual_n>best[1]:
                tracked={v for v,_ in pairs}
                return next(v for v in range(self.values) if v not in tracked)
            return best[0]
        y=int(event['value']);v=self.values
        if not self.seen[s]:
            # Uniform hidden-value prior followed by symmetric noise emission.
            entries=[(y,1.0-self.n)]
            entries += [(z,self.n/(v-1)) for z in range(v) if z!=y]
            entries.sort(key=lambda x:(-x[1],x[0]))
            selected=entries[:self.k]
            for j in range(self.k):
                z,p=selected[j];self.ids[a+j]=z+1;self.probs[a+j]=p
            self.residual[s]=sum(p for _,p in entries[self.k:]);self.seen[s]=1
            return None
        old=self._slot(s);tracked={z:p for z,p in old};count=len(old)
        residual_per=self.residual[s]/max(1,v-count)
        candidate_ids=set(tracked);candidate_ids.add(y)
        # If K slots are not occupied, add arbitrary residual categories so
        # the uniform residual can still be represented by exactly K entries.
        for z in range(v):
            if len(candidate_ids)>=self.k:break
            candidate_ids.add(z)
        rev=self.r/(v-1);noise=self.n/(v-1);coef=1.0-self.r-rev
        weights={}
        for z in candidate_ids:
            p=tracked.get(z,residual_per)
            predicted=coef*p+rev
            weights[z]=predicted*((1.0-self.n) if z==y else noise)
        other_count=v-len(candidate_ids)
        p_other=coef*residual_per+rev
        w_other=p_other*noise
        total=sum(weights.values())+other_count*w_other
        if total<=0:raise FloatingPointError('posterior normalization failed')
        selected=sorted(weights.items(),key=lambda x:(-x[1],x[0]))[:self.k]
        # If candidate set is smaller than K, pad with distinct equal-mass tail values.
        if len(selected)<self.k:
            selected_ids={z for z,_ in selected}
            for z in range(v):
                if z not in selected_ids:
                    selected.append((z,w_other));selected_ids.add(z)
                    if len(selected)==self.k:break
        selected_ids={z for z,_ in selected}
        tail=sum(w for z,w in weights.items() if z not in selected_ids)+(v-len(weights))*w_other
        for j,(z,w) in enumerate(selected):
            self.ids[a+j]=z+1;self.probs[a+j]=w/total
        self.residual[s]=tail/total
        return None

    def state_bytes_estimate(self):
        return sum(sys.getsizeof(x) for x in (self.ids,self.probs,self.residual,self.seen))
