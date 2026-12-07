"""Low-allocation O(K) top-K event posterior update."""
from __future__ import annotations
import sys
from array import array


class FastCompressedEventPosteriorMemoryV03:
    """Top-K plus uniform residual filter without per-event V-wide scans.

    The previous top-K values and the new observation are sufficient update
    candidates: transition is affine in prior probability and all unobserved
    categories remain tied under the uniform residual assumption.
    """
    version = "COMPRESSED-EVENT-POSTERIOR-V0.3-LOW-ALLOCATION"

    def __init__(self, contexts, subjects, relations, values, revision_probability, noise_probability, top_k=2):
        if not 1 <= top_k < values: raise ValueError("top_k must be in [1, values-1]")
        if not 0 <= revision_probability < 1 or not 0 <= noise_probability < 1 or revision_probability+noise_probability>=1: raise ValueError("invalid rates")
        self.subjects=subjects;self.relations=relations;self.slots=contexts*subjects*relations
        self.values=values;self.k=top_k;self.r=float(revision_probability);self.n=float(noise_probability)
        count=self.slots*top_k
        self.ids=bytearray(count);self.probs=array('f',[0.0])*count
        self.residual=array('f',[0.0])*self.slots;self.seen=bytearray(self.slots)
        self.rev=self.r/(values-1);self.noise=self.n/(values-1)
        self.coef=1.0-self.r-self.rev

    def _index(self,e):return (e['context']*self.subjects+e['subject'])*self.relations+e['relation']

    def step(self,event,step_index=0):
        s=self._index(event);a=s*self.k;v=self.values
        if event['kind']=='query':
            if not self.seen[s]:return None
            best_id=int(self.ids[a])-1;best_p=float(self.probs[a])
            for j in range(1,self.k):
                p=float(self.probs[a+j])
                if p>best_p:best_id=int(self.ids[a+j])-1;best_p=p
            count=self.k
            if self.residual[s]/(v-count)>best_p:
                z=0
                while any(self.ids[a+j]==z+1 for j in range(self.k)):z+=1
                return z
            return best_id
        y=int(event['value'])
        if not self.seen[s]:
            # Tied initial alternatives: observation is first, then lowest IDs.
            chosen=0
            self.ids[a]=y+1;self.probs[a]=1.0-self.n;chosen=1
            for z in range(v):
                if z==y:continue
                if chosen<self.k:self.ids[a+chosen]=z+1;self.probs[a+chosen]=self.noise;chosen+=1
            self.residual[s]=(v-self.k)*self.noise;self.seen[s]=1
            return None
        # Candidate categories are old top-K plus observed y if new.
        ids=[int(self.ids[a+j])-1 for j in range(self.k)]
        probs=[float(self.probs[a+j]) for j in range(self.k)]
        y_pos=-1
        for j,z in enumerate(ids):
            if z==y:y_pos=j;break
        if y_pos<0:
            ids.append(y);probs.append(float(self.residual[s])/(v-self.k))
        weights=[];total=0.0
        for j,z in enumerate(ids):
            p=probs[j];pred=self.coef*p+self.rev
            w=pred*((1.0-self.n) if z==y else self.noise)
            weights.append(w);total+=w
        # Every value outside candidates has the same pre-normalized mass.
        other_count=v-len(ids)
        other_p=float(self.residual[s])/(v-self.k)
        other_w=(self.coef*other_p+self.rev)*self.noise
        total+=other_count*other_w
        # Candidate list has K or K+1 items; retained states are its K largest.
        order=sorted(range(len(ids)),key=lambda j:(-weights[j],ids[j]))[:self.k]
        retained_mass=0.0
        for j,pos in enumerate(order):
            self.ids[a+j]=ids[pos]+1
            self.probs[a+j]=weights[pos]/total
            retained_mass+=weights[pos]
        self.residual[s]=max(0.0,(total-retained_mass)/total)
        return None

    def state_bytes_estimate(self):
        return sum(sys.getsizeof(x) for x in (self.ids,self.probs,self.residual,self.seen))
