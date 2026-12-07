"""Event-driven relational memory, version 0.2.

Discrete relation slots are (context, subject, relation). New relations are
stored immediately; redundant observations are suppressed. A changed value is
held as a pending candidate and committed only after an immediate corroborating
observation. A query ends pending evidence for its slot. This explicit rule
lets single contradictory observations be treated as noise.
"""
import sys
from array import array

class LastWriteRelationalMemory:
    version="REL-MEM-LAST-WRITE-V1"
    def __init__(self): self.memory={}; self.writes=0
    def observe(self,event):
        slot=(event['context'],event['subject'],event['relation'])
        self.memory[slot]=event['value']; self.writes+=1
    def query(self,event): return self.memory.get((event['context'],event['subject'],event['relation']))
    def state_bytes_estimate(self): return _dict_bytes(self.memory)

class EventDrivenRelationalNeuronV02:
    version="EDRN-V0.2"
    def __init__(self):
        self.memory={}; self.pending={}; self.writes=0
        self.novelty_events=0; self.revision_events=0; self.suppressed_events=0
    def step(self,event,step_index):
        slot=(event['context'],event['subject'],event['relation'])
        if event['kind']=='query':
            self.pending.pop(slot,None)
            return self.memory.get(slot)
        value=event['value']
        if slot not in self.memory:
            self.memory[slot]=value; self.writes+=1; self.novelty_events+=1
            return None
        current=self.memory[slot]
        if value==current:
            self.pending.pop(slot,None); self.suppressed_events+=1
            return None
        prior=self.pending.get(slot)
        if prior is not None and prior[0]==value and prior[1]==step_index-1:
            self.memory[slot]=value; self.pending.pop(slot,None)
            self.writes+=1; self.revision_events+=1
        else:
            self.pending[slot]=(value,step_index); self.suppressed_events+=1
        return None
    def state_bytes_estimate(self): return _dict_bytes(self.memory)+_dict_bytes(self.pending)

class EventDrivenRelationalNeuronV03:
    """Stable relation plus a bounded-evidence provisional revision.

    Matching observations accumulate across unrelated inputs. Re-observing the
    stable value cancels contradictory evidence. A candidate is committed at
    the configured support threshold, provided its evidence has not expired.
    """
    version="EDRN-V0.3"
    def __init__(self,support_threshold=2,evidence_window=12):
        self.memory={};self.pending={};self.writes=0;self.revision_events=0
        self.novelty_events=0;self.suppressed_events=0;self.support_threshold=support_threshold;self.evidence_window=evidence_window
    def step(self,event,step_index):
        slot=(event['context'],event['subject'],event['relation'])
        if event['kind']=='query': return self.memory.get(slot)
        value=event['value']
        if slot not in self.memory:
            self.memory[slot]=value;self.writes+=1;self.novelty_events+=1;return None
        current=self.memory[slot]
        candidate=self.pending.get(slot)
        if candidate is not None and step_index-candidate[2]>self.evidence_window:
            self.pending.pop(slot,None);candidate=None
        if value==current:
            if candidate is not None:
                self.pending.pop(slot,None);self.suppressed_events+=1
            return None
        if candidate is not None and candidate[0]==value:
            count=candidate[1]+1;self.pending[slot]=(value,count,step_index)
        else:
            count=1;self.pending[slot]=(value,count,step_index)
        if count>=self.support_threshold:
            self.memory[slot]=value;self.pending.pop(slot,None);self.writes+=1;self.revision_events+=1
        else:self.suppressed_events+=1
        return None
    def state_bytes_estimate(self):return _dict_bytes(self.memory)+_dict_bytes(self.pending)

class EventDrivenRelationalNeuronV04:
    """Packed fixed-slot form of the v0.3 stable/provisional state rule."""
    version="EDRN-V0.4-PACKED"
    def __init__(self,contexts,subjects,relations,support_threshold=2,evidence_window=24):
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations
        self.stable=array('H',[0])*self.nslots;self.candidate=bytearray(self.nslots)
        self.support=bytearray(self.nslots);self.last_step=array('I',[0])*self.nslots
        self.support_threshold=support_threshold;self.evidence_window=evidence_window
        self.writes=0;self.revision_events=0;self.novelty_events=0;self.suppressed_events=0
    def _index(self,event):return (event['context']*self.subjects+event['subject'])*self.relations+event['relation']
    def step(self,event,step_index):
        slot=self._index(event)
        if event['kind']=='query':return self.stable[slot]-1 if self.stable[slot] else None
        value=event['value']
        if value>=255:raise ValueError('packed representation supports values 0..254')
        encoded=value+1;current=self.stable[slot]
        if current==0:
            self.stable[slot]=encoded;self.writes+=1;self.novelty_events+=1;return None
        candidate=self.candidate[slot]
        if candidate and step_index-self.last_step[slot]>self.evidence_window:
            self.candidate[slot]=0;self.support[slot]=0;candidate=0
        if encoded==current:
            if candidate:self.suppressed_events+=1
            self.candidate[slot]=0;self.support[slot]=0;return None
        if candidate==encoded:
            self.support[slot]=min(255,self.support[slot]+1)
        else:
            self.candidate[slot]=encoded;self.support[slot]=1
        self.last_step[slot]=step_index
        if self.support[slot]>=self.support_threshold:
            self.stable[slot]=encoded;self.candidate[slot]=0;self.support[slot]=0;self.writes+=1;self.revision_events+=1
        else:self.suppressed_events+=1
        return None
    def state_bytes_estimate(self):
        return sum(sys.getsizeof(x) for x in (self.stable,self.candidate,self.support,self.last_step))

class BayesianRelationalNeuronV05:
    """Per-relation Bayesian belief state for persistent changes and transient noise."""
    version="BRN-V0.5-BAYES"
    def __init__(self,values,redundant_probability,revision_probability,noise_probability):
        import numpy as np
        total=redundant_probability+revision_probability+noise_probability
        if values<2 or abs(total-1.)>1e-8:raise ValueError('need >=2 values and event probabilities summing to one')
        self.nvalues=values;self.p_repeat=redundant_probability;self.p_revision=revision_probability;self.p_noise=noise_probability
        self.beliefs={};self.writes=0;self.novelty_events=0;self.revision_events=0;self.suppressed_events=0;self._np=np
    def _slot(self,e):return(e['context'],e['subject'],e['relation'])
    def step(self,event,step_index=0):
        np=self._np;slot=self._slot(event)
        if event['kind']=='query':
            b=self.beliefs.get(slot);return None if b is None else int(np.argmax(b))
        val=int(event['value']);b=self.beliefs.get(slot)
        if b is None:
            b=np.zeros(self.nvalues,dtype=np.float64);b[val]=1.;self.beliefs[slot]=b;self.writes+=1;self.novelty_events+=1;return None
        old_map=int(np.argmax(b));prior_at_observation=float(b[val]);other=1.-prior_at_observation
        # If truth was already val, a redundant observation is emitted. If it
        # was another value, a revision can make val true; noise leaves truth
        # at its previous value. Normalize the resulting posterior.
        posterior=b*(self.p_noise/(self.nvalues-1))
        posterior[val]=(prior_at_observation*self.p_repeat + other*self.p_revision/(self.nvalues-1))
        norm=float(posterior.sum())
        if norm<=0 or not np.isfinite(norm):raise FloatingPointError('invalid belief update')
        posterior/=norm;self.beliefs[slot]=posterior;new_map=int(np.argmax(posterior))
        if new_map!=old_map:self.writes+=1;self.revision_events+=1
        else:self.suppressed_events+=1
        return None
    def state_bytes_estimate(self):
        # NumPy's sys.getsizeof already includes the array data buffer.
        return sys.getsizeof(self.beliefs)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in self.beliefs.items())

class BayesianRelationalNeuronV06:
    """Dense float32 belief table with in-place per-slot Bayesian updates."""
    version="BRN-V0.6-PACKED"
    def __init__(self,contexts,subjects,relations,values,redundant_probability,revision_probability,noise_probability):
        import numpy as np
        total=redundant_probability+revision_probability+noise_probability
        if values<2 or abs(total-1.)>1e-8:raise ValueError('need >=2 values and event probabilities summing to one')
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations;self.nvalues=values
        self.p_repeat=redundant_probability;self.p_revision=revision_probability;self.p_noise=noise_probability
        self.beliefs=np.zeros((self.nslots,values),dtype=np.float32);self.assigned=bytearray(self.nslots)
        self.writes=0;self.revision_events=0;self.novelty_events=0;self.suppressed_events=0;self._np=np
    def _index(self,e):return(e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def step(self,event,step_index=0):
        idx=self._index(event);row=self.beliefs[idx]
        if event['kind']=='query':return int(self._np.argmax(row)) if self.assigned[idx] else None
        value=int(event['value']);oldmap=self.assigned[idx]-1
        if not self.assigned[idx]:
            row[value]=1.;self.assigned[idx]=value+1;self.writes+=1;self.novelty_events+=1;return None
        prior_y=float(row[value]);other=1.-prior_y;scale=self.p_noise/(self.nvalues-1)
        row*=scale
        row[value]=prior_y*self.p_repeat+other*self.p_revision/(self.nvalues-1)
        norm=float(row.sum())
        if norm<=0 or not self._np.isfinite(norm):raise FloatingPointError('invalid packed belief update')
        row/=norm;newmap=int(self._np.argmax(row));self.assigned[idx]=newmap+1
        if newmap!=oldmap:self.writes+=1;self.revision_events+=1
        else:self.suppressed_events+=1
        return None
    def state_bytes_estimate(self):return sys.getsizeof(self.beliefs)+sys.getsizeof(self.assigned)

class AdaptiveBayesianRelationalNeuronV07:
    """Packed Bayesian model averaging that estimates noise rate online.

    Revision probability is supplied; noise rate is marginalized over a finite
    candidate grid. A forgetting factor lets posterior model weights adapt.
    """
    version="BRN-V0.7-ONLINE-NOISE"
    def __init__(self,contexts,subjects,relations,values,revision_probability,
                 noise_candidates=(.05,.15,.25,.35,.45,.55),forgetting=.02):
        import numpy as np
        pairs=[(1-revision_probability-pn,revision_probability,pn) for pn in noise_candidates if 0<=1-revision_probability-pn<=1]
        if not pairs or any(pn<0 or pn>1 for _,_,pn in pairs):raise ValueError('invalid rate grid')
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations;self.nvalues=values
        self.rates=np.asarray(pairs,dtype=np.float64);self.forgetting=forgetting;self._np=np
        self.beliefs=np.zeros((len(pairs),self.nslots,values),dtype=np.float32);self.assigned=bytearray(self.nslots)
        self.log_weights=np.full(len(pairs),-np.log(len(pairs)),dtype=np.float64);self.writes=0;self.revision_events=0;self.novelty_events=0;self.suppressed_events=0
    def _index(self,e):return(e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def _weights(self):
        z=self.log_weights-self._np.max(self.log_weights);w=self._np.exp(z);return w/w.sum()
    def estimated_noise_rate(self):return float(self._weights()@self.rates[:,2])
    def _prediction(self,idx):
        mix=self._np.average(self.beliefs[:,idx,:],axis=0,weights=self._weights());return int(self._np.argmax(mix))
    def step(self,event,step_index=0):
        idx=self._index(event);np=self._np
        if event['kind']=='query':
            if not self.assigned[idx]:return None
            pred=self._prediction(idx)
            if pred+1!=self.assigned[idx]:self.assigned[idx]=pred+1;self.writes+=1;self.revision_events+=1
            return pred
        val=int(event['value'])
        if not self.assigned[idx]:
            self.beliefs[:,idx,val]=1.;self.assigned[idx]=val+1;self.writes+=1;self.novelty_events+=1;return None
        rows=self.beliefs[:,idx,:];py=rows[:,val].astype(np.float64);other=1.-py
        p_repeat=self.rates[:,0];p_revision=self.rates[:,1];p_noise=self.rates[:,2]
        likelihoods=np.maximum(py*p_repeat+other*(p_revision+p_noise)/(self.nvalues-1),1e-300)
        rows*= (p_noise/(self.nvalues-1)).astype(np.float32)[:,None]
        rows[:,val]=(py*p_repeat+other*p_revision/(self.nvalues-1)).astype(np.float32)
        rows/=rows.sum(axis=1,dtype=np.float64).astype(np.float32)[:,None]
        self.log_weights=(1.-self.forgetting)*self.log_weights+np.log(likelihoods)
        self.log_weights-=np.max(self.log_weights)
        self.suppressed_events+=1
        return None
    def state_bytes_estimate(self):
        return sys.getsizeof(self.beliefs)+sys.getsizeof(self.assigned)+sys.getsizeof(self.log_weights)+sys.getsizeof(self.rates)

class GradientBayesianRelationalNeuronV08:
    """Single packed belief table with a score-gradient online noise estimate."""
    version="BRN-V0.8-SCORE-ADAPT"
    def __init__(self,contexts,subjects,relations,values,revision_probability,
                 initial_noise=.25,rate_step=.02):
        import numpy as np
        if not 0<revision_probability<1 or not 0<initial_noise<1-revision_probability:raise ValueError('invalid initial rates')
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations;self.nvalues=values
        self.p_revision=revision_probability;self.p_noise=float(initial_noise);self.rate_step=rate_step
        self.beliefs=np.zeros((self.nslots,values),dtype=np.float32);self.assigned=bytearray(self.nslots);self._np=np
        self.writes=0;self.revision_events=0;self.novelty_events=0;self.suppressed_events=0
    def _index(self,e):return(e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def estimated_noise_rate(self):return self.p_noise
    def step(self,event,step_index=0):
        idx=self._index(event);row=self.beliefs[idx]
        if event['kind']=='query':return int(self._np.argmax(row)) if self.assigned[idx] else None
        val=int(event['value'])
        if not self.assigned[idx]:
            row[val]=1.;self.assigned[idx]=val+1;self.writes+=1;self.novelty_events+=1;return None
        py=float(row[val]);other=1.-py;noise=self.p_noise;repeat=1.-self.p_revision-noise;den=self.nvalues-1
        likelihood=py*repeat+other*(self.p_revision+noise)/den
        score=(-py+other/den)/max(likelihood,1e-12)
        row*=noise/den;row[val]=py*repeat+other*self.p_revision/den;row/=float(row.sum())
        noise=float(self._np.clip(noise+self.rate_step*float(self._np.clip(score,-3.,3.)),.001,1.-self.p_revision-.001));self.p_noise=noise
        newmap=int(self._np.argmax(row));oldmap=self.assigned[idx]-1;self.assigned[idx]=newmap+1
        if newmap!=oldmap:self.writes+=1;self.revision_events+=1
        else:self.suppressed_events+=1
        return None
    def state_bytes_estimate(self):return sys.getsizeof(self.beliefs)+sys.getsizeof(self.assigned)+sys.getsizeof(self.p_noise)

class AdaptiveEventMemoryV09:
    """O(1) stable/candidate memory with online persistence-vs-reversion odds."""
    version="AEM-V0.9-CONSTANT-TIME"
    def __init__(self,contexts,subjects,relations,values,evidence_window=48,revision_prior=.35,noise_prior=.25,forgetting=.02):
        from array import array
        if values>254:raise ValueError('packed value IDs must be 0..253')
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations;self.values=values
        self.stable=bytearray(self.nslots);self.candidate=bytearray(self.nslots);self.support=bytearray(self.nslots);self.last_step=array('I',[0])*self.nslots
        self.revision_evidence=float(revision_prior);self.noise_evidence=float(noise_prior);self.forgetting=forgetting;self.evidence_window=evidence_window
        self.writes=0;self.revision_events=0;self.noise_rejections=0;self.novelty_events=0;self.suppressed_events=0
    def _index(self,e):return(e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def estimated_noise_rate(self):return self.noise_evidence/(self.noise_evidence+self.revision_evidence)
    def _record_resolution(self,revision):
        self.revision_evidence*=1.-self.forgetting;self.noise_evidence*=1.-self.forgetting
        if revision:self.revision_evidence+=1.
        else:self.noise_evidence+=1.
    def step(self,event,step_index=0):
        idx=self._index(event);stable=self.stable[idx]
        if event['kind']=='query':
            if not stable:return None
            pending=self.candidate[idx]
            if pending and self.support[idx]<2:
                return pending-1 if self.revision_evidence>self.noise_evidence else stable-1
            return stable-1
        val=int(event['value'])+1
        if not stable:
            self.stable[idx]=val;self.writes+=1;self.novelty_events+=1;return None
        pending=self.candidate[idx]
        if pending and step_index-self.last_step[idx]>self.evidence_window:
            self.candidate[idx]=0;self.support[idx]=0;pending=0
        if val==stable:
            if pending:
                self._record_resolution(False);self.noise_rejections+=1
                self.candidate[idx]=0;self.support[idx]=0
            else:self.suppressed_events+=1
            return None
        if pending==val:
            self.support[idx]=min(255,self.support[idx]+1);self.last_step[idx]=step_index
            if self.support[idx]>=2:
                self.stable[idx]=val;self.candidate[idx]=0;self.support[idx]=0;self.writes+=1;self.revision_events+=1;self._record_resolution(True)
            return None
        if pending:
            # A distinct contradiction replaces unresolved evidence; it is not
            # assigned a noise/revision label without corroboration.
            self.suppressed_events+=1
        self.candidate[idx]=val;self.support[idx]=1;self.last_step[idx]=step_index;self.suppressed_events+=1
        return None
    def state_bytes_estimate(self):
        return sum(sys.getsizeof(x) for x in (self.stable,self.candidate,self.support,self.last_step))+sys.getsizeof(self.revision_evidence)+sys.getsizeof(self.noise_evidence)

class SparseBayesianRelationalNeuronV10:
    """Top-two categorical posterior with a uniform residual-mass bucket."""
    version="BRN-V0.10-SPARSE-TOP2"
    def __init__(self,contexts,subjects,relations,values,revision_probability,noise_probability):
        from array import array
        if values<3 or values>254:raise ValueError('sparse top-two model requires 3..254 values')
        if revision_probability<0 or noise_probability<0 or revision_probability+noise_probability>=1:raise ValueError('invalid rates')
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations;self.nvalues=values
        self.p_repeat=1.-revision_probability-noise_probability;self.p_revision=revision_probability;self.p_noise=noise_probability
        self.top1=bytearray(self.nslots);self.top2=bytearray(self.nslots)
        self.p1=array('f',[0.])*self.nslots;self.p2=array('f',[0.])*self.nslots;self.residual=array('f',[0.])*self.nslots
        self.writes=0;self.revision_events=0;self.novelty_events=0;self.suppressed_events=0
    def _index(self,e):return(e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def _per_residual(self,idx):
        occupied=int(bool(self.top1[idx]))+int(bool(self.top2[idx]))
        return self.residual[idx]/max(1,self.nvalues-occupied)
    def step(self,event,step_index=0):
        idx=self._index(event);a=self.top1[idx];b=self.top2[idx]
        if event['kind']=='query':
            if not a:return None
            best=int(a)-1;prob=self.p1[idx]
            if b and self.p2[idx]>prob:best=int(b)-1;prob=self.p2[idx]
            rp=self._per_residual(idx)
            if rp>prob:
                val=0
                if val+1==a or val+1==b:val=1
                if val+1==a or val+1==b:val=2
                return val
            return best
        value=int(event['value'])+1
        if not a:
            self.top1[idx]=value;self.p1[idx]=1.;self.writes+=1;self.novelty_events+=1;return None
        old_a=int(a);old_b=int(b);pa=float(self.p1[idx]);pb=float(self.p2[idx]);old_res=float(self.residual[idx])
        occupied=int(bool(a))+int(bool(b));tracked={old_a:pa}
        if old_b:tracked[old_b]=pb
        px=tracked.get(value,old_res/max(1,self.nvalues-occupied))
        scale=self.p_noise/(self.nvalues-1)
        new_x=px*self.p_repeat+(1.-px)*self.p_revision/(self.nvalues-1)
        candidates=[]
        for key,p in tracked.items():
            if key!=value:candidates.append((key,p*scale))
        candidates.append((value,new_x))
        candidates.sort(key=lambda item:item[1],reverse=True)
        selected=candidates[:2];selected_ids={k for k,_ in selected}
        # All untracked old categories receive the same noise-scaled mass.
        residual_raw=(old_res-(px if value not in tracked else 0.))*scale
        residual_raw+=sum(p for k,p in candidates if k not in selected_ids)
        norm=sum(p for _,p in selected)+residual_raw
        if not norm>0:raise FloatingPointError('invalid sparse posterior')
        selected=[(k,p/norm) for k,p in selected];residual_raw/=norm
        self.top1[idx]=selected[0][0];self.p1[idx]=selected[0][1]
        if len(selected)>1:self.top2[idx]=selected[1][0];self.p2[idx]=selected[1][1]
        else:self.top2[idx]=0;self.p2[idx]=0.
        self.residual[idx]=residual_raw;self.writes+=1;self.suppressed_events+=1
        return None
    def estimated_noise_rate(self):return self.p_noise
    def state_bytes_estimate(self):return sum(sys.getsizeof(x) for x in (self.top1,self.top2,self.p1,self.p2,self.residual))

class AdaptiveSparseBayesianRelationalNeuronV11(SparseBayesianRelationalNeuronV10):
    """Top-two sparse posterior with a score-gradient online noise estimate."""
    version="BRN-V0.11-SPARSE-ONLINE-NOISE"
    def __init__(self,contexts,subjects,relations,values,revision_probability,initial_noise=.25,rate_step=.002):
        if not 0<initial_noise<1-revision_probability:raise ValueError('invalid initial noise rate')
        super().__init__(contexts,subjects,relations,values,revision_probability,initial_noise)
        self.revision_probability=revision_probability;self.rate_step=rate_step
    def step(self,event,step_index=0):
        if event['kind']!='observe':return super().step(event,step_index)
        idx=self._index(event)
        if not self.top1[idx]:return super().step(event,step_index)
        value=int(event['value'])+1;a=self.top1[idx];b=self.top2[idx]
        if value==a:px=float(self.p1[idx])
        elif value==b:px=float(self.p2[idx])
        else:px=self._per_residual(idx)
        noise=self.p_noise;repeat=1.-self.revision_probability-noise;den=self.nvalues-1
        likelihood=px*repeat+(1.-px)*(self.revision_probability+noise)/den
        score=(-px+(1.-px)/den)/max(likelihood,1e-12)
        self.p_repeat=repeat
        result=super().step(event,step_index)
        delta=self.rate_step*max(-3.,min(3.,score))
        self.p_noise=max(.001,min(1.-self.revision_probability-.001,noise+delta))
        self.p_repeat=1.-self.revision_probability-self.p_noise
        return result
    def estimated_noise_rate(self):return self.p_noise

def _dict_bytes(mapping):
    return sys.getsizeof(mapping)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in mapping.items())
