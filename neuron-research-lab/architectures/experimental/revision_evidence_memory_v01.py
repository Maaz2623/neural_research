"""Packed per-key sequential evidence for persistent revisions vs transient noise."""
from __future__ import annotations
import math,sys
from array import array

class RevisionEvidenceMemoryV01:
    """Keep stable state and accumulate event likelihood evidence for a candidate.

    Differing observations start with prior odds p_revision/p_noise. Repeated
    candidate observations add a log-likelihood ratio for persistent revision
    versus transient corruption. Reversion to the stable value subtracts
    evidence. A candidate commits when posterior odds cross a configured bound.
    """
    version="REVISION-EVIDENCE-V0.1"
    def __init__(self,contexts,subjects,relations,values,revision_probability,noise_probability,
                 commit_odds=1.,evidence_window=512):
        if values<2 or revision_probability<=0 or noise_probability<=0 or revision_probability+noise_probability>=1:
            raise ValueError('rates must be positive and their sum below one')
        if commit_odds<=0:raise ValueError('commit_odds must be positive')
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations;self.values=values
        self.p_revision=revision_probability;self.p_noise=noise_probability;self.commit_odds=commit_odds;self.evidence_window=evidence_window
        self.stable=array('H',[0])*self.nslots;self.candidate=array('H',[0])*self.nslots;self.has_candidate=bytearray(self.nslots)
        self.log_odds=array('f',[0.])*self.nslots;self.last_step=array('I',[0])*self.nslots
        v=values-1;r=revision_probability;n=noise_probability
        # One observation is equally likely under either cause conditional on
        # it differing from stable state, so start from event-rate prior odds.
        self.prior_log_odds=math.log(r/n)
        # Probability of the same candidate next time if the revision persists.
        p1=(1.-r)*(1.-n)+n/v
        # Probability of observing that candidate if the initial event was noise.
        p0=(r*(1.-n)+n)/v
        self.same_candidate_log_lr=math.log(max(p1,1e-12)/max(p0,1e-12))
        # Likelihood ratio for an observation returning to the stable value.
        p1_back=(n+r*(1.-n))/v
        p0_back=(1.-r-n)+r*n/v
        self.stable_return_log_lr=math.log(max(p1_back,1e-12)/max(p0_back,1e-12))
        self.writes=0;self.revision_commits=0;self.noise_rejections=0;self.expirations=0
    def _index(self,e):return (e['context']*self.subjects+e['subject'])*self.relations+e['relation']
    def step(self,event,step_index=0):
        i=self._index(event);stable=self.stable[i]
        if event['kind']=='query':return stable-1 if stable else None
        value=int(event['value'])+1
        if not stable:
            self.stable[i]=value;self.writes+=1;return None
        if self.has_candidate[i] and step_index-self.last_step[i]>self.evidence_window:
            self.has_candidate[i]=0;self.candidate[i]=0;self.log_odds[i]=0.;self.expirations+=1
        if value==stable:
            if self.has_candidate[i]:
                self.log_odds[i]+=self.stable_return_log_lr;self.last_step[i]=step_index
                if self.log_odds[i]<0:
                    self.has_candidate[i]=0;self.candidate[i]=0;self.log_odds[i]=0.;self.noise_rejections+=1
            return None
        if self.has_candidate[i] and value==self.candidate[i]:
            self.log_odds[i]+=self.same_candidate_log_lr;self.last_step[i]=step_index
        else:
            if self.has_candidate[i]:self.noise_rejections+=1
            self.has_candidate[i]=1;self.candidate[i]=value;self.log_odds[i]=self.prior_log_odds;self.last_step[i]=step_index
        if self.has_candidate[i] and self.log_odds[i]>=math.log(self.commit_odds):
            self.stable[i]=self.candidate[i];self.candidate[i]=0;self.has_candidate[i]=0;self.log_odds[i]=0.;self.writes+=1;self.revision_commits+=1
        return None
    def state_bytes_estimate(self):
        return sum(sys.getsizeof(x) for x in (self.stable,self.candidate,self.has_candidate,self.log_odds,self.last_step))
