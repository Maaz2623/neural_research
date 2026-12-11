"""EDRN V0.7: compact stable/candidate posterior with a soft query output.

This prototype keeps the V0.4 stable value and a single provisional candidate,
but exposes a calibrated two-value distribution while evidence is unresolved.
It is intended to preserve uncertainty when one observation cannot distinguish
a real revision from one-off noise.
"""
from array import array
import math,sys

class TwoHypothesisRelationalNeuronV07:
    version='EDRN-V0.7-TWO-HYPOTHESIS-POSTERIOR'
    def __init__(self,contexts,subjects,relations,values,revision_prior=.25,
                 false_candidate_prior=.075,repeat_likelihood=.95,
                 false_repeat_likelihood=.05/11,commit_probability=.95,
                 evidence_window=512):
        if values<2 or not 0<revision_prior<1 or not 0<false_candidate_prior<1:raise ValueError('invalid probability configuration')
        self.subjects=subjects;self.relations=relations;self.nvalues=values;self.nslots=contexts*subjects*relations
        self.stable=array('H',[0])*self.nslots;self.candidate=bytearray(self.nslots);self.support=bytearray(self.nslots);self.last_step=array('I',[0])*self.nslots
        self.revision_prior=revision_prior;self.false_candidate_prior=false_candidate_prior;self.repeat_likelihood=repeat_likelihood;self.false_repeat_likelihood=false_repeat_likelihood;self.commit_probability=commit_probability;self.evidence_window=evidence_window
        self.writes=0;self.revision_events=0;self.suppressed_events=0;self.novelty_events=0;self.posterior_commits=0
    def _index(self,e):return (int(e['context'])*self.subjects+int(e['subject']))*self.relations+int(e['relation'])
    def candidate_probability(self,support):
        if support<=0:return 0.
        odds=self.revision_prior/self.false_candidate_prior
        odds*= (self.repeat_likelihood/self.false_repeat_likelihood)**max(0,support-1)
        return odds/(1.+odds)
    def step(self,event,step_index):
        i=self._index(event)
        if event['kind']=='query':return self.stable[i]-1 if self.stable[i] else None
        value=int(event['value'])
        if not 0<=value<self.nvalues or value>=255:raise ValueError('value outside packed range')
        encoded=value+1;current=self.stable[i];t=int(step_index)
        if not current:self.stable[i]=encoded;self.writes+=1;self.novelty_events+=1;return None
        if self.candidate[i] and t-self.last_step[i]>self.evidence_window:
            self.candidate[i]=0;self.support[i]=0
        if encoded==current:
            if self.candidate[i]:self.suppressed_events+=1
            self.candidate[i]=0;self.support[i]=0;return None
        if self.candidate[i]==encoded:self.support[i]=min(255,self.support[i]+1)
        else:self.candidate[i]=encoded;self.support[i]=1;self.last_step[i]=t
        if self.candidate_probability(self.support[i])>=self.commit_probability:
            self.stable[i]=self.candidate[i];self.candidate[i]=0;self.support[i]=0;self.writes+=1;self.revision_events+=1;self.posterior_commits+=1
        else:self.suppressed_events+=1
        return None
    def distribution(self,event):
        i=self._index(event);probs=[0.]*self.nvalues;stable=self.stable[i]
        if not stable:return probs
        probs[stable-1]=1.
        if self.candidate[i]:
            candidate=self.candidate[i]-1;q=self.candidate_probability(self.support[i]);probs[stable-1]=1.-q;probs[candidate]=q
        return probs
    def state_bytes_estimate(self):
        arrays=sum(sys.getsizeof(x) for x in (self.stable,self.candidate,self.support,self.last_step))
        scalars=8*5
        return arrays+scalars+sys.getsizeof(self)
