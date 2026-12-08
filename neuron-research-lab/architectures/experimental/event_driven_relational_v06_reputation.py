"""Event-driven relational memory with decaying, outcome-based source reputation.

Trust flags are deliberately ignored. Sources gain reputation only when their
candidate is corroborated by a different source; they lose reputation when an
independent source reaffirms the previously stable value against their pending
candidate, or when a corroborated revision replaces a value they last wrote.
"""
from array import array
import math, sys

class ReputationEventDrivenRelationalNeuronV06:
    version='EDRN-V0.6-DECAYING-SOURCE-REPUTATION'
    def __init__(self,contexts,subjects,relations,evidence_window=512,
                 reputation_threshold=.80,min_resolved=3,half_life_events=256):
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations
        self.stable=array('H',[0])*self.nslots
        self.stable_source=array('I',[0])*self.nslots
        self.candidate=bytearray(self.nslots)
        self.pending_source=array('I',[0])*self.nslots
        self.last_step=array('I',[0])*self.nslots
        self.evidence_window=evidence_window;self.threshold=reputation_threshold
        self.min_resolved=min_resolved;self.half_life=half_life_events
        self.reputation={};self.writes=0;self.revision_events=0
        self.reputation_commits=0;self.corroborated_commits=0;self.pending_events=0
    def _index(self,e):return (int(e['context'])*self.subjects+int(e['subject']))*self.relations+int(e['relation'])
    def _source(self,source,step):
        source=int(source)
        if not source:return None
        if source not in self.reputation:self.reputation[source]=[1.,1.,int(step)]
        a,b,last=self.reputation[source]
        decay=math.exp(-math.log(2)*max(0,int(step)-last)/self.half_life)
        a=1.+(a-1.)*decay;b=1.+(b-1.)*decay
        self.reputation[source]=[a,b,int(step)]
        return self.reputation[source]
    def _update(self,source,success,step):
        q=self._source(source,step)
        if q is not None:q[0 if success else 1]+=1.
    def source_score(self,source,step=0):
        q=self._source(source,step)
        if q is None:return .5,0
        a,b,_=q
        return a/(a+b),a+b-2.
    def step(self,event,step_index):
        i=self._index(event)
        if event['kind']=='query':return self.stable[i]-1 if self.stable[i] else None
        x=int(event['value'])
        if not 0<=x<255:raise ValueError('packed state supports values 0..254')
        enc=x+1;cur=self.stable[i];src=int(event.get('source_id',0));t=int(step_index)
        if not cur:
            self.stable[i]=enc;self.stable_source[i]=src;self.writes+=1;return None
        if self.candidate[i] and t-self.last_step[i]>self.evidence_window:
            self.candidate[i]=0;self.pending_source[i]=0
        if enc==cur:
            pending=int(self.pending_source[i])
            if self.candidate[i] and src and src!=pending:
                self._update(pending,False,t);self._update(src,True,t)
            self.candidate[i]=0;self.pending_source[i]=0
            return None
        score,n=self.source_score(src,t)
        if n>=self.min_resolved and score>=self.threshold:
            oldsrc=int(self.stable_source[i])
            if oldsrc and oldsrc!=src:self._update(oldsrc,False,t)
            self.stable[i]=enc;self.stable_source[i]=src
            self.candidate[i]=0;self.pending_source[i]=0
            self.writes+=1;self.revision_events+=1;self.reputation_commits+=1
            return None
        pending=int(self.pending_source[i]);cand=int(self.candidate[i])
        if cand==enc and src and src!=pending:
            oldsrc=int(self.stable_source[i])
            if oldsrc and oldsrc!=pending and oldsrc!=src:self._update(oldsrc,False,t)
            self.stable[i]=enc;self.stable_source[i]=src
            self.candidate[i]=0;self.pending_source[i]=0
            self.writes+=1;self.revision_events+=1;self.corroborated_commits+=1
            self._update(pending,True,t);self._update(src,True,t)
            return None
        if cand==enc:
            self.pending_events+=1;return None
        self.candidate[i]=enc;self.pending_source[i]=src;self.last_step[i]=t
        self.pending_events+=1
        return None
    def state_bytes_estimate(self):
        packed=sum(sys.getsizeof(a) for a in (self.stable,self.stable_source,self.candidate,self.pending_source,self.last_step))
        reputation=sys.getsizeof(self.reputation)+sum(sys.getsizeof(k)+sys.getsizeof(v)+sum(sys.getsizeof(z) for z in v) for k,v in self.reputation.items())
        return packed+reputation+sys.getsizeof(self)
