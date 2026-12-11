"""EDRN V0.7: require an established source to corroborate revisions.

Stable observations build a decayed Beta reputation for their source. A
candidate can commit after a trusted source confirms it, but two unknown
sources cannot promote one another. This tests a specific collusion failure
in EDRN V0.6; source IDs are explicit input metadata.
"""
from array import array
import math,sys

class TrustedCorroborationRelationalMemoryV07:
    version='EDRN-V0.7-TRUSTED-CORROBORATION'
    def __init__(self,contexts,subjects,relations,evidence_window=512,
                 reputation_threshold=.80,min_resolved=3,half_life_events=256):
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations
        self.stable=array('H',[0])*self.nslots;self.stable_source=array('I',[0])*self.nslots
        self.candidate=bytearray(self.nslots);self.pending_source=array('I',[0])*self.nslots
        self.last_step=array('I',[0])*self.nslots;self.evidence_window=evidence_window
        self.threshold=reputation_threshold;self.min_resolved=min_resolved;self.half_life=half_life_events
        self.reputation={};self.writes=0;self.revision_events=0;self.novelty_events=0
        self.rejections=0;self.untrusted_corroborations=0;self.trusted_commits=0
    def _index(self,e):return (int(e['context'])*self.subjects+int(e['subject']))*self.relations+int(e['relation'])
    def _source(self,source,step):
        source=int(source)
        if not source:return None
        if source not in self.reputation:self.reputation[source]=[1.,1.,int(step)]
        a,b,last=self.reputation[source];decay=math.exp(-math.log(2)*max(0,int(step)-last)/self.half_life)
        q=[1.+(a-1.)*decay,1.+(b-1.)*decay,int(step)];self.reputation[source]=q;return q
    def _update(self,source,success,step):
        q=self._source(source,step)
        if q is not None:q[0 if success else 1]+=1.
    def source_score(self,source,step=0):
        q=self._source(source,step)
        if q is None:return .5,0
        a,b,_=q;return a/(a+b),a+b-2.
    def _trusted(self,source,step):
        score,n=self.source_score(source,step)
        return n>=self.min_resolved and score>=self.threshold
    def step(self,event,step_index):
        i=self._index(event)
        if event['kind']=='query':return self.stable[i]-1 if self.stable[i] else None
        value=int(event['value'])
        if not 0<=value<255:raise ValueError('packed state supports values 0..254')
        enc=value+1;cur=self.stable[i];src=int(event.get('source_id',0));t=int(step_index)
        if not cur:
            self.stable[i]=enc;self.stable_source[i]=src;self.writes+=1;self.novelty_events+=1;return None
        if self.candidate[i] and t-self.last_step[i]>self.evidence_window:
            self.candidate[i]=0;self.pending_source[i]=0
        pending=int(self.pending_source[i]);cand=int(self.candidate[i])
        if enc==cur:
            if cand and src and src!=pending:
                self._update(pending,False,t);self._update(src,True,t);self.rejections+=1
                self.candidate[i]=0;self.pending_source[i]=0
            elif src and src==int(self.stable_source[i]):
                self._update(src,True,t)
            return None
        # The established source for the current value may be the first
        # independent witness to a genuine revision. Let its history mature,
        # but do not let unrelated unknown sources bootstrap each other.
        if src and src==int(self.stable_source[i]):
            self._update(src,True,t)
        if self._trusted(src,t):
            oldsrc=int(self.stable_source[i])
            self.stable[i]=enc;self.stable_source[i]=src;self.candidate[i]=0;self.pending_source[i]=0
            self.writes+=1;self.revision_events+=1;self.trusted_commits+=1;self._update(src,True,t)
            return None
        if cand==enc and src and src!=pending:
            # Do not let two unestablished sources create mutual trust.
            self.untrusted_corroborations+=1;return None
        if cand!=enc:
            self.candidate[i]=enc;self.pending_source[i]=src;self.last_step[i]=t
        return None
    def state_bytes_estimate(self):
        packed=sum(sys.getsizeof(a) for a in (self.stable,self.stable_source,self.candidate,self.pending_source,self.last_step))
        rep=sys.getsizeof(self.reputation)+sum(sys.getsizeof(k)+sys.getsizeof(v)+sum(sys.getsizeof(z) for z in v) for k,v in self.reputation.items())
        return packed+rep+sys.getsizeof(self)
