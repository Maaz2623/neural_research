"""Packed event-driven relational memory with source-aware confirmation.

Two matching observations from the same provenance count as one piece of
evidence. A matching observation from a different provenance commits the
candidate. An explicitly trusted event may update immediately. Provenance and
trust are supplied metadata; this module does not infer them from text.
"""
from array import array
import sys

class ProvenanceEventDrivenRelationalNeuronV05:
    version='EDRN-V0.5-PROVENANCE'
    def __init__(self,contexts,subjects,relations,evidence_window=512,allow_trusted_single=True):
        self.subjects=subjects;self.relations=relations;self.nslots=contexts*subjects*relations
        self.stable=array('H',[0])*self.nslots
        self.candidate=bytearray(self.nslots)
        self.pending_source=array('I',[0])*self.nslots
        self.last_step=array('I',[0])*self.nslots
        self.support=bytearray(self.nslots)
        self.evidence_window=evidence_window;self.allow_trusted_single=allow_trusted_single
        self.writes=0;self.revision_events=0;self.novelty_events=0
        self.suppressed_events=0;self.duplicate_source_events=0;self.provenance_commits=0;self.trusted_commits=0
    def _index(self,e):return (int(e['context'])*self.subjects+int(e['subject']))*self.relations+int(e['relation'])
    def step(self,event,step_index):
        i=self._index(event)
        if event['kind']=='query':return self.stable[i]-1 if self.stable[i] else None
        val=int(event['value'])
        if not 0<=val<255:raise ValueError('packed state supports values 0..254')
        encoded=val+1;current=self.stable[i]
        if not current:
            self.stable[i]=encoded;self.writes+=1;self.novelty_events+=1;return None
        if self.candidate[i] and int(step_index)-self.last_step[i]>self.evidence_window:
            self.candidate[i]=0;self.pending_source[i]=0;self.support[i]=0
        if encoded==current:
            if self.candidate[i]:self.suppressed_events+=1
            self.candidate[i]=0;self.pending_source[i]=0;self.support[i]=0;return None
        source=int(event.get('source_id',0))
        if event.get('trusted',False) and self.allow_trusted_single:
            self.stable[i]=encoded;self.candidate[i]=0;self.pending_source[i]=0;self.support[i]=0
            self.last_step[i]=int(step_index);self.writes+=1;self.revision_events+=1;self.trusted_commits+=1;return None
        if self.candidate[i]==encoded:
            if source and source!=self.pending_source[i]:
                self.stable[i]=encoded;self.candidate[i]=0;self.pending_source[i]=0;self.support[i]=0
                self.writes+=1;self.revision_events+=1;self.provenance_commits+=1
            else:
                self.duplicate_source_events+=1;self.suppressed_events+=1
            return None
        self.candidate[i]=encoded;self.pending_source[i]=source;self.support[i]=1;self.last_step[i]=int(step_index);self.suppressed_events+=1
        return None
    def state_bytes_estimate(self):
        return sum(sys.getsizeof(x) for x in (self.stable,self.candidate,self.pending_source,self.last_step,self.support))
