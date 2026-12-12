"""EDRN V0.9: trusted sources need corroboration when sources disagree.

V0.8 immediately commits any contradiction from a trusted source and therefore
cannot learn that the source later became unreliable. V0.9 makes trusted
contradictions provisional. A distinct trusted source must confirm the same
candidate; a trusted return to the stable value rejects it and records the
candidate source as a failure. Reputation is still stored only for sources
currently attached to stable facts.
"""
from architectures.experimental.edrn_source_reputation_v08_compact_registry import TrustedCorroborationRelationalMemoryV08

class OutcomeGatedSourceMemoryV09(TrustedCorroborationRelationalMemoryV08):
    version='EDRN-V0.9-OUTCOME-GATED-SOURCES'
    def _sync_registry(self,source_before,source_after):
        if source_before==source_after:return
        if source_before:
            n=self.stable_source_counts.get(source_before,0)-1
            if n>0:self.stable_source_counts[source_before]=n
            else:
                self.stable_source_counts.pop(source_before,None);self.reputation.pop(source_before,None)
        if source_after:self.stable_source_counts[source_after]=self.stable_source_counts.get(source_after,0)+1
    def step(self,event,step_index):
        i=self._index(event)
        if event['kind']=='query':return self.stable[i]-1 if self.stable[i] else None
        value=int(event['value'])
        if not 0<=value<255:raise ValueError('packed state supports values 0..254')
        enc=value+1;cur=int(self.stable[i]);src=int(event.get('source_id',0));t=int(step_index)
        if not cur:
            before=int(self.stable_source[i]);self.stable[i]=enc;self.stable_source[i]=src;self.writes+=1;self.novelty_events+=1
            self._sync_registry(before,src);return None
        if self.candidate[i] and t-int(self.last_step[i])>self.evidence_window:
            self.candidate[i]=0;self.pending_source[i]=0
        cand=int(self.candidate[i]);pending=int(self.pending_source[i]);stable_src=int(self.stable_source[i])
        if enc==cur:
            if cand:
                # An independent return to stable resolves the candidate as
                # unreliable; same-source reversion is also negative evidence.
                if src and src!=pending:
                    self._update(pending,False,t);self._update(src,True,t);self.rejections+=1
                elif src and src==pending:
                    self._update(pending,False,t);self.rejections+=1
                self.candidate[i]=0;self.pending_source[i]=0
            elif src and (src==stable_src or self._is_stable_source(src)):
                self._update(src,True,t)
            return None
        if cand==enc:
            if src and src!=pending:
                if self._trusted(src,t):
                    before=stable_src;self.stable[i]=enc;self.stable_source[i]=src
                    self.candidate[i]=0;self.pending_source[i]=0;self.writes+=1;self.revision_events+=1;self.trusted_commits+=1
                    self._update(pending,True,t);self._update(src,True,t);self._sync_registry(before,src)
                else:self.untrusted_corroborations+=1
            return None
        # Every contradictory value, even from an established source, remains
        # provisional until a distinct trusted source confirms it.
        self.candidate[i]=enc;self.pending_source[i]=src;self.last_step[i]=t
        return None
