"""EDRN V0.8: trusted corroboration with a registry of active stable sources.

This subclasses V0.7's trusted-source gate but does not allocate reputation
records for transient candidate sources. Only an ID currently attached to a
stable fact can accumulate reliability evidence, bounding registry growth by
the number of distinct stable sources rather than all event IDs.
"""
from architectures.experimental.edrn_source_reputation_v07_trusted_corroboration import TrustedCorroborationRelationalMemoryV07
import sys

class TrustedCorroborationRelationalMemoryV08(TrustedCorroborationRelationalMemoryV07):
    version='EDRN-V0.8-COMPACT-TRUSTED-SOURCES'
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.stable_source_counts={}
    def _is_stable_source(self,source):
        return bool(self.stable_source_counts.get(int(source),0))
    def _source(self,source,step):
        source=int(source)
        if not source or (source not in self.reputation and not self._is_stable_source(source)):
            return None
        return super()._source(source,step)
    def _update(self,source,success,step):
        # Transient sources are not allowed to create or bootstrap trust.
        if self._is_stable_source(source) or int(source) in self.reputation:
            super()._update(source,success,step)
    def step(self,event,step_index):
        i=self._index(event);before=int(self.stable_source[i])
        result=super().step(event,step_index);after=int(self.stable_source[i])
        if before!=after:
            if before:
                n=self.stable_source_counts.get(before,0)-1
                if n>0:self.stable_source_counts[before]=n
                else:
                    self.stable_source_counts.pop(before,None)
                    self.reputation.pop(before,None)
            if after:self.stable_source_counts[after]=self.stable_source_counts.get(after,0)+1
        return result
    def state_bytes_estimate(self):
        return super().state_bytes_estimate()+sys.getsizeof(self.stable_source_counts)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in self.stable_source_counts.items())
    def source_score(self,source,step=0):
        q=self._source(source,step)
        if q is None:return .5,0
        a,b,_=q
        return a/(a+b),a+b-2.
