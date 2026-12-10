"""CBRM v0.1: relation-keyed memory storing values as UTF-8 byte strings.

Unlike categorical BRN, this representation has no fixed value vocabulary.
A slot stores a byte sequence directly. Optional corroboration protects
against one-off revisions; this is a simple comparator, not a learned model.
"""
import sys

def _dict_bytes(d):
    return sys.getsizeof(d)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in d.items())

class CompositionalByteRelationMemory:
    version="CBRM-V0.1"
    def __init__(self, revision_confirmations=2):
        if revision_confirmations < 1: raise ValueError("revision_confirmations must be positive")
        self.memory={}; self.pending={}; self.revision_confirmations=revision_confirmations
        self.writes=0; self.revisions=0; self.suppressed=0
    @staticmethod
    def encode(value): return value.encode("utf-8") if isinstance(value,str) else bytes(value)
    def observe(self, key, value):
        key=tuple(key); value=self.encode(value)
        if key not in self.memory:
            self.memory[key]=value; self.writes+=1; return
        if value==self.memory[key]: self.pending.pop(key,None); self.suppressed+=1; return
        candidate,count=self.pending.get(key,(None,0))
        count=count+1 if candidate==value else 1
        if count>=self.revision_confirmations:
            self.memory[key]=value; self.pending.pop(key,None); self.revisions+=1; self.writes+=1
        else: self.pending[key]=(value,count); self.suppressed+=1
    def query(self,key):
        value=self.memory.get(tuple(key))
        return None if value is None else value.decode("utf-8",errors="replace")
    def query_text(self,key):
        return self.query(key)
    def state_bytes_estimate(self): return _dict_bytes(self.memory)+_dict_bytes(self.pending)
