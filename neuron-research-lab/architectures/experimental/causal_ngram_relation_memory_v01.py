"""Causal byte n-gram associative memory used as a non-neural LM augmentation."""
from collections import defaultdict,Counter
class CausalNgramMemory:
    def __init__(self,order=4): self.order=order; self.counts=defaultdict(Counter)
    def observe(self,history,next_byte): self.counts[tuple(history[-self.order:])][int(next_byte)]+=1
    def predict(self,history):
        for n in range(min(self.order,len(history)),0,-1):
            row=self.counts.get(tuple(history[-n:]))
            if row:return row.most_common(1)[0][0],sum(row.values())
        return None,0
    @property
    def state_entries(self): return sum(len(v) for v in self.counts.values())
