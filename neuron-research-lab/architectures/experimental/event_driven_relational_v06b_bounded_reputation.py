"""V0.6 with a fixed-capacity LRU table and quantized Beta evidence."""
from array import array
import math,sys
from architectures.experimental.event_driven_relational_v06_reputation import ReputationEventDrivenRelationalNeuronV06

class BoundedReputationEventDrivenRelationalNeuronV06B(ReputationEventDrivenRelationalNeuronV06):
    version='EDRN-V0.6B-BOUNDED-QUANTIZED-REPUTATION'
    SCALE=8
    def __init__(self,*args,max_sources=16,**kwargs):
        super().__init__(*args,**kwargs);self.reputation={}
        c=int(max_sources);self.max_sources=c
        self.source_ids=array('I',[0])*c
        self.positive=bytearray([self.SCALE])*c
        self.negative=bytearray([self.SCALE])*c
        self.last_decay=array('I',[0])*c
        self.last_used=array('I',[0])*c
        self.evictions=0
    def _find(self,source,step,create=True,touch=True):
        source=int(source)
        if not source:return -1
        for i,x in enumerate(self.source_ids):
            if x==source:slot=i;break
        else:
            if not create:return -1
            try:slot=self.source_ids.index(0)
            except ValueError:
                slot=min(range(self.max_sources),key=lambda j:self.last_used[j]);self.evictions+=1
            self.source_ids[slot]=source;self.positive[slot]=self.SCALE;self.negative[slot]=self.SCALE
            self.last_decay[slot]=int(step);self.last_used[slot]=int(step);return slot
        dt=max(0,int(step)-self.last_decay[slot])
        decay=math.exp(-math.log(2)*dt/self.half_life)
        if touch:
            self.positive[slot]=self.SCALE+round((self.positive[slot]-self.SCALE)*decay)
            self.negative[slot]=self.SCALE+round((self.negative[slot]-self.SCALE)*decay)
            self.last_decay[slot]=int(step);self.last_used[slot]=int(step)
        return slot
    def source_score(self,source,step=0,peek=False):
        i=self._find(source,step,create=not peek,touch=not peek)
        if i<0:return .5,0
        dt=max(0,int(step)-self.last_decay[i]);decay=math.exp(-math.log(2)*dt/self.half_life)
        a=self.SCALE+round((self.positive[i]-self.SCALE)*decay);b=self.SCALE+round((self.negative[i]-self.SCALE)*decay)
        return a/(a+b),max(0.,(a+b-2*self.SCALE)/self.SCALE)
    def _update(self,source,success,step):
        i=self._find(source,step,create=True)
        if i<0:return
        field=self.positive if success else self.negative
        field[i]=min(255,field[i]+self.SCALE)
    def state_bytes_estimate(self):
        packed=sum(sys.getsizeof(a) for a in (self.stable,self.stable_source,self.candidate,self.pending_source,self.last_step))
        sources=sum(sys.getsizeof(a) for a in (self.source_ids,self.positive,self.negative,self.last_decay,self.last_used))
        return packed+sources+sys.getsizeof(self.reputation)+sys.getsizeof(self)
