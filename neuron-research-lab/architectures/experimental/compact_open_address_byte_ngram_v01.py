"""Compact variable-order byte n-gram counts using packed open-address tables."""
from __future__ import annotations
import math,sys,time
from array import array
from collections import Counter,defaultdict
import numpy as np
import torch

_MULT=11400714819323198485
_MASK=(1<<64)-1

class _ContextTable:
    def __init__(self,contexts):
        n=len(contexts);cap=8
        while n/cap>0.68:cap*=2
        self.capacity=cap;self.keys=array('I',[0])*cap;self.ids=array('i',[-1])*cap
        self.offsets=array('I');self.lengths=array('H');self.totals=array('I');self.labels=bytearray();self.counts=array('I')
        for row,(key,counter) in enumerate(contexts.items()):
            start=len(self.labels);total=sum(counter.values())
            self.offsets.append(start);self.lengths.append(len(counter));self.totals.append(total)
            for b,c in counter.items():self.labels.append(int(b));self.counts.append(int(c))
            pos=((int(key)*_MULT)&_MASK)&(cap-1)
            while self.ids[pos]>=0:pos=(pos+1)&(cap-1)
            self.keys[pos]=int(key);self.ids[pos]=row
        self.context_count=n
    def __len__(self):return self.context_count
    def lookup(self,key):
        pos=((int(key)*_MULT)&_MASK)&(self.capacity-1)
        while self.ids[pos]>=0:
            if int(self.keys[pos])==int(key):return int(self.ids[pos])
            pos=(pos+1)&(self.capacity-1)
        return -1
    def state_bytes_estimate(self):
        return sum(sys.getsizeof(x) for x in (self.keys,self.ids,self.offsets,self.lengths,self.totals,self.labels,self.counts))

class CompactOpenAddressByteNgramV01:
    """Orders 1..N, exact-count distributions, lower-order fallback, causal exclusion."""
    key_bytes=4
    def __init__(self,order,min_backoff_order=1):
        if not 1<=min_backoff_order<order<=4:raise ValueError('supported order must be 2..4 and min backoff order lower')
        self.order=order;self.min_backoff_order=min_backoff_order;self.tables={};self.counts={};self.short_counts={};self.entries=0;self.last_backoff_hits=0;self.last_selected_orders=[];self.build_seconds=0.
    @staticmethod
    def _key(data,pos,n):
        key=0
        for b in data[pos-n:pos]:key=(key<<8)|int(b)
        return key
    def build(self,data):
        t0=time.perf_counter();building={n:defaultdict(Counter) for n in range(self.min_backoff_order,self.order+1)};self.entries=0
        for pos in range(1,len(data)):
            value=int(data[pos])
            for n in building:
                if pos<n:continue
                building[n][self._key(data,pos,n)][value]+=1
                if n==self.order:self.entries+=1
        self.tables={n:_ContextTable(ctx) for n,ctx in building.items()}
        self.counts=self.tables[self.order];self.short_counts={n:self.tables[n] for n in self.tables if n<self.order}
        del building;self.build_seconds=time.perf_counter()-t0
        return self.build_seconds
    @property
    def estimated_payload_bytes(self):
        return sys.getsizeof(self.tables)+sum(sys.getsizeof(t)+sys.getsizeof(t.__dict__)+t.state_bytes_estimate() for t in self.tables.values())
    def features(self,positions,stream,exclude_current=False,backoff=False):
        npos=len(positions);dist=np.zeros((npos,256),dtype=np.float32);stats=np.zeros((npos,4),dtype=np.float32);hits=0;log256=math.log(256.);selected_orders=[0]*npos
        orders=range(self.order,self.min_backoff_order-1,-1) if backoff else (self.order,)
        for j,pos in enumerate(positions):
            pos=int(pos)
            if pos<self.order:continue
            observed=int(stream[pos]) if exclude_current else -1;selected=None;selected_order=self.order
            for n in orders:
                if pos<n:continue
                row=self.tables[n].lookup(self._key(stream,pos,n))
                if row<0:continue
                table=self.tables[n];start=int(table.offsets[row]);length=int(table.lengths[row]);stored_total=int(table.totals[row]);removed=False
                if exclude_current:
                    for ix in range(start,start+length):
                        if table.labels[ix]==observed:removed=True;break
                total=stored_total-int(removed)
                if total>0:selected=(table,start,length,total,observed,removed);selected_order=n;break
            if selected is None:continue
            table,start,length,total,observed,removed=selected
            selected_orders[j]=selected_order
            if selected_order<self.order:hits+=1
            entropy=0.;top=0
            for ix in range(start,start+length):
                b=int(table.labels[ix]);count=int(table.counts[ix])-int(removed and b==observed)
                if count<=0:continue
                p=count/total;dist[j,b]=p;top=max(top,count)
                if count!=total:entropy-=p*math.log(p)/log256
            stats[j]=[math.log1p(total),entropy,top/total,1.]
        self.last_backoff_hits=hits;self.last_selected_orders=selected_orders
        return torch.from_numpy(dist),torch.from_numpy(stats)
