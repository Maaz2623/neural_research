"""Compact open-addressed hash index for byte arena; exact checks handle collisions."""
from __future__ import annotations
import json,statistics,sys,time,platform
from array import array
from datetime import datetime
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from run_m03_compact_byte_arena_linear_v15 import LinearArena
from run_m03_compact_byte_arena_v14 import CompactByteArena, build_events
from run_m03_dynamic_byte_intern_v11 import InternedMemory
from run_m03_dynamic_byte_intern_scaling_v12 import PerSlotMemory
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

class OpenAddressArena(CompactByteArena):
    def __init__(self,core,hash_mode='blake2b64'):
        super().__init__(core,hash_mode);self.buckets=None;self.capacity=8;self.keys=array('Q',[0])*self.capacity;self.ids=array('i',[-1])*self.capacity;self.count=0
    def _slot(self,h,idx=None):
        pos=h&(self.capacity-1)
        while self.ids[pos]>=0:
            old=int(self.ids[pos])
            if int(self.keys[pos])==h:
                off=int(self.offsets[old]);n=int(self.lengths[old])
                if memoryview(self.arena)[off:off+n]==self._needle:return -old-1
            pos=(pos+1)&(self.capacity-1)
        if idx is not None:self.keys[pos]=h;self.ids[pos]=idx;self.count+=1
        return pos
    def _resize(self):
        oldk,oldi=self.keys,self.ids;self.capacity*=2;self.keys=array('Q',[0])*self.capacity;self.ids=array('i',[-1])*self.capacity;self.count=0
        for h,idx in zip(oldk,oldi):
            if idx<0:continue
            pos=int(h)&(self.capacity-1)
            while self.ids[pos]>=0:pos=(pos+1)&(self.capacity-1)
            self.keys[pos]=h;self.ids[pos]=idx;self.count+=1
    def intern(self,payload):
        payload=bytes(payload);h=self.digest(payload);self._needle=payload
        pos=self._slot(h)
        if pos<0:
            del self._needle;return -pos-1
        if (self.count+1)/self.capacity>0.7:
            self._resize();pos=self._slot(h)
        idx=len(self.offsets);self.offsets.append(len(self.arena));self.lengths.append(len(payload));self.arena.extend(payload)
        self.keys[pos]=h;self.ids[pos]=idx;self.count+=1;del self._needle
        return idx
    def state_bytes_estimate(self):
        return self.core.state_bytes_estimate()+sum(sys.getsizeof(x) for x in (self.arena,self.offsets,self.lengths,self.keys,self.ids))

def run(seed,ninitial):
    nkeys=160;pool,expected,revised,events=build_events(seed,ninitial,nkeys);routes={}
    for policy,cls in [('edrn',PerFactEvidenceMemoryV11),('sgtm',SourceGatedTemporalMemoryV02)]:
        kw=dict(reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)
        routes[policy+'_intern']=InternedMemory(cls(1,nkeys,1,**kw))
        routes[policy+'_perslot']=PerSlotMemory(cls(1,nkeys,1,**kw))
        routes[policy+'_linear64']=LinearArena(cls(1,nkeys,1,**kw),'blake2b64')
        routes[policy+'_open64']=OpenAddressArena(cls(1,nkeys,1,**kw),'blake2b64')
        routes[policy+'_open_collision']=OpenAddressArena(cls(1,nkeys,1,**kw),'constant')
    update={k:0. for k in routes}
    for t,e in enumerate(events):
        for name,m in routes.items():
            st=time.perf_counter();m.step(e,t);update[name]+=time.perf_counter()-st
    rows=[]
    for name,m in routes.items():
        correct=[];rev=[];stable=[];lat=[]
        for k in range(nkeys):
            st=time.perf_counter();m.step({'kind':'query','context':0,'subject':k,'relation':0},len(events)+k);lat.append(time.perf_counter()-st)
            ok=m.last_payload==pool[expected[k]];correct.append(ok);(rev if k in revised else stable).append(ok)
        unique=len(m.offsets) if hasattr(m,'offsets') else len(m.bytes_to_id)
        rows.append({'seed':seed,'initial_unique':ninitial,'observed_unique':unique,'route':name,'accuracy':statistics.mean(correct),'revision_accuracy':statistics.mean(rev),'stable_accuracy':statistics.mean(stable),'state_bytes':m.state_bytes_estimate(),'query_us':statistics.mean(lat)*1e6,'update_us_per_event':update[name]/len(events)*1e6})
    return rows

def main():
    cfg=json.loads((ROOT/'experiment_configs/m03_compact_byte_arena_hash_v16.json').read_text());start=time.perf_counter();rows=[]
    for n in cfg['initial_unique_counts']:
        for seed in cfg['seeds']:rows.extend(run(seed,n))
    summary={}
    for n in cfg['initial_unique_counts']:
        summary[str(n)]={}
        for route in sorted({r['route'] for r in rows}):
            xs=[r for r in rows if r['initial_unique']==n and r['route']==route]
            summary[str(n)][route]={k:{'mean':statistics.mean(r[k] for r in xs),'sd':statistics.stdev(r[k] for r in xs)} for k in ('accuracy','revision_accuracy','stable_accuracy','state_bytes','query_us','update_us_per_event')}
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','peak_process_rss_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-start},'per_seed':rows,'summary':summary,'limitations':['Synthetic symbolic streams; no learned text interface or LM.','Open addressing uses linear probing; forced identical hashes test worst-case collision behavior.','Python object-size estimates exclude allocator fragmentation; microtimings are noisy CPU measurements.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']} — compact open-addressed byte arena",'',f"Five paired seeds at 160 slots, 16/80/160 initial unique strings, and the same 25% revision/stale-report schedule as V13–V15. The arena stores each byte string once. A compact open-address table indexes 64-bit hashes; collisions are resolved by exact byte comparison and linear probing. Constant-hash mode forces worst-case collisions.",'','| Initial uniques | Route | Exact overall | Revisions | State (B) | Query (μs) | Update (μs/event) |','|---:|---|---:|---:|---:|---:|---:|']
    for n,z in summary.items():
        for route,a in z.items():
            f=lambda k:f"{a[k]['mean']:.3f} ± {a[k]['sd']:.3f}"
            lines.append(f"| {n} | {route} | {f('accuracy')} | {f('revision_accuracy')} | {a['state_bytes']['mean']:.0f} ± {a['state_bytes']['sd']:.0f} | {f('query_us')} | {f('update_us_per_event')} |")
    lines += ['', '**Decision rule:** the open-address table should approach linear-arena storage while recovering average-case intern-table update cost; exact output must remain unchanged even in collision stress. No natural-language roadmap credit.','',f"Raw: `{raw.relative_to(ROOT).as_posix()}`"]
    report=ROOT/f"experiments/milestone_03/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary},indent=2))
if __name__=='__main__':main()
