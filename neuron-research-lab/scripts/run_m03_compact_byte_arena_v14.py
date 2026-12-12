"""Compact collision-safe byte arena compared on V13's cardinality/revision streams."""
from __future__ import annotations
import hashlib,json,random,statistics,sys,time,platform,string
from array import array
from datetime import datetime
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from run_m03_dynamic_byte_intern_v11 import InternedMemory
from run_m03_dynamic_byte_intern_scaling_v12 import PerSlotMemory
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

class CompactByteArena:
    """One byte arena, compact offset/length arrays, digest buckets, exact collision checks."""
    def __init__(self,core,hash_mode='blake2b64'):
        self.core=core;self.hash_mode=hash_mode;self.arena=bytearray();self.offsets=array('I');self.lengths=array('I');self.buckets={};self.last_payload=None
    def digest(self,payload):
        if self.hash_mode=='constant':return 0
        return int.from_bytes(hashlib.blake2b(payload,digest_size=8).digest(),'little')
    def intern(self,payload):
        payload=bytes(payload);h=self.digest(payload);bucket=self.buckets.get(h)
        if bucket is not None:
            view=memoryview(self.arena)
            for idx in bucket:
                off=int(self.offsets[idx]);n=int(self.lengths[idx])
                if view[off:off+n]==payload:return idx
            del view
        else:
            bucket=[];self.buckets[h]=bucket
        idx=len(self.offsets);self.offsets.append(len(self.arena));self.lengths.append(len(payload));self.arena.extend(payload);bucket.append(idx)
        return idx
    def value_at(self,idx):
        off=int(self.offsets[idx]);n=int(self.lengths[idx]);return bytes(self.arena[off:off+n])
    def step(self,event,t):
        self.last_payload=None
        if event['kind']=='query':
            idx=self.core.step(dict(event),t)
            if idx is not None and 0<=int(idx)<len(self.offsets):self.last_payload=self.value_at(int(idx))
            return idx
        e=dict(event);e['value']=self.intern(e.pop('value_bytes'));return self.core.step(e,t)
    def state_bytes_estimate(self):
        import sys as _s
        tables=_s.getsizeof(self.buckets)
        for h,ids in self.buckets.items():tables+=_s.getsizeof(h)+_s.getsizeof(ids)+sum(_s.getsizeof(i) for i in ids)
        return self.core.state_bytes_estimate()+_s.getsizeof(self.arena)+_s.getsizeof(self.offsets)+_s.getsizeof(self.lengths)+tables

def random_bytes(rng):return ''.join(rng.choice(string.ascii_lowercase) for _ in range(12)).encode('ascii')

def build_events(seed,ninitial,nkeys=160):
    rng=random.Random(seed*1009+ninitial);pool=[]
    while len(pool)<ninitial+nkeys//4:
        v=random_bytes(rng)
        if v not in pool:pool.append(v)
    init=[k%ninitial for k in range(nkeys)];truth=init.copy();owners=[1 if k<nkeys//2 else 2 for k in range(nkeys)];events=[]
    for _ in range(6):
        order=list(range(nkeys));rng.shuffle(order)
        for k in order:
            v=init[k];events.append({'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'value_bytes':pool[v],'source_id':owners[k],'valid_at':738156})
    revised=set(rng.sample(range(nkeys),nkeys//4));expected=truth.copy()
    for k in sorted(revised):
        new=ninitial+(k%(nkeys//4));old=truth[k];expected[k]=new
        for v,src,stamp in [(new,owners[k],738256),(new,3-owners[k],738256),(old,owners[k],738156),(old,3-owners[k],738156)]:events.append({'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'value_bytes':pool[v],'source_id':src,'valid_at':stamp})
    return pool,expected,revised,events

def run(seed,ninitial):
    nkeys=160;pool,expected,revised,events=build_events(seed,ninitial,nkeys);routes={}
    for policy,cls in [('edrn',PerFactEvidenceMemoryV11),('sgtm',SourceGatedTemporalMemoryV02)]:
        kw=dict(reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)
        routes[policy+'_intern']=InternedMemory(cls(1,nkeys,1,**kw))
        routes[policy+'_perslot']=PerSlotMemory(cls(1,nkeys,1,**kw))
        routes[policy+'_arena64']=CompactByteArena(cls(1,nkeys,1,**kw),'blake2b64')
        routes[policy+'_arena_collision']=CompactByteArena(cls(1,nkeys,1,**kw),'constant')
    update_seconds={k:0. for k in routes}
    for t,e in enumerate(events):
        for name,m in routes.items():
            st=time.perf_counter();m.step(e,t);update_seconds[name]+=time.perf_counter()-st
    rows=[]
    for name,m in routes.items():
        correct=[];revision=[];stable=[];queries=[]
        for k in range(nkeys):
            st=time.perf_counter();m.step({'kind':'query','context':0,'subject':k,'relation':0},len(events)+k);queries.append(time.perf_counter()-st)
            ok=m.last_payload==pool[expected[k]];correct.append(ok);(revision if k in revised else stable).append(ok)
        uniques=len(m.offsets) if isinstance(m,CompactByteArena) else len(m.bytes_to_id)
        rows.append({'seed':seed,'initial_unique':ninitial,'observed_unique':uniques,'slots':nkeys,'route':name,'accuracy':statistics.mean(correct),'revision_accuracy':statistics.mean(revision),'stable_accuracy':statistics.mean(stable),'state_bytes':m.state_bytes_estimate(),'query_us':statistics.mean(queries)*1e6,'update_us_per_event':update_seconds[name]/len(events)*1e6})
    return rows

def main():
    cfg=json.loads((ROOT/'experiment_configs/m03_compact_byte_arena_v14.json').read_text());start=time.perf_counter();rows=[]
    for n in cfg['initial_unique_counts']:
        for seed in cfg['seeds']:rows.extend(run(seed,n))
    summary={}
    for n in cfg['initial_unique_counts']:
        summary[str(n)]={}
        for route in sorted({r['route'] for r in rows}):
            xs=[r for r in rows if r['initial_unique']==n and r['route']==route]
            summary[str(n)][route]={k:{'mean':statistics.mean(r[k] for r in xs),'sd':statistics.stdev(r[k] for r in xs)} for k in ('accuracy','revision_accuracy','stable_accuracy','state_bytes','query_us','update_us_per_event')}
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','peak_process_rss_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-start},'per_seed':rows,'summary':summary,'limitations':['Synthetic symbolic streams; no learned text parser or language model.','Forced constant-hash mode is a collision-correctness stress test, not a realistic hash distribution or throughput baseline.','Python object size estimates exclude allocator fragmentation; microtimings are noisy.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']} — compact byte arena",'',f"Five paired seeds at 160 slots and initial unique counts 16/80/160, with 25% newer revisions followed by stale reports. All routes share V13's deterministic stream. The arena stores each spelling once in a bytearray, uses compact offset/length arrays, and indexes 64-bit BLAKE2 digests; bucket hits are verified against exact bytes. A constant-hash mode deliberately puts all spellings in one bucket to test collision handling.",'','| Initial uniques | Route | Exact overall | Revisions | Stable | State (B) | Query (μs) | Update (μs/event) |','|---:|---|---:|---:|---:|---:|---:|---:|']
    for n,z in summary.items():
        for route,a in z.items():
            f=lambda k:f"{a[k]['mean']:.3f} ± {a[k]['sd']:.3f}"
            lines.append(f"| {n} | {route} | {f('accuracy')} | {f('revision_accuracy')} | {f('stable_accuracy')} | {a['state_bytes']['mean']:.0f} ± {a['state_bytes']['sd']:.0f} | {f('query_us')} | {f('update_us_per_event')} |")
    lines += ['', '**Interpretation:** compare arena storage and costs to the corrected intern and per-slot baselines. The collision route must preserve the same exact outputs even under deliberate hash collisions. No language-model roadmap credit from this synthetic storage test.','',f"Raw: `{raw.relative_to(ROOT).as_posix()}`"]
    report=ROOT/f"experiments/milestone_03/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary},indent=2))
if __name__=='__main__':main()
