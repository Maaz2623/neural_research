"""Break-even scaling study: shared dynamic intern table vs copied per-slot bytes."""
from __future__ import annotations
import json,random,statistics,sys,time,platform
from datetime import datetime
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from run_m03_dynamic_byte_intern_v11 import InternedMemory, word
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

class PerSlotMemory(InternedMemory):
    def __init__(self,core): super().__init__(core);self.slot_payload=[None]*core.nslots
    def intern(self,payload):
        # Per-slot readout does not need the shared ID->bytes reverse table.
        payload=bytes(payload);idx=self.bytes_to_id.get(payload)
        if idx is None:
            idx=len(self.bytes_to_id);owned=bytes(bytearray(payload));self.bytes_to_id[owned]=idx
        return idx
    def step(self,event,t):
        if event['kind']=='query':
            idx=self.core.step(dict(event),t)
            if idx is not None:
                self.last_payload=self.slot_payload[self.core._index(event)]
            return idx
        e=dict(event);raw=bytes(e.pop('value_bytes'));idx=self.intern(raw);e['value']=idx
        result=self.core.step(e,t)
        slot=self.core._index(e)
        # Copy observed bytes into the slot whenever the core commits this value.
        if int(self.core.stable[slot])==idx+1:self.slot_payload[slot]=bytes(bytearray(raw))
        return result
    def state_bytes_estimate(self):
        import sys as _s
        mapping=_s.getsizeof(self.bytes_to_id)+sum(_s.getsizeof(k)+_s.getsizeof(v) for k,v in self.bytes_to_id.items())
        return self.core.state_bytes_estimate()+mapping+_s.getsizeof(self.slot_payload)+sum(_s.getsizeof(x) for x in self.slot_payload if x is not None)

def run(seed,nkeys,nvalues=16):
    rng=random.Random(seed);pool=[]
    while len(pool)<nvalues:
        x=word(rng)
        if x not in pool:pool.append(x)
    truth=[rng.randrange(nvalues) for _ in range(nkeys)]
    routes={}
    for pol,klass in [('edrn',PerFactEvidenceMemoryV11),('sgtm',SourceGatedTemporalMemoryV02)]:
        kw=dict(reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)
        routes[pol+'_intern']=InternedMemory(klass(1,nkeys,1,**kw))
        routes[pol+'_perslot']=PerSlotMemory(klass(1,nkeys,1,**kw))
    t=0
    for _ in range(6):
        order=list(range(nkeys));rng.shuffle(order)
        for k in order:
            v=truth[k];src=1 if k<nkeys//2 else 2
            ev={'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'value_bytes':pool[v],'source_id':src,'valid_at':738156}
            for m in routes.values():m.step(ev,t)
            t+=1
    rows=[]
    for name,m in routes.items():
        ok=[];lat=[]
        for k in range(nkeys):
            e={'kind':'query','context':0,'subject':k,'relation':0};st=time.perf_counter();m.step(e,t+k);lat.append(time.perf_counter()-st);ok.append(m.last_payload==pool[truth[k]])
        rows.append({'seed':seed,'keys':nkeys,'route':name,'accuracy':statistics.mean(ok),'state_bytes':m.state_bytes_estimate(),'query_us':statistics.mean(lat)*1e6,'payloads':len(m.bytes_to_id)})
    return rows

def main():
    cfg=json.loads((ROOT/'experiment_configs/m03_dynamic_byte_intern_scaling_v12.json').read_text());start=time.perf_counter();rows=[]
    for n in cfg['key_counts']:
        for seed in cfg['seeds']:
            rows.extend(run(seed,n,cfg['unique_values']))
    summary={}
    for n in cfg['key_counts']:
        summary[str(n)]={}
        for route in sorted({r['route'] for r in rows}):
            xs=[r for r in rows if r['keys']==n and r['route']==route]
            summary[str(n)][route]={k:{'mean':statistics.mean(r[k] for r in xs),'sd':statistics.stdev(r[k] for r in xs)} for k in ('accuracy','state_bytes','query_us')}
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','peak_process_rss_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-start},'per_seed':rows,'summary':summary,'limitations':['Clean repeated-fact storage scaling diagnostic; no conflicts or language parsing.','Python object size estimates exclude allocator fragmentation and process-level overhead.','Five seeds share the same size schedule; query microtimings are noisy CPU measurements.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']} — dynamic byte intern-table break-even",'',f"Five seeds per point; {cfg['unique_values']} arbitrary spellings repeated over increasing fact-slot counts. Every policy receives identical facts and query order. Shared interning stores one spelling table for output; per-slot storage uses only the spelling→ID input map plus one UTF-8 copy for each committed slot (it does not retain an unnecessary reverse table).",'','| Slots | EDRN intern bytes | EDRN per-slot bytes | SGTM intern bytes | SGTM per-slot bytes | Exact accuracy |','|---:|---:|---:|---:|---:|---:|']
    for n in cfg['key_counts']:
        z=summary[str(n)];fmt=lambda r:f"{z[r]['state_bytes']['mean']:.0f} ± {z[r]['state_bytes']['sd']:.0f}"
        acc=min(z[r]['accuracy']['mean'] for r in z)
        lines.append(f"| {n} | {fmt('edrn_intern')} | {fmt('edrn_perslot')} | {fmt('sgtm_intern')} | {fmt('sgtm_perslot')} | {acc:.3f} |")
    lines += ['', '**Decision rule:** shared interning is a storage improvement only when its complete estimated state is below per-slot copying while preserving exact answers. This experiment isolates storage scaling; it does not establish language learning.','',f"Raw: `{raw.relative_to(ROOT).as_posix()}`"]
    report=ROOT/f"experiments/milestone_03/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary},indent=2))
if __name__=='__main__':main()
