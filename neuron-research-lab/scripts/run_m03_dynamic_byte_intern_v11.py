"""Online byte-string interning for categorical temporal memories; controlled symbolic diagnostic."""
from __future__ import annotations
import json, random, statistics, sys, time, platform
from datetime import datetime
from pathlib import Path
import psutil

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

class InternedMemory:
    def __init__(self, core):
        self.core=core; self.bytes_to_id={}; self.id_to_bytes=[]; self.last_payload=None
    def intern(self, payload):
        payload=bytes(payload)
        idx=self.bytes_to_id.get(payload)
        if idx is None:
            idx=len(self.id_to_bytes); owned=bytes(bytearray(payload))
            self.bytes_to_id[owned]=idx; self.id_to_bytes.append(owned)
        return idx
    def step(self,event,t):
        self.last_payload=None
        if event['kind']=='query':
            idx=self.core.step(dict(event),t)
            if idx is not None and 0<=int(idx)<len(self.id_to_bytes): self.last_payload=self.id_to_bytes[int(idx)]
            return idx
        e=dict(event); e['value']=self.intern(e.pop('value_bytes')); return self.core.step(e,t)
    def state_bytes_estimate(self):
        import sys as _s
        # The same owned bytes objects are referenced by both containers; count
        # each payload once while retaining both container and ID-object costs.
        table=_s.getsizeof(self.bytes_to_id)+_s.getsizeof(self.id_to_bytes)
        table+=sum(_s.getsizeof(k)+_s.getsizeof(v) for k,v in self.bytes_to_id.items())
        return self.core.state_bytes_estimate()+table

def word(rng):
    # Arbitrary two-syllable strings; generated independently per seed, no vocabulary file.
    a=['ka','re','mi','vo','tu','sha','ne','li','zo','pa','dru','fen']
    b=['bar','vek','lin','tor','mesh','dak','sul','pim','gorn','wex','nup','chik']
    return (rng.choice(a)+rng.choice(b)).encode('ascii')

def run_seed(seed, nkeys=40, nvalues=16):
    rng=random.Random(seed); pool=[]
    while len(pool)<nvalues:
        v=word(rng)
        if v not in pool: pool.append(v)
    truth=[rng.randrange(nvalues) for _ in range(nkeys)]; owners=[1 if k<nkeys//2 else 2 for k in range(nkeys)]
    models={
      'edrn_dynamic':InternedMemory(PerFactEvidenceMemoryV11(1,nkeys,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)),
      'sgtm_dynamic':InternedMemory(SourceGatedTemporalMemoryV02(1,nkeys,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)),
      'edrn_ids':PerFactEvidenceMemoryV11(1,nkeys,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'sgtm_ids':SourceGatedTemporalMemoryV02(1,nkeys,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
    }
    events=[]
    for _ in range(6):
        for k in range(nkeys): events.append(({'kind':'observe','context':0,'subject':k,'relation':0,'value':truth[k],'value_bytes':pool[truth[k]],'source_id':owners[k],'valid_at':738156},None))
    order=list(range(nkeys));rng.shuffle(order)
    groups={g:set(order[i*8:(i+1)*8]) for i,g in enumerate(['stale','unknown_collusion','trusted_collusion','missing_stale','source_churn'])}
    for k in groups['stale']:
        old=truth[k];new=rng.choice([x for x in range(nvalues) if x!=old]);truth[k]=new
        for v,src,ts in [(new,owners[k],738256),(new,3-owners[k],738256),(old,owners[k],738156),(old,3-owners[k],738156)]:events.append(({'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'value_bytes':pool[v],'source_id':src,'valid_at':ts},None))
    for g,srcs,dated in [('unknown_collusion',(3,4),True),('trusted_collusion',(1,2),True),('missing_stale',(1,2),False),('source_churn',(5,6),True)]:
        for k in groups[g]:
            if g in ('unknown_collusion','trusted_collusion'):
                v=rng.choice([x for x in range(nvalues) if x!=truth[k]])
                for src in srcs: events.append(({'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'value_bytes':pool[v],'source_id':src,'valid_at':738656},None))
            elif g=='missing_stale':
                old=truth[k];new=rng.choice([x for x in range(nvalues) if x!=old]);truth[k]=new
                for v,src,ts in [(new,owners[k],738256),(new,3-owners[k],738256),(old,owners[k],None),(old,3-owners[k],None)]:events.append(({'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'value_bytes':pool[v],'source_id':src,'valid_at':ts},None))
            else:
                new=rng.choice([x for x in range(nvalues) if x!=truth[k]]);truth[k]=new
                for src in srcs:events.append(({'kind':'observe','context':0,'subject':k,'relation':0,'value':new,'value_bytes':pool[new],'source_id':src,'valid_at':738256},None))
    for t,(e,_) in enumerate(events):
        for m in models.values(): m.step(e,t)
    out=[]
    for name,m in models.items():
        correct=[]; copies=[]; lat=[]
        for k in range(nkeys):
            e={'kind':'query','context':0,'subject':k,'relation':0}; t0=time.perf_counter(); got=m.step(e,len(events)+k); lat.append(time.perf_counter()-t0)
            payload=(m.last_payload if isinstance(m,InternedMemory) else (pool[int(got)] if got is not None and 0<=int(got)<nvalues else None))
            correct.append(payload==pool[truth[k]])
            copies.append(payload is not None and bytes(payload)==pool[truth[k]])
        out.append({'seed':seed,'route':name,'accuracy':statistics.mean(correct),'exact_byte_copy':statistics.mean(copies),'state_bytes':m.state_bytes_estimate(),'query_us':statistics.mean(lat)*1e6,'unique_interned':len(m.id_to_bytes) if isinstance(m,InternedMemory) else None})
    return out, len(set(pool)), len(events)

def main():
    cfg=json.loads((ROOT/'experiment_configs/m03_dynamic_byte_intern_v11.json').read_text()); t0=time.perf_counter(); rows=[]; infos=[]
    for seed in cfg['seeds']:
        x,u,ne=run_seed(seed,cfg['keys'],cfg['generated_values']);rows+=x;infos.append({'seed':seed,'unique_values':u,'events':ne})
    summary={}
    for route in sorted(set(r['route'] for r in rows)):
        rr=[r for r in rows if r['route']==route]
        summary[route]={k:{'mean':statistics.mean(r[k] for r in rr),'sd':statistics.stdev(r[k] for r in rr)} for k in ('accuracy','exact_byte_copy','state_bytes','query_us')}
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','peak_process_rss_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-t0},'per_seed':rows,'seed_protocol':infos,'summary':summary,'limitations':['Symbolic event streams; no learned text parser or language model.','Arbitrary per-seed spellings are generated online; the memory sees bytes and dynamically interns them, while the matched ID control receives the same dynamic integer encoding.','Small five-seed synthetic evidence benchmark; state byte figures are Python object estimates and exclude allocator fragmentation.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']} — online byte-string interning",'',f"Five fresh seeds; {cfg['keys']} fact slots, {cfg['generated_values']} arbitrary generated spellings per seed; same event stream and temporal policy for each paired route. Strings are interned on first observation, then memory slots store dynamic IDs; query output resolves the ID through a shared bytes table.",'','| Route | Exact answer / byte copy | State bytes | Query time (μs) |','|---|---:|---:|---:|']
    for route,z in summary.items(): lines.append(f"| {route} | {z['exact_byte_copy']['mean']:.3f} ± {z['exact_byte_copy']['sd']:.3f} | {z['state_bytes']['mean']:.0f} ± {z['state_bytes']['sd']:.0f} | {z['query_us']['mean']:.2f} ± {z['query_us']['sd']:.2f} |")
    lines += ['',f"Each seed interned {infos[0]['unique_values']} unique spellings across {infos[0]['events']} observations. This measures online symbol-table storage and retrieval, not learned spelling generation. Python object byte counts are approximate; microsecond timings are noisy and CPU-specific.",'','**Decision:** assess whether shared byte interning is a viable storage representation, then test whether a byte-valued core can remove category arbitration state without losing evidence behavior. No natural-language roadmap credit.','',f"Raw: `{raw.relative_to(ROOT).as_posix()}`"]
    report=ROOT/f"experiments/milestone_03/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary},indent=2))
if __name__=='__main__': main()
