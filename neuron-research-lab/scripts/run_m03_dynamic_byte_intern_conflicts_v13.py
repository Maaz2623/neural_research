"""Stress online byte interning as value cardinality rises and facts are revised."""
from __future__ import annotations
import json,random,statistics,sys,time,platform,string
from datetime import datetime
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from run_m03_dynamic_byte_intern_v11 import InternedMemory
from run_m03_dynamic_byte_intern_scaling_v12 import PerSlotMemory
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

def random_bytes(rng): return ''.join(rng.choice(string.ascii_lowercase) for _ in range(12)).encode('ascii')

def run(seed,nkeys,ninitial):
    rng=random.Random(seed*1009+ninitial); pool=[]
    while len(pool)<ninitial+nkeys//4:
        v=random_bytes(rng)
        if v not in pool:pool.append(v)
    # Ensure each of the ninitial symbols is observed; high-cardinality condition
    # has one distinct initial symbol per slot.
    initial_ids=[k % ninitial for k in range(nkeys)]
    truth=initial_ids.copy();owners=[1 if k<nkeys//2 else 2 for k in range(nkeys)]
    routes={}
    for policy,cls in [('edrn',PerFactEvidenceMemoryV11),('sgtm',SourceGatedTemporalMemoryV02)]:
        kw=dict(reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)
        routes[policy+'_intern']=InternedMemory(cls(1,nkeys,1,**kw))
        routes[policy+'_perslot']=PerSlotMemory(cls(1,nkeys,1,**kw))
    events=[]
    for _ in range(6):
        order=list(range(nkeys));rng.shuffle(order)
        for k in order:
            v=initial_ids[k];events.append({'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'value_bytes':pool[v],'source_id':owners[k],'valid_at':738156})
    revised=set(rng.sample(range(nkeys),nkeys//4))
    expected=truth.copy()
    for k in sorted(revised):
        new=ninitial+(k % (nkeys//4));old=truth[k];expected[k]=new
        for v,src,stamp in [(new,owners[k],738256),(new,3-owners[k],738256),(old,owners[k],738156),(old,3-owners[k],738156)]:
            events.append({'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'value_bytes':pool[v],'source_id':src,'valid_at':stamp})
    t0=time.perf_counter()
    for t,e in enumerate(events):
        for m in routes.values():m.step(e,t)
    metrics=[]
    for name,m in routes.items():
        rows=[];lat=[]
        for k in range(nkeys):
            st=time.perf_counter();m.step({'kind':'query','context':0,'subject':k,'relation':0},len(events)+k);lat.append(time.perf_counter()-st)
            got=m.last_payload;ok=got==pool[expected[k]]
            rows.append({'correct':ok,'revision':k in revised,'retrieved':got})
        metrics.append({'seed':seed,'initial_unique':ninitial,'observed_unique':len(m.bytes_to_id),'slots':nkeys,'route':name,'accuracy':statistics.mean(r['correct'] for r in rows),'revision_accuracy':statistics.mean(r['correct'] for r in rows if r['revision']),'stable_accuracy':statistics.mean(r['correct'] for r in rows if not r['revision']),'state_bytes':m.state_bytes_estimate(),'query_us':statistics.mean(lat)*1e6,'payloads':len(m.bytes_to_id)})
    return metrics,time.perf_counter()-t0

def main():
    cfg=json.loads((ROOT/'experiment_configs/m03_dynamic_byte_intern_conflicts_v13.json').read_text());t0=time.perf_counter();rows=[]
    for ninitial in cfg['initial_unique_counts']:
        for seed in cfg['seeds']: rows.extend(run(seed,cfg['keys'],ninitial)[0])
    summary={}
    for n in cfg['initial_unique_counts']:
        summary[str(n)]={}
        for route in sorted({r['route'] for r in rows}):
            xs=[r for r in rows if r['initial_unique']==n and r['route']==route]
            summary[str(n)][route]={k:{'mean':statistics.mean(r[k] for r in xs),'sd':statistics.stdev(r[k] for r in xs)} for k in ('accuracy','revision_accuracy','stable_accuracy','state_bytes','query_us')}
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','peak_process_rss_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-t0},'per_seed':rows,'summary':summary,'limitations':['Synthetic symbolic stream with trusted-source and explicit validity timestamps; no text parsing or language generation.','Revision schedule tests a valid new value followed by stale old reports; it does not cover arbitrary adversarial source collusion.','Python state estimates exclude allocator fragmentation; timing is noisy.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']} — cardinality and stale-conflict stress",'',f"Five seeds per point; {cfg['keys']} slots; 25% receive a two-source newer revision followed by two stale reports. Initial unique strings vary from shared to one per slot. All routes receive identical events. Shared interning keeps one reverse spelling table; per-slot readout uses the input symbol map and its own committed slot payload, without an unnecessary reverse table.",'','| Initial unique values | Route | Overall exact | Revised slots | Stable slots | State bytes |','|---:|---|---:|---:|---:|---:|']
    for n,z in summary.items():
        for route,a in z.items():
            f=lambda k:f"{a[k]['mean']:.3f} ± {a[k]['sd']:.3f}"
            lines.append(f"| {n} | {route} | {f('accuracy')} | {f('revision_accuracy')} | {f('stable_accuracy')} | {a['state_bytes']['mean']:.0f} ± {a['state_bytes']['sd']:.0f} |")
    lines += ['', '**Interpretation rule:** a storage win must preserve exact output against the paired route at the same cardinality; memory-policy accuracy is reported separately. This is not a language-model result.','',f"Raw: `{raw.relative_to(ROOT).as_posix()}`"]
    report=ROOT/f"experiments/milestone_03/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary},indent=2))
if __name__=='__main__':main()
