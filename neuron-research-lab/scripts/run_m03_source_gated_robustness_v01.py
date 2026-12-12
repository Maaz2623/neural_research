"""Falsify SGTM under timestamp loss, trusted collusion, and source-ID churn."""
from __future__ import annotations
import json,random,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

SEEDS=[14009,14011,14029,14033,14051];NKEYS=40;NVALUES=24

class LastWrite:
    def __init__(self): self.x=[None]*NKEYS;self.writes=0
    def step(self,e,t):
        if e['kind']=='query':return self.x[e['subject']]
        self.x[e['subject']]=e['value'];self.writes+=1
    def state_bytes_estimate(self):return sys.getsizeof(self.x)+sum(sys.getsizeof(x) for x in self.x)

def trial(seed):
    rng=random.Random(seed);truth=[rng.randrange(NVALUES) for _ in range(NKEYS)]
    owner=[1 if k<NKEYS//2 else 2 for k in range(NKEYS)]
    models={'last_write':LastWrite(),'temporal_v12_skip_missing':TemporalValidityMemoryV12(1,NKEYS,1),
      'edrn_v11':PerFactEvidenceMemoryV11(1,NKEYS,1,reputation_threshold=.80,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'sgtm_v02_missing_fallback':SourceGatedTemporalMemoryV02(1,NKEYS,1,reputation_threshold=.80,min_resolved=3,half_life_events=256,local_evidence_window=4)}
    elapsed={n:0. for n in models};step=0
    def send(k,v,src,t):
        nonlocal step
        e={'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'source_id':src,'valid_at':t}
        for name,m in models.items():
            if name=='temporal_v12_skip_missing' and t is None:continue
            t0=time.perf_counter()
            if name=='temporal_v12_skip_missing':m.step(dict(e,kind='write'),step)
            else:m.step(e,step)
            elapsed[name]+=time.perf_counter()-t0
        step+=1
    for _ in range(6):
        for k in range(NKEYS):send(k,truth[k],owner[k],1000)
    keys=list(range(NKEYS));rng.shuffle(keys)
    groups={name:set(keys[i*8:(i+1)*8]) for i,name in enumerate(['stale_trusted_pair','untrusted_future_collusion','trusted_future_collusion','missing_time_stale_pair','new_source_churn'])}
    # A: genuine newer fact followed by two trusted, delayed old claims.
    for k in sorted(groups['stale_trusted_pair']):
        old=truth[k];new=rng.choice([v for v in range(NVALUES) if v!=old]);truth[k]=new
        send(k,new,owner[k],1100);send(k,new,3-owner[k],1100)
        send(k,old,owner[k],1000);send(k,old,3-owner[k],1000)
    # B: unknown sources collude on a false but well-formed future timestamp.
    for k in sorted(groups['untrusted_future_collusion']):
        bad=rng.choice([v for v in range(NVALUES) if v!=truth[k]])
        send(k,bad,3,1500);send(k,bad,4,1500)
    # C: two already trusted sources collude. Reputation history cannot foresee this joint turn.
    for k in sorted(groups['trusted_future_collusion']):
        bad=rng.choice([v for v in range(NVALUES) if v!=truth[k]])
        send(k,bad,owner[k],1500);send(k,bad,3-owner[k],1500)
    # D: validity metadata is absent on delayed old reports; V0.2 falls back to EDRN.
    for k in sorted(groups['missing_time_stale_pair']):
        old=truth[k];new=rng.choice([v for v in range(NVALUES) if v!=old]);truth[k]=new
        send(k,new,owner[k],1100);send(k,new,3-owner[k],1100)
        send(k,old,owner[k],None);send(k,old,3-owner[k],None)
    # E: incumbent sources disappear; two new IDs alone report a legitimate update.
    for k in sorted(groups['new_source_churn']):
        new=rng.choice([v for v in range(NVALUES) if v!=truth[k]]);truth[k]=new
        send(k,new,5,1100);send(k,new,6,1100)
    rows=[]
    for name,m in models.items():
        per={}
        for gn,gkeys in groups.items():
            ok=0
            for k in gkeys:
                q={'kind':'query','context':0,'subject':k,'relation':0}
                got=m.step(q,step)
                ok+=got==truth[k]
            # V1.2 has no missing-time event representation; this score uses its documented fail-closed adapter.
            per[gn]=ok/len(gkeys)
        scope=[k for gname,gkeys in groups.items() if not(name=='temporal_v12_skip_missing' and gname=='missing_time_stale_pair') for k in gkeys]
        correct=sum(m.step({'kind':'query','context':0,'subject':k,'relation':0},step)==truth[k] for k in scope)
        rows.append({'model':name,'accuracy_on_supported_scope':correct/len(scope),'supported_keys':len(scope),'by_slice':per,
          'state_bytes_estimate':m.state_bytes_estimate(),'elapsed_seconds':elapsed[name]})
    return {'seed':seed,'groups':{k:sorted(v) for k,v in groups.items()},'models':rows}

def main():
    start=time.perf_counter();runs=[trial(s) for s in SEEDS];names=list(runs[0]['models'][i]['model'] for i in range(4))
    summary={}
    for n in names:
        rs=[next(x for x in r['models'] if x['model']==n) for r in runs]
        summary[n]={'accuracy_on_supported_scope':{'mean':statistics.mean(x['accuracy_on_supported_scope'] for x in rs),'sd':statistics.stdev(x['accuracy_on_supported_scope'] for x in rs)},
          'by_slice':{g:{'mean':statistics.mean(x['by_slice'][g] for x in rs),'sd':statistics.stdev(x['by_slice'][g] for x in rs)} for g in rs[0]['by_slice']},
          'state_bytes_estimate':statistics.mean(x['state_bytes_estimate'] for x in rs),'elapsed_seconds':statistics.mean(x['elapsed_seconds'] for x in rs)}
    result={'experiment_id':'M03-SOURCE-GATED-ROBUSTNESS-V01','date':'2026-12-12','question':'Where does SGTM fail under trusted collusion, missing dates, and source churn?','seeds':SEEDS,'protocol':{'keys':NKEYS,'values':NVALUES,'slice_size':8,'warmup_repeats':6,'slices':list(runs[0]['groups']),'timestamp_missing_policy':'SGTM V0.2 falls back to EDRN V1.1; V1.2 comparison skips date-less events and is scored on its supported scope only.'},'runs':runs,'summary':summary,'elapsed_seconds':time.perf_counter()-start,'limitations':['Synthetic structured events with oracle source IDs and explicit dates.','V1.2 uses fail-closed skip for missing timestamps; its aggregate denominator excludes the missing-time slice.','No text parser or byte-answer generation.']}
    raw=ROOT/'results/raw/M03-SOURCE-GATED-ROBUSTNESS-V01_V01.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=ROOT/'experiments/milestone_03/M03-SOURCE-GATED-ROBUSTNESS-V01_V01.md'
    lines=['# M03 source-gated temporal robustness V01','','| Model | Supported-scope accuracy mean ± SD | State (B) | Time (ms) |','|---|---:|---:|---:|']
    for n in names:
        z=summary[n];lines.append(f"| {n} | {z['accuracy_on_supported_scope']['mean']:.3f} ± {z['accuracy_on_supported_scope']['sd']:.3f} | {z['state_bytes_estimate']:.0f} | {z['elapsed_seconds']*1000:.3f} |")
    lines += ['','## Slice accuracy','', '| Model | stale trusted pair | unknown collusion | trusted collusion | missing-time stale pair | new-source churn |','|---|---:|---:|---:|---:|---:|']
    for n in names:
        z=summary[n]['by_slice'];lines.append(f"| {n} | {z['stale_trusted_pair']['mean']:.2f} | {z['untrusted_future_collusion']['mean']:.2f} | {z['trusted_future_collusion']['mean']:.2f} | {z['missing_time_stale_pair']['mean']:.2f} | {z['new_source_churn']['mean']:.2f} |")
    lines += ['', '- **Interpretation:** This is a boundary test of the synthetic composite. Trusted collusion and missing dates should expose irreducible or fallback weaknesses; new source IDs test whether trust can transfer. Timestamp-only missing-date aggregate excludes its unsupported slice.', '- **Limitations:** Explicit structured metadata, five seeds, no natural-text answer evaluation.', '- **Raw results:** `results/raw/M03-SOURCE-GATED-ROBUSTNESS-V01_V01.json`','']
    report.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'summary':summary,'raw':str(raw),'report':str(report)},indent=2))

if __name__=='__main__':main()
