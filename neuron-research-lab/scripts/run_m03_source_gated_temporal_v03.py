"""Matched synthetic stress test for source-gated temporal memory."""
from __future__ import annotations
import json, random, statistics, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v01 import SourceGatedTemporalMemoryV01

SEEDS=[13001,13007,13033,13037,13043]
NKEYS=48; NVALUES=32

class LastWrite:
    def __init__(self): self.values=[None]*NKEYS; self.writes=0
    def step(self,e,t):
        if e['kind']=='query': return self.values[e['subject']]
        self.values[e['subject']]=e['value']; self.writes+=1
    def state_bytes_estimate(self): return sys.getsizeof(self.values)+sum(sys.getsizeof(x) for x in self.values)

def build(seed):
    rng=random.Random(seed);truth=[rng.randrange(NVALUES) for _ in range(NKEYS)]
    owner=[1 if k<NKEYS//2 else 2 for k in range(NKEYS)]
    models={'last_write':LastWrite(),
      'temporal_v12':TemporalValidityMemoryV12(1,NKEYS,1),
      'edrn_v11':PerFactEvidenceMemoryV11(1,NKEYS,1,reputation_threshold=.80,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'source_gated_temporal_v03':SourceGatedTemporalMemoryV01(1,NKEYS,1,reputation_threshold=.80,min_resolved=3,half_life_events=256,local_evidence_window=4)}
    elapsed={m:0. for m in models};step=0
    def send(k,val,src,valid_at):
        nonlocal step
        e={'kind':'observe','context':0,'subject':k,'relation':0,'value':val,'source_id':src,'valid_at':valid_at}
        for name,m in models.items():
            t0=time.perf_counter()
            if name=='last_write':m.step(e,step)
            elif name=='temporal_v12':
                te=dict(e,kind='write');m.step(te,step)
            else:m.step(e,step)
            elapsed[name]+=time.perf_counter()-t0
        step+=1
    # Establish two independently reliable sources on disjoint owned facts.
    for _ in range(6):
        for k in range(NKEYS): send(k,truth[k],owner[k],1000)
    # Fresh task partitions: valid revisions; established-source reversal with a stable correction;
    # two unknown sources colluding with a plausible newer false date; plus delayed stale corroboration.
    revkeys=set(rng.sample(range(NKEYS),12))
    remaining=[k for k in range(NKEYS) if k not in revkeys]
    shiftkeys=set(rng.sample([k for k in remaining if owner[k]==1],12))
    remaining=[k for k in remaining if k not in shiftkeys]
    collude=set(rng.sample(remaining,12))
    remaining=[k for k in remaining if k not in collude]
    delayed=set(remaining)
    revised={}
    for k in sorted(revkeys):
        new=rng.choice([v for v in range(NVALUES) if v!=truth[k]]);revised[k]=new
        send(k,new,owner[k],1100);send(k,new,3-owner[k],1100);truth[k]=new
    for k in sorted(delayed):
        old=truth[k];new=rng.choice([v for v in range(NVALUES) if v!=old])
        send(k,new,owner[k],1100);send(k,new,3-owner[k],1100);truth[k]=new
        # Two trusted sources later deliver an internally consistent but stale old claim.
        send(k,old,owner[k],1000);send(k,old,3-owner[k],1000)
    for k in sorted(shiftkeys):
        false=rng.choice([v for v in range(NVALUES) if v!=truth[k]])
        send(k,false,1,1250);send(k,truth[k],2,1100)
    for k in sorted(collude):
        false=rng.choice([v for v in range(NVALUES) if v!=truth[k]])
        send(k,false,3,1500);send(k,false,4,1500)
    # Source 1 returns to truthful reports after reversal.
    for k in sorted(shiftkeys): send(k,truth[k],1,1600);send(k,truth[k],2,1600)
    truth_rows=[]
    for name,m in models.items():
        correct=0
        for k in range(NKEYS):
            q={'kind':'query','context':0,'subject':k,'relation':0}
            t0=time.perf_counter()
            got=m.step(q,step) if name!='last_write' else m.step(q,step)
            elapsed[name]+=time.perf_counter()-t0
            correct+=got==truth[k]
        truth_rows.append({'model':name,'accuracy':correct/NKEYS,'state_bytes_estimate':m.state_bytes_estimate(),'elapsed_seconds':elapsed[name]})
    return {'seed':seed,'groups':{'honest_revisions':sorted(revkeys),'source_reversal':sorted(shiftkeys),'unknown_source_collusion':sorted(collude),'delayed_stale_corroboration':sorted(delayed)},'models':truth_rows,
      'v12_collusion_errors':sum(models['temporal_v12'].step({'kind':'query','context':0,'subject':k,'relation':0},step)!=truth[k] for k in collude),
      'hybrid_collusion_errors':sum(models['source_gated_temporal_v03'].step({'kind':'query','context':0,'subject':k,'relation':0},step)!=truth[k] for k in collude)}

def main():
    start=time.perf_counter();runs=[build(s) for s in SEEDS]
    names=['last_write','temporal_v12','edrn_v11','source_gated_temporal_v03']
    summary={}
    for name in names:
        vals=[next(x for x in r['models'] if x['model']==name) for r in runs]
        summary[name]={k:{'mean':statistics.mean(x[k] for x in vals),'sd':statistics.stdev(x[k] for x in vals)} for k in ('accuracy','state_bytes_estimate','elapsed_seconds')}
    result={'experiment_id':'M03-SOURCE-GATED-TEMPORAL-V03','date':'2026-12-12','question':'Can EDRN source corroboration prevent false future-date attacks while preserving genuine timestamped revisions?','hypothesis':'Only accept date advances when the source-gated EDRN commits the corresponding value; this should reject unknown-source collusion and trusted-source reversal while retaining honest new revisions.','protocol':{'seeds':SEEDS,'keys':NKEYS,'values':NVALUES,'warmup':'6 correct observations per key from one of two source owners, with disjoint ownership','honest_revision_keys':8,'source_reversal_keys':8,'unknown_source_collusion_keys':8,'delayed_stale_corroboration_keys':8,'false_date_year_equivalent_days':500,'stale_corroboration_age_days':100,'note':'Structured metadata; disjoint key groups; five seeds; CPU wall time measured in-process.'},'runs':runs,'summary':summary,'elapsed_seconds':time.perf_counter()-start,'limitations':['Synthetic structured facts and source IDs; no natural-language extraction or answer generation.','The hybrid architecture has a manually composed gate; this tests the stated rule, not autonomous discovery.','Small five-seed study; runtime is microbenchmark scale and subject to Python noise.']}
    raw=ROOT/'results/raw/M03-SOURCE-GATED-TEMPORAL-V03_V01.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=ROOT/'experiments/milestone_03/M03-SOURCE-GATED-TEMPORAL-V03_V01.md'
    rows='\n'.join(f"| {n} | {summary[n]['accuracy']['mean']:.3f} ± {summary[n]['accuracy']['sd']:.3f} | {summary[n]['state_bytes_estimate']['mean']:.0f} | {summary[n]['elapsed_seconds']['mean']*1000:.2f} |" for n in names)
    ce=statistics.mean(r['v12_collusion_errors']/12 for r in runs);ch=statistics.mean(r['hybrid_collusion_errors']/12 for r in runs)
    report.write_text(f'''# M03 source-gated temporal memory V01\n\n- **Question:** Can source corroboration prevent false future-date attacks while retaining genuine revisions?\n- **Hypothesis:** Accept a newer validity time only when the corresponding EDRN V1.1 value commits.\n- **Protocol:** Five seeds; 32 keys and 16 values; two trusted source owners with disjoint warm-up facts; twelve honest revisions; twelve trusted-source reversals with stable corrections; twelve unknown-source colluding false claims carrying future dates; twelve keys with a true update followed by two trusted but stale corroborations. All methods receive the same structured stream.\n\n| Model | Final accuracy, mean ± SD | Estimated state (bytes) | Stream/query time (ms) |\n|---|---:|---:|---:|\n{rows}\n\n- **Collusion slice:** TVM V1.2 made {ce:.3f} error fraction; source-gated V0.1 made {ch:.3f}.\n- **Interpretation:** See raw results by seed. This evaluates a hand-composed source gate on synthetic structured facts only.\n- **Limitations:** No natural-language parser, byte answer generation, or broad compute match; five seeds and Python microtimings.\n- **Decision:** Retain only if the hybrid improves accuracy over both component baselines without unacceptable latency/state costs; no language-model credit from this synthetic gate.\n- **Raw:** `results/raw/M03-SOURCE-GATED-TEMPORAL-V03_V01.json`\n''',encoding='utf-8')
    print(json.dumps({'summary':summary,'raw':str(raw),'report':str(report),'elapsed_seconds':result['elapsed_seconds']},indent=2))

if __name__=='__main__':main()
