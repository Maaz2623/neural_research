from __future__ import annotations
import json,math,platform,random,statistics,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from architectures.experimental.event_driven_relational_v05_provenance import ProvenanceEventDrivenRelationalNeuronV05
from architectures.experimental.event_driven_relational_v06_reputation import ReputationEventDrivenRelationalNeuronV06
from architectures.experimental.event_driven_relational_v07_two_hypothesis import TwoHypothesisRelationalNeuronV07
from architectures.experimental.edrn_source_reputation_v07_trusted_corroboration import TrustedCorroborationRelationalMemoryV07
from architectures.experimental.edrn_source_reputation_v08_compact_registry import TrustedCorroborationRelationalMemoryV08
from architectures.experimental.edrn_source_reputation_v09_outcome_gated import OutcomeGatedSourceMemoryV09
from architectures.experimental.edrn_source_reputation_v10_order_invariant import OutcomeGatedSourceMemoryV10
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11

SEEDS=[9961,9967,9973,9977,9979];SHIFT_STAGES=[3,5];STAGES=6;KEYS=32;VALUES=12;CORRUPT_RATE=.25
MODELS=['last_write','brn_v06_fixed','edrn_v04_hard','edrn_v05_provenance','edrn_v06_reputation','edrn_v07_blind','edrn_v07_gate','edrn_v08_gate','edrn_v09_outcome_gate','edrn_v10_order_invariant','edrn_v11_per_fact']

def make_models():
    return {'last_write':LastWriteRelationalMemory(),
      'brn_v06_fixed':BayesianRelationalNeuronV06(1,KEYS,1,VALUES,.70,.20,.10),
      'edrn_v04_hard':EventDrivenRelationalNeuronV04(1,KEYS,1,2,512),
      'edrn_v05_provenance':ProvenanceEventDrivenRelationalNeuronV05(1,KEYS,1,512,False),
      'edrn_v06_reputation':ReputationEventDrivenRelationalNeuronV06(1,KEYS,1,512,.80,3,256),
      'edrn_v07_blind':TwoHypothesisRelationalNeuronV07(1,KEYS,1,VALUES,.25,.075,.95,.02,.95,512),
      'edrn_v07_gate':TrustedCorroborationRelationalMemoryV07(1,KEYS,1,512,.80,3,256),
      'edrn_v08_gate':TrustedCorroborationRelationalMemoryV08(1,KEYS,1,512,.80,3,256),
      'edrn_v09_outcome_gate':OutcomeGatedSourceMemoryV09(1,KEYS,1,512,.80,3,256),
      'edrn_v10_order_invariant':OutcomeGatedSourceMemoryV10(1,KEYS,1,512,.80,3,256),
      'edrn_v11_per_fact':PerFactEvidenceMemoryV11(1,KEYS,1,reputation_threshold=.80,min_resolved=3,half_life_events=256,local_evidence_window=4)}

def predict(name,m,key):
    q={'kind':'query','context':0,'subject':key,'relation':0}
    if name=='last_write':return m.query(q)
    if name in ('brn_v06_fixed',):return [float(x) for x in m.beliefs[m._index(q)]]
    if name=='edrn_v07_blind':return m.distribution(q)
    return m.step(q,0)

def score(p,target):
    if isinstance(p,list):probs=p
    else:
        probs=[0.]*VALUES
        if p is not None:probs[int(p)]=1.
    pred=max(range(VALUES),key=probs.__getitem__);correct=int(pred==target)
    return {'accuracy':correct,'brier':sum((float(x)-float(i==target))**2 for i,x in enumerate(probs)),
            'nll':-math.log(max(1e-12,float(probs[target]))),'confidence':max(probs),'correct':correct}

def make_data(seed):
    rng=random.Random(seed*7193);truth=[rng.randrange(VALUES) for _ in range(KEYS)]
    # Give each source stable ownership of half the facts before the shift.
    owner={k:(1 if k<KEYS//2 else 2) for k in range(KEYS)}
    badkeys=set(rng.sample(range(KEYS),round(KEYS*CORRUPT_RATE)))
    badvalues={k:rng.choice([v for v in range(VALUES) if v!=truth[k]]) for k in badkeys}
    return truth,owner,badkeys,badvalues

def aggregate(rows):
    ece=0.;n=len(rows)
    for b in range(10):
        lo=b/10;hi=(b+1)/10;g=[r for r in rows if lo<=r['confidence']<(hi if b<9 else 1.000001)]
        if g:ece+=len(g)/n*abs(statistics.mean(r['confidence'] for r in g)-statistics.mean(r['correct'] for r in g))
    return {'accuracy':statistics.mean(r['accuracy'] for r in rows),'brier':statistics.mean(r['brier'] for r in rows),'nll':statistics.mean(r['nll'] for r in rows),'ece':ece,'n':n}

def run():
    all_rows=[];metadata=[]
    for shift in SHIFT_STAGES:
        for seed in SEEDS:
            truth,owner,badkeys,badvalues=make_data(seed);models=make_models();times={n:0. for n in MODELS};records=[];step=0
            # Initial assignments, followed by ordinary evidence to establish
            # both sources as reliable on their stable-owned slots.
            initial=[{'key':k,'value':truth[k],'source_id':owner[k],'phase':'initial'} for k in range(KEYS)]
            for stage in range(1,STAGES+1):
                for k in range(KEYS):
                    # Source 1 is observed first. After the reversal point it
                    # repeatedly reports the same false value on 25% of keys.
                    v1=badvalues[k] if stage>=shift and k in badkeys else truth[k]
                    initial.append({'key':k,'value':v1,'source_id':1,'phase':'source1_after_shift' if stage>=shift and k in badkeys else 'source1'})
                    initial.append({'key':k,'value':truth[k],'source_id':2,'phase':'source2_correction' if stage>=shift and k in badkeys else 'source2'})
            random.Random(seed*104729+shift*7919).shuffle(initial[:KEYS])
            # Initial map is written first; then paired reports are processed
            # in fixed source order per key so transient errors are measurable.
            initial_events=initial[:KEYS];stream=initial[KEYS:]
            for item in initial_events+stream:
                e={'kind':'observe','context':0,'subject':item['key'],'relation':0,'value':item['value'],'source_id':item['source_id']}
                for name,m in models.items():
                    t=time.perf_counter()
                    if name=='last_write':m.observe(e)
                    else:m.step(e,step)
                    times[name]+=time.perf_counter()-t
                step+=1
                # Score the just-updated fact immediately to expose within-pair
                # false commits, then the source-2 event measures recovery.
                k=item['key'];truth_k=truth[k]
                if item['phase']!='initial':
                    for name,m in models.items():
                        t=time.perf_counter();p=predict(name,m,k);times[name]+=time.perf_counter()-t
                        records.append({'seed':seed,'shift_stage':shift,'stage':(step-KEYS-1)//(2*KEYS)+1,
                           'model':name,'key':k,'phase':item['phase'],**score(p,truth_k)})
            for r in records:all_rows.append(r)
            reputation={}
            for name in ('edrn_v06_reputation','edrn_v07_gate','edrn_v08_gate','edrn_v09_outcome_gate'):
                m=models[name];reputation[name]={str(src):m.source_score(src,step) for src in (1,2)}
            metadata.append({'seed':seed,'shift_stage':shift,'corrupted_keys':sorted(badkeys),'state_bytes':{n:m.state_bytes_estimate() for n,m in models.items()},'elapsed_seconds':times,'source_reputation':reputation})
    summary={}
    for shift in SHIFT_STAGES:
        summary[str(shift)]={}
        for name in MODELS:
            summary[str(shift)][name]={}
            for phase in ('source1_after_shift','source2_correction','source1','source2'):
                per=[]
                for seed in SEEDS:
                    rr=[r for r in all_rows if r['shift_stage']==shift and r['seed']==seed and r['model']==name and r['phase']==phase]
                    if rr:per.append(aggregate(rr))
                if per:summary[str(shift)][name][phase]={key:{'mean':statistics.mean(x[key] for x in per),'sd':statistics.stdev(x[key] for x in per),'per_seed':[x[key] for x in per]} for key in ('accuracy','brier','nll','ece')}
            states=[m['state_bytes'][name] for m in metadata if m['shift_stage']==shift];elapsed=[m['elapsed_seconds'][name] for m in metadata if m['shift_stage']==shift]
            summary[str(shift)][name]['state_bytes_mean']=statistics.mean(states);summary[str(shift)][name]['elapsed_seconds_mean']=statistics.mean(elapsed)
    out={'experiment_id':'M03-SOURCE-RELIABILITY-REVERSAL-V04','date':'2026-12-12','config':{'seeds':SEEDS,'shift_stages':SHIFT_STAGES,'stages':STAGES,'keys':KEYS,'values':VALUES,'corrupt_fraction':CORRUPT_RATE,'models':MODELS,'source_policy':'Sources 1 and 2 each own half the initial facts and receive three pre-shift stages of ordinary correct reports. After the shift, source 1 sends a persistent wrong value for 25% of facts; source 2 always reports truth immediately afterward. Models see source IDs but no labels or reversal stage.'},'research_question':'Can the compact trusted-source gate revise source reliability after a historically reliable source begins reporting false values, and how long does recovery take?','hypothesis':'The compact gate may over-trust the formerly reliable source and commit transient errors; independent source 2 confirmations should restore correct values, while provenance-only memory should avoid committing uncorroborated false reports.','design':'Two reversal timings (stage 3 or 5), five fresh seeds, 32 facts, two source reports per key per stage. Measure the forecast after source 1 and again after source 2 to quantify transient errors and recovery; also retain stage/final records.','environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'torch_threads':torch.get_num_threads()},'metadata':metadata,'runs':all_rows,'summary':summary,'notes':['Source 1 and source 2 each initially own half of stable facts. Only the currently assigned stable source accumulates positive reputation in V0.8.','Reversal-stage source-1 reports are false on a persistent random 25% subset; the source-2 report immediately afterward is always correct.','The source order is controlled to expose post-source-1 error and post-source-2 recovery. It is not randomized.','All methods receive identical values and source IDs; source-blind models ignore IDs.','Late reversal makes source history longer; earlier reversal tests shorter trust buildup.']}
    raw=ROOT/'results/raw'/f"{out['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    table=[]
    for shift in SHIFT_STAGES:
        for name in MODELS:
            x=summary[str(shift)][name];a=x.get('source1_after_shift',{});b=x.get('source2_correction',{})
            table.append(f"| {shift} | {name} | {a.get('accuracy',{}).get('mean',float('nan')):.3f} | {b.get('accuracy',{}).get('mean',float('nan')):.3f} | {a.get('brier',{}).get('mean',float('nan')):.3f} | {x['state_bytes_mean']:.0f} | {x['elapsed_seconds_mean']:.4f} |")
    report=ROOT/'experiments/milestone_03'/f"{out['experiment_id']}_V01.md"
    report.write_text(f"""# {out['experiment_id']} — source reliability reversal\n\n- **Question:** Can source reputation adapt after a trusted source becomes unreliable?\n- **Design:** Five fresh seeds, reversal at stage 3 or 5, 32 facts, six stages. Sources 1 and 2 each own half the initial facts and receive three pre-shift stages of correct reports. After reversal, source 1 reports a persistent false value for 25% of facts; source 2 immediately reports truth. Forecasts are measured after each report to expose transient commits and recovery.\n- **Methods:** Last-write, fixed-rate BRN, EDRN V0.4/V0.5/V0.6/V0.7 blind/V0.7 gate/V0.8 compact gate. Source IDs are visible; noise/reversal labels are not.\n- **Metrics:** Accuracy after the source-1 report and after the source-2 correction; Brier, NLL, ECE, state and total update/query time. Means ± sample SD across five seeds.\n- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU, 2 threads.\n\n## Results\n\n| Shift stage | Model | Accuracy after source 1 | Accuracy after source 2 | Brier after source 1 | State bytes | Seconds/stream |\n|---:|---|---:|---:|---:|---:|---:|\n{chr(10).join(table)}\n\nPer-seed and per-event observations: `{raw.relative_to(ROOT).as_posix()}`.\n\n## Limits\n\nThis is a source-turnover stress test with explicit source IDs, a persistent known false subset, and fixed source ordering. It measures immediate trust failure and recovery on a synthetic key-value task; it does not show that source identity is inferable from natural text.\n\n## Reproduction\n\nRun `python scripts/run_m03_source_reliability_reversal_v04.py`.\n""",encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':{str(sh):{m:{'after_source1':summary[str(sh)][m].get('source1_after_shift',{}).get('accuracy'),'after_source2':summary[str(sh)][m].get('source2_correction',{}).get('accuracy'),'state':summary[str(sh)][m]['state_bytes_mean'],'seconds':summary[str(sh)][m]['elapsed_seconds_mean']} for m in MODELS} for sh in SHIFT_STAGES}},indent=2))

if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1);run()
