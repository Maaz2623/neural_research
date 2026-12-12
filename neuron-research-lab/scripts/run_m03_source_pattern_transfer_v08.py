from __future__ import annotations
import json,math,platform,random,statistics,sys,time,subprocess
from datetime import datetime
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from architectures.experimental.event_driven_relational_v05_provenance import ProvenanceEventDrivenRelationalNeuronV05
from architectures.experimental.event_driven_relational_v06_reputation import ReputationEventDrivenRelationalNeuronV06
from architectures.experimental.event_driven_relational_v07_two_hypothesis import TwoHypothesisRelationalNeuronV07
from architectures.experimental.edrn_source_reputation_v08_compact_registry import TrustedCorroborationRelationalMemoryV08
from architectures.experimental.edrn_source_reputation_v09_outcome_gated import OutcomeGatedSourceMemoryV09
from architectures.experimental.edrn_source_reputation_v10_order_invariant import OutcomeGatedSourceMemoryV10
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
SEEDS=[9923,9929,9931,9941,9949]
SCENARIOS=[{'name':'low_change_independent_noise','revision_fraction':.10,'noise_mode':'independent'},{'name':'base_change_independent_noise','revision_fraction':.25,'noise_mode':'independent'},{'name':'high_change_independent_noise','revision_fraction':.40,'noise_mode':'independent'},{'name':'base_change_recurring_noise','revision_fraction':.25,'noise_mode':'recurring_same_value'},{'name':'base_change_two_source_collusion','revision_fraction':.25,'noise_mode':'two_source_collusion'}]
MODELS=['last_write','edrn_v04_hard','brn_v06_oracle','edrn_v05_provenance','edrn_v06_reputation','edrn_v07_blind','edrn_v08_compact_gate','edrn_v09_outcome_gate','edrn_v10_order_invariant','edrn_v11_per_fact']
TASKS=6;KEYS=32;VALUES=12;NOISE_RATE=.10

def make_tasks(seed,revision_fraction,noise_mode):
    rng=random.Random(seed*7907);initial=[rng.randrange(VALUES) for _ in range(KEYS)];truth=list(initial);trajectory=[];ever=set()
    for _ in range(1,TASKS):
        revised=set(rng.sample(range(KEYS),round(KEYS*revision_fraction)))
        for k in revised:truth[k]=rng.choice([v for v in range(VALUES) if v!=truth[k]])
        ever.update(revised);trajectory.append((list(truth),revised))
    rp=random.Random(seed*131071);eligible=sorted(set(range(KEYS))-ever);persistent=set(rp.sample(eligible,min(round(KEYS*NOISE_RATE),len(eligible))))
    persistent_values={k:rp.choice([v for v in range(VALUES) if v!=initial[k]]) for k in persistent}
    tasks=[{'observations':[{'key':k,'value':initial[k],'source_id':1,'kind':'initial'} for k in range(KEYS)],'truth':list(initial),'revised':set()}]
    for stage,(truth_now,revised) in enumerate(trajectory,1):
        stable=[k for k in range(KEYS) if k not in revised];bad=set()
        if noise_mode=='independent':
            rn=random.Random(seed*104729+stage*1009);bad=set(rn.sample(stable,round(len(stable)*NOISE_RATE)))
        observations=[]
        for k in range(KEYS):
            if k in revised:
                val=truth_now[k];src=100000+stage*KEYS+k;kind='revision'
                observations.append({'key':k,'value':val,'source_id':src,'kind':kind})
                observations.append({'key':k,'value':val,'source_id':1,'kind':'independent_revision_confirmation'})
                continue
            elif noise_mode in ('recurring_same_value','two_source_collusion') and k in persistent:
                val=persistent_values[k];src=2 if noise_mode=='recurring_same_value' else 2+(stage%2);kind='recurring_noise' if noise_mode=='recurring_same_value' else 'colluding_noise'
            elif k in bad:
                rn=random.Random(seed*524287+stage*65537+k*97);val=rn.choice([v for v in range(VALUES) if v!=truth_now[k]])
                src=1000000+stage*KEYS+k;kind='one_off_noise'
            else:val=truth_now[k];src=1;kind='ordinary_repeat'
            observations.append({'key':k,'value':val,'source_id':src,'kind':kind})
        random.Random(seed*524287+stage*65537).shuffle(observations)
        tasks.append({'observations':observations,'truth':truth_now,'revised':revised})
    return tasks,persistent

def models(rev,noise):
    return {'last_write':LastWriteRelationalMemory(),'edrn_v04_hard':EventDrivenRelationalNeuronV04(1,KEYS,1,2,512),
      'brn_v06_oracle':BayesianRelationalNeuronV06(1,KEYS,1,VALUES,1.-rev-noise,rev,noise),
      'edrn_v05_provenance':ProvenanceEventDrivenRelationalNeuronV05(1,KEYS,1,512,False),
      'edrn_v06_reputation':ReputationEventDrivenRelationalNeuronV06(1,KEYS,1,512,.80,3,256),
      'edrn_v07_blind':TwoHypothesisRelationalNeuronV07(1,KEYS,1,VALUES,.25,.075,.95,.02,.95,512),
      'edrn_v08_compact_gate':TrustedCorroborationRelationalMemoryV08(1,KEYS,1,512,.80,3,256),
      'edrn_v09_outcome_gate':OutcomeGatedSourceMemoryV09(1,KEYS,1,512,.80,3,256),
      'edrn_v10_order_invariant':OutcomeGatedSourceMemoryV10(1,KEYS,1,512,.80,3,256),
      'edrn_v11_per_fact':PerFactEvidenceMemoryV11(1,KEYS,1,reputation_threshold=.80,min_resolved=3,half_life_events=256,local_evidence_window=4)}

def predict(name,m,q):
    if name=='last_write':return m.query(q)
    if name in ('edrn_v04_hard','edrn_v05_provenance','edrn_v06_reputation','edrn_v08_compact_gate','edrn_v09_outcome_gate','edrn_v10_order_invariant','edrn_v11_per_fact'):return m.step(q,0)
    if name=='brn_v06_oracle':
        row=m.beliefs[m._index(q)];return [float(x) for x in row]
    return m.distribution(q)

def evaluate(p,target):
    if isinstance(p,list):probs=p
    else:
        probs=[0.]*VALUES
        if p is not None:probs[int(p)]=1.
    pred=max(range(VALUES),key=probs.__getitem__);ok=int(pred==target)
    return {'correct':ok,'brier':sum((float(x)-float(i==target))**2 for i,x in enumerate(probs)),'nll':-math.log(max(1e-12,float(probs[target]))),'confidence':max(probs)}

def summarize(rows):
    ece=0.;n=len(rows)
    for b in range(10):
        lo=b/10;hi=(b+1)/10;g=[x for x in rows if lo<=x['confidence']<(hi if b<9 else 1.000001)]
        if g:ece+=len(g)/n*abs(statistics.mean(x['confidence'] for x in g)-statistics.mean(x['correct'] for x in g))
    return {'accuracy':statistics.mean(x['correct'] for x in rows),'brier':statistics.mean(x['brier'] for x in rows),'nll':statistics.mean(x['nll'] for x in rows),'ece':ece}

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);runs=[];meta=[]
    for sc in SCENARIOS:
        rev=sc['revision_fraction'];noise=(1-rev)*NOISE_RATE
        for seed in SEEDS:
            tasks,persistent=make_tasks(seed,rev,sc['noise_mode']);mm=models(rev,noise);elapsed={n:0. for n in MODELS};seedrows=[];step=0
            for ti,task in enumerate(tasks):
                for item in task['observations']:
                    e={'kind':'observe','context':0,'subject':item['key'],'relation':0,'value':item['value'],'source_id':item['source_id']}
                    for name,m in mm.items():
                        t=time.perf_counter()
                        if name=='last_write':m.observe(e)
                        else:m.step(e,step)
                        elapsed[name]+=time.perf_counter()-t
                    step+=1
                for k,target in enumerate(task['truth']):
                    q={'kind':'query','context':0,'subject':k,'relation':0}
                    for name,m in mm.items():
                        t=time.perf_counter();p=predict(name,m,q);elapsed[name]+=time.perf_counter()-t
                        seedrows.append({'seed':seed,'scenario':sc['name'],'task':ti+1,'model':name,'key':k,'subset':'revised' if k in task['revised'] else 'stable',**evaluate(p,target)})
            states={n:m.state_bytes_estimate() for n,m in mm.items()}
            rep={str(src):mm['edrn_v06_reputation'].source_score(src,step) for src in (1,2)}
            gate=mm['edrn_v08_compact_gate'];gate_rep={str(src):gate.source_score(src,step) for src in (1,2,3)}
            meta.append({'seed':seed,'scenario':sc['name'],'state_bytes':states,'elapsed_seconds':elapsed,'observations':step,'persistent_noise_keys':sorted(persistent),'source_reputation':rep,'trusted_gate_reputation':gate_rep,'trusted_gate_counts':{'commits':gate.trusted_commits,'untrusted_corroborations':gate.untrusted_corroborations,'rejections':gate.rejections}})
            runs.extend(seedrows)
    summary={}
    for sc in SCENARIOS:
        summary[sc['name']]={}
        for name in MODELS:
            summary[sc['name']][name]={}
            for subset in ('all','stable','revised'):
                per={}
                for seed in SEEDS:
                    rr=[r for r in runs if r['scenario']==sc['name'] and r['model']==name and r['seed']==seed and r['task']>=4 and (subset=='all' or r['subset']==subset)]
                    if rr:per[seed]=summarize(rr)
                summary[sc['name']][name][subset]={k:{'mean':statistics.mean(per[x][k] for x in SEEDS),'sd':statistics.stdev(per[x][k] for x in SEEDS),'per_seed':[per[x][k] for x in SEEDS]} for k in ('accuracy','brier','nll','ece')}
            ss=[x['state_bytes'][name] for x in meta if x['scenario']==sc['name']];tt=[x['elapsed_seconds'][name] for x in meta if x['scenario']==sc['name']]
            summary[sc['name']][name]['state_bytes_mean']=statistics.mean(ss);summary[sc['name']][name]['elapsed_seconds_mean']=statistics.mean(tt)
    out={'experiment_id':'M03-SOURCE-PATTERN-TRANSFER-V08','date':'2026-12-12','config':{'seeds':SEEDS,'tasks':TASKS,'keys':KEYS,'values':VALUES,'noise_rate':NOISE_RATE,'scenarios':SCENARIOS,'models':MODELS,'source_policy':{'initial_and_ordinary_repeat':1,'collusion':'sources 2 and 3 alternate on the same false value','trusted_gate':'corroboration is accepted only from sources with >=3 resolved events and reputation >=.80','true_revision':'two independent source IDs per change: unique source plus source 1','one_off_noise':'unique source per key-stage','recurring_noise':2,'colluding_noise':'sources 2 and 3 alternate on the same false value'},'late_tasks':[4,5,6]},'research_question':'Does gating corroboration on established source reliability with compact source storage block the two-source collusion failure without losing confirmed revisions?','hypothesis':'A compact trusted-source gate should reject colluding unknown identities while preserving changes corroborated by the established source.','design':'Full-coverage streams: one report per key per stage except true revisions, which get two matching reports from different sources. Ordinary/stable reports come from source 1; the first true-change report and one-off noise event has a fresh source ID; recurring false reports use one persistent source ID. Source IDs are input metadata; no explicit trusted flag or noise labels are provided to models. All systems receive identical records.','environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'torch_threads':torch.get_num_threads()},'seed_metadata':meta,'runs':runs,'summary':summary,'notes':['V0.5/V0.6 receive source IDs; other methods ignore them.','True revisions have two matching sources in the same stage. Collusion uses two persistent identities alternating on one false value. This is a source-cue benchmark, not text parsing.','A single repeated false source is distinct from a two-source collusion pattern; the source IDs are explicit metadata, not inferred.','Late metrics average tasks 4–6 within seed, then report mean and sample SD over five seeds.']}
    raw=ROOT/'results/raw'/f"{out['experiment_id']}_V01.json"
    if raw.exists():raw=ROOT/'results/raw'/f"{out['experiment_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[]
    for sc in SCENARIOS:
        for name in MODELS:
            x=summary[sc['name']][name];a=x['all'];lines.append(f"| {sc['name']} | {name} | {a['accuracy']['mean']:.3f} ± {a['accuracy']['sd']:.3f} | {a['brier']['mean']:.3f} ± {a['brier']['sd']:.3f} | {a['nll']['mean']:.2f} ± {a['nll']['sd']:.2f} | {x['state_bytes_mean']:.0f} |")
    report=ROOT/'experiments/milestone_03'/f"{raw.stem}.md"
    report.write_text(f"""# {out['experiment_id']} — source-pattern transfer

- **Question:** Can source-aware EDRN use provenance to separate one-off and persistent false reports from true revisions?
- **Seeds:** {SEEDS}; six stages, 32 keys, 12 values; low/base/high revisions, one-source recurring noise, and two-source collusion.
- **Protocol:** Full coverage, one report per key per stage except true revisions, which receive a second matching report from an independent source in the same stage. Baseline and ordinary reports are source 1; the first true-change report and one-off noise use unique source IDs; repeated false reports use source 2; in the collusion condition, sources 2 and 3 alternate on the same false value. Identical events are supplied to every model. Source IDs are visible, but trusted flags and noise labels are not.
- **Models:** Last-write, hard EDRN V0.4, oracle BRN V0.6, provenance EDRN V0.5, reputation EDRN V0.6, source-blind posterior EDRN V0.7.
- **Metrics:** Late-stage MAP accuracy, Brier, NLL, ECE, state, and update+query time; mean ± sample SD over five fresh seeds.
- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU, 2 threads.

## Results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | State bytes |
|---|---|---:|---:|---:|---:|
{chr(10).join(lines)}

Per-seed/task data and source-reputation diagnostics: `{raw.relative_to(ROOT).as_posix()}`.

## Limits

This synthetic benchmark gives explicit source identity and a favorable source-generation pattern. It deliberately includes two independent reports for true changes and only one recurring source for persistent false reports, and adds a two-source collusion condition that alternates two identities on the same false value. It does not establish that source IDs can be inferred from raw text, that real sources remain stationary, or that reputation resists collusion. Scores are conditional on this metadata being available.

## Reproduction

Run `python scripts/run_m03_source_pattern_transfer_v08.py` and render its SVG with `python scripts/plot_m03_source_pattern_transfer.py --raw results/raw/M03-SOURCE-PATTERN-TRANSFER-V08_V01.json`.
""",encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':{s['name']:{m:{'accuracy':summary[s['name']][m]['all']['accuracy'],'brier':summary[s['name']][m]['all']['brier'],'state':summary[s['name']][m]['state_bytes_mean'],'seconds':summary[s['name']][m]['elapsed_seconds_mean']} for m in MODELS} for s in SCENARIOS}},indent=2))
if __name__=='__main__':main()
