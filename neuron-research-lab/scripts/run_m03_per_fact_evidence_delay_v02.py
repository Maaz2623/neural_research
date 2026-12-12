from __future__ import annotations
import json, math, platform, random, statistics, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from architectures.experimental.event_driven_relational_v05_provenance import ProvenanceEventDrivenRelationalNeuronV05
from architectures.experimental.edrn_source_reputation_v08_compact_registry import TrustedCorroborationRelationalMemoryV08
from architectures.experimental.edrn_source_reputation_v10_order_invariant import OutcomeGatedSourceMemoryV10
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11

CFG=json.loads((ROOT/'experiment_configs/m03_per_fact_evidence_delay_v02.json').read_text(encoding='utf-8'))
SEEDS=CFG['seeds'];KEYS=CFG['keys'];VALUES=CFG['values'];STAGES=CFG['stages'];MODELS=CFG['models']

def build_models(delay):
    return {
      'last_write':LastWriteRelationalMemory(),
      'edrn_v04':EventDrivenRelationalNeuronV04(1,KEYS,1,2,512),
      'edrn_v05':ProvenanceEventDrivenRelationalNeuronV05(1,KEYS,1,512,False),
      'edrn_v08':TrustedCorroborationRelationalMemoryV08(1,KEYS,1,512,.80,3,256),
      'edrn_v10_512':OutcomeGatedSourceMemoryV10(1,KEYS,1,512,.80,3,256),
      'edrn_v10_2048':OutcomeGatedSourceMemoryV10(1,KEYS,1,2048,.80,3,256),
      'edrn_v11_per_fact':PerFactEvidenceMemoryV11(1,KEYS,1,reputation_threshold=.80,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'brn_v06':BayesianRelationalNeuronV06(1,KEYS,1,VALUES,.70,.20,.10)}

def observe(model_name,model,key,value,source,step):
    e={'kind':'observe','context':0,'subject':key,'relation':0,'value':value,'source_id':source}
    if model_name=='last_write':model.observe(e)
    elif model_name=='brn_v06':model.step(e,step)
    else:model.step(e,step)

def query(model_name,model,key):
    q={'kind':'query','context':0,'subject':key,'relation':0}
    if model_name=='last_write':return model.query(q)
    if model_name=='brn_v06':
      row=model.beliefs[model._index(q)];return int(max(range(VALUES),key=lambda i:row[i]))
    return model.step(q,0)

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);records=[];event_counts=defaultdict(lambda:[0,0]);meta=[]
    for delay in CFG['delay_events']:
      for seed in SEEDS:
        rng=random.Random(seed*7919+delay*31);truth=[rng.randrange(VALUES) for _ in range(KEYS)];owner={k:1+(k%2) for k in range(KEYS)};models=build_models(delay);times={m:0. for m in MODELS};step=0
        # Establish two globally reliable sources on disjoint fact sets.
        for _ in range(4):
          for k in range(KEYS):
            for name,m in models.items():
              t=time.perf_counter();observe(name,m,k,truth[k],owner[k],step);times[name]+=time.perf_counter()-t
            step+=1
        for stage in range(1,STAGES+1):
          nrev=round(KEYS*CFG['revision_fraction']);revised=set(rng.sample(range(KEYS),nrev));oldtruth=list(truth)
          for k in revised:truth[k]=rng.choice([v for v in range(VALUES) if v!=truth[k]])
          pairs=[]
          for k in sorted(revised):
            novel=100000+stage*KEYS+k;pair=[(k,truth[k],novel),(k,truth[k],owner[k])]
            rng.shuffle(pair);pairs.append(pair)
          filler_keys=[k for k in range(KEYS) if k not in revised]
          fillers=[(k,truth[k],owner[k]) for k in filler_keys]
          stream=[]
          if delay==0:
            for pair in pairs:stream.extend(pair)
          else:
            for pi,pair in enumerate(pairs):
              stream.append(pair[0])
              for j in range(delay):stream.append(fillers[(pi*delay+j)%len(fillers)])
              stream.append(pair[1])
          # One-off false reports on stable facts; they are not corroborated.
          noise_candidates=[k for k in range(KEYS) if k not in revised]
          noisy=set(rng.sample(noise_candidates,round(KEYS*CFG['one_off_noise_fraction'])))
          for k in sorted(noisy):
            wrong=rng.choice([v for v in range(VALUES) if v!=truth[k]])
            stream.append((k,wrong,500000+stage*KEYS+k))
          rng.shuffle(stream)
          # To preserve the declared delay, do not reshuffle within revision pairs;
          # unrelated stable/noise events are inserted before/after as distractors.
          if delay>0:
            distractors=[x for x in stream if x[0] not in revised]
            stream=[x for x in stream if x[0] in revised]
            # Rebuild interleaving deterministically, then append one-off noise.
            stream=[]
            for pi,pair in enumerate(pairs):
              stream.append(pair[0])
              for j in range(delay):stream.append(fillers[(pi*delay+j)%len(fillers)])
              stream.append(pair[1])
            stream.extend((k,rng.choice([v for v in range(VALUES) if v!=truth[k]]),500000+stage*KEYS+k) for k in sorted(noisy))
            # Pair order can be arbitrary; source identity remains attached to each report.
          for k,v,sid in stream:
            for name,m in models.items():
              t=time.perf_counter();observe(name,m,k,v,sid,step);times[name]+=time.perf_counter()-t
            if k in revised and v==truth[k]:event_kind='true_revision_report'
            elif k in noisy and v!=truth[k]:event_kind='one_off_noise'
            else:event_kind='ordinary_true_report'
            for name,m in models.items():
              t=time.perf_counter();pred=query(name,m,k);times[name]+=time.perf_counter()-t
              z=event_counts[(seed,delay,stage,name,event_kind)];z[0]+=int(pred==truth[k]);z[1]+=1
            step+=1
          # Restore ordinary evidence for all keys after the report stream.
          for k in range(KEYS):
            for name,m in models.items():
              t=time.perf_counter();observe(name,m,k,truth[k],owner[k],step);times[name]+=time.perf_counter()-t
            step+=1
          for name,m in models.items():
            acc=[];revacc=[];stableacc=[]
            for k,target in enumerate(truth):
              t=time.perf_counter();p=query(name,m,k);times[name]+=time.perf_counter()-t
              ok=int(p==target);acc.append(ok);(revacc if k in revised else stableacc).append(ok)
            records.append({'seed':seed,'delay_events':delay,'stage':stage,'model':name,'accuracy':statistics.mean(acc),'revision_accuracy':statistics.mean(revacc),'stable_accuracy':statistics.mean(stableacc),'revised_keys':sorted(revised),'one_off_noise_keys':sorted(noisy)})
        meta.append({'seed':seed,'delay_events':delay,'state_bytes':{n:m.state_bytes_estimate() for n,m in models.items()},'elapsed_seconds':times,'total_events':step})
    event_records=[{'seed':key[0],'delay_events':key[1],'stage':key[2],'model':key[3],'event_kind':key[4],'accuracy':val[0]/val[1],'n':val[1]} for key,val in event_counts.items()]
    summary={}
    for delay in CFG['delay_events']:
      summary[str(delay)]={}
      for name in MODELS:
        summary[str(delay)][name]={}
        for metric in ('accuracy','revision_accuracy','stable_accuracy'):
          seedvals=[]
          for seed in SEEDS:
            rr=[r[metric] for r in records if r['delay_events']==delay and r['seed']==seed and r['model']==name and r['stage']>=2]
            seedvals.append(statistics.mean(rr))
          summary[str(delay)][name][metric]={'mean':statistics.mean(seedvals),'sd':statistics.stdev(seedvals),'per_seed':seedvals}
        mm=[m for m in meta if m['delay_events']==delay]
        summary[str(delay)][name]['state_bytes_mean']=statistics.mean(m['state_bytes'][name] for m in mm)
        summary[str(delay)][name]['elapsed_seconds_mean']=statistics.mean(m['elapsed_seconds'][name] for m in mm)
        summary[str(delay)][name]['prequential']={}
        for kind in ('true_revision_report','one_off_noise'):
          byseed=[]
          for seed in SEEDS:
            er=[r['accuracy'] for r in event_records if r['seed']==seed and r['delay_events']==delay and r['model']==name and r['event_kind']==kind and r['stage']>=2]
            if er:byseed.append(statistics.mean(er))
          summary[str(delay)][name]['prequential'][kind]={'mean':statistics.mean(byseed) if byseed else None,'sd':statistics.stdev(byseed) if len(byseed)>1 else 0,'per_seed':byseed}
    out={'experiment_id':CFG['experiment_id'],'date':'2026-12-12','config':CFG,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'cpu'},'records':records,'event_records':event_records,'metadata':meta,'summary':summary}
    raw=ROOT/'results/raw'/f"{CFG['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    rows=[]
    for delay in CFG['delay_events']:
      for name in MODELS:
        x=summary[str(delay)][name];rows.append(f"| {delay} | {name} | {x['accuracy']['mean']:.3f} ± {x['accuracy']['sd']:.3f} | {x['revision_accuracy']['mean']:.3f} ± {x['revision_accuracy']['sd']:.3f} | {x['stable_accuracy']['mean']:.3f} ± {x['stable_accuracy']['sd']:.3f} | {x['state_bytes_mean']:.0f} | {x['elapsed_seconds_mean']:.4f} |")
    report=ROOT/'experiments/milestone_03'/f"{CFG['experiment_id']}_V01.md"
    preq=[]
    for delay in CFG['delay_events']:
      for name in MODELS:
        x=summary[str(delay)][name]['prequential'];preq.append(f"| {delay} | {name} | {x['true_revision_report']['mean']:.3f} ± {x['true_revision_report']['sd']:.3f} | {x['one_off_noise']['mean']:.3f} ± {x['one_off_noise']['sd']:.3f} |")
    report.write_text(f'''# {CFG['experiment_id']} — delayed corroboration across interleaved facts\n\n- **Question:** Does per-fact evidence aging preserve a delayed valid revision better than matched fixed-window gates, while retaining stable facts under isolated noise?\n- **Design:** five seeds, 64 facts, 16 values, four stages, 25% true revisions per stage, 10% one-off false reports among unchanged facts. Sources 1 and 2 own alternating facts and receive four rounds of correct evidence before revisions. A valid change receives matching reports from a fresh source and the established owner source in randomized order.\n- **Delay:** corroborating revision reports are separated by 0, 128, 768, or 3,072 truthful observations on non-revised facts. All fixed-window EDRN baselines use a 512-event window except the explicit V1.0-2048 control.\n- **Evaluation:** final-stage exact/revision/stable accuracy averages stages 2–4 within each seed. Prequential accuracy is scored immediately after each true revision report and one-off noise report. Results report mean ± sample SD across five seeds. Runtime includes observations and event-time queries; state is implementation estimate.\n- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU.\n\n## Final-stage results\n\n| Delay events | Model | Accuracy | Revision accuracy | Stable accuracy | State bytes | Seconds/stream |\n|---:|---|---:|---:|---:|---:|---:|\n{chr(10).join(rows)}\n\n## Immediate prediction after incoming reports\n\n| Delay events | Model | True revision reports | One-off false reports |\n|---:|---|---:|---:|\n{chr(10).join(preq)}\n\nRaw per-event, per-seed records: `{raw.relative_to(ROOT).as_posix()}`.\n\n## Interpretation and limits\n\nThis controlled protocol provides source IDs, uses a fixed synthetic trust pattern, and separates matching revision reports with truthful observations on other keys. The first report of a real revision changes benchmark truth immediately; a conservative memory that waits for corroboration is therefore scored wrong during the pending interval. A one-off false report does not change truth. Both immediate evidence and final corrected state are reported to expose this tradeoff. The test does not establish source extraction from natural text.\n\n## Reproduction\n\nRun `.venv\\Scripts\\python.exe scripts/run_m03_per_fact_evidence_delay_v02.py`; configuration `experiment_configs/m03_per_fact_evidence_delay_v02.json`.\n''',encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':{d:{m:{k:summary[d][m][k] for k in ('accuracy','revision_accuracy','stable_accuracy')} for m in MODELS} for d in summary}},indent=2))

if __name__=='__main__':main()
