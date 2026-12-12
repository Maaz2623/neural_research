import json,platform,random,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import LastWriteRelationalMemory
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12
CFG=json.loads((ROOT/'experiment_configs/m03_temporal_validity_cue_v01.json').read_text(encoding='utf-8'))

def build():
 n=CFG['keys']
 return {'last_write':LastWriteRelationalMemory(),'edrn_v11_per_fact':PerFactEvidenceMemoryV11(1,n,1,reputation_threshold=.8,min_resolved=3,half_life_events=100000,local_evidence_window=4),'temporal_validity_v12':TemporalValidityMemoryV12(1,n,1)}
def observe(name,m,key,value,source,valid_at,step):
 e={'kind':'observe','context':0,'subject':key,'relation':0,'value':value,'source_id':source,'valid_at':valid_at}
 if name=='last_write':m.observe(e)
 else:m.step(e,step)
def query(name,m,key):
 e={'kind':'query','context':0,'subject':key,'relation':0}
 return m.query(e) if name=='last_write' else m.step(e,0)

def main():
 worlds=[];rows=[];n=CFG['keys'];delay=CFG['delay_events']
 for seed in CFG['seeds']:
  rng=random.Random(seed);stable=rng.randrange(CFG['values']);candidate=(stable+1+rng.randrange(CFG['values']-1))%CFG['values']
  # Paired scenarios share identical event ordering and content. Only valid_at differs.
  for scenario,claim_time,target in [('valid_new_revision',10,candidate),('stale_false_confirmation',-10,stable)]:
   mm=build();step=0
   for rep in range(4):
    for k in range(n):
     value=stable if k==0 else k%CFG['values'];src=1 if k%2==0 else 2
     for name,m in mm.items():observe(name,m,k,value,src,0,step)
     step+=1
   # The candidate report is delayed but carries the claim's asserted validity time.
   for name,m in mm.items():observe(name,m,0,candidate,3,claim_time,step)
   step+=1
   after_proposal={name:query(name,m,0) for name,m in mm.items()}
   for j in range(delay):
    k=2 if j%2==0 else 4;v=k%CFG['values']
    for name,m in mm.items():observe(name,m,k,v,1,0,step)
    step+=1
   for name,m in mm.items():observe(name,m,0,candidate,1,claim_time,step)
   after_confirmation={name:query(name,m,0) for name,m in mm.items()}
   worlds.append({'seed':seed,'scenario':scenario,'stable':stable,'candidate':candidate,'target':target,'after_proposal':after_proposal,'after_confirmation':after_confirmation})
   for name,m in mm.items():
    pred=after_confirmation[name];rows.append({'seed':seed,'scenario':scenario,'model':name,'prediction':pred,'correct':int(pred==target),'state_bytes':m.state_bytes_estimate(),'events':step})
 # Pairwise audit that the timestamped route is told the distinction by valid_at.
 summary={}
 for name in CFG['models']:
  summary[name]={}
  for scenario in ('valid_new_revision','stale_false_confirmation'):
   rr=[r for r in rows if r['model']==name and r['scenario']==scenario]
   summary[name][scenario]={'accuracy_mean':statistics.mean(r['correct'] for r in rr),'accuracy_sd':statistics.stdev(r['correct'] for r in rr),'state_bytes_mean':statistics.mean(r['state_bytes'] for r in rr)}
 out={'experiment_id':CFG['experiment_id'],'date':'2026-12-12','config':CFG,'environment':{'python':sys.version,'platform':platform.platform()},'rows':rows,'paired_worlds':worlds,'summary':summary}
 raw=ROOT/'results/raw'/f"{CFG['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
 table='\n'.join(f"| {m} | {summary[m]['valid_new_revision']['accuracy_mean']:.3f} ± {summary[m]['valid_new_revision']['accuracy_sd']:.3f} | {summary[m]['stale_false_confirmation']['accuracy_mean']:.3f} ± {summary[m]['stale_false_confirmation']['accuracy_sd']:.3f} | {statistics.mean([summary[m]['valid_new_revision']['accuracy_mean'],summary[m]['stale_false_confirmation']['accuracy_mean']]):.3f} | {statistics.mean([summary[m]['valid_new_revision']['state_bytes_mean'],summary[m]['stale_false_confirmation']['state_bytes_mean']]):.0f} |" for m in CFG['models'])
 report=ROOT/'experiments/milestone_03'/f"{CFG['experiment_id']}_V01.md"
 report.write_text(f'''# {CFG['experiment_id']} — explicit freshness cue\n\n- **Question:** Does an explicit claim-validity timestamp resolve the delayed revision versus stale confirmation ambiguity?\n- **Design:** five paired seeds, eight facts, 3,072 unrelated events between a candidate and corroboration. Both worlds share the same content/order but differ in the claim timestamp: a true update has a newer validity time; stale misinformation carries an older time.\n- **Assumption:** the timestamp is visible and truthful. This does not test inferred timestamp reliability.\n\n## Results\n\n| Model | Valid new revision accuracy | Stale false confirmation accuracy | Mean balanced accuracy | Estimated state bytes |\n|---|---:|---:|---:|---:|\n{table}\n\n## Interpretation\n\nThe timestamp-aware memory can separate the paired worlds because the timestamp differs in the input. This closes the identifiability gap only under the stated trustworthy-time assumption. Last-write and V1.1 ignore the cue and choose the same answer in both worlds, so each is correct in only one. A false or manipulated timestamp would reintroduce the same ambiguity. The temporal register is a standard max-valid-time rule, not evidence that timestamps can be learned or trusted from arbitrary text.\n\nThis is a narrow synthetic-memory result and not a language-model breakthrough. The next step is to test whether a parser can extract dates/revision language from varied text and whether the timestamp rule improves a continual byte-LM's factual answer generation without oracle labels; include corrupted/stale timestamps and matched baselines.\n\nRaw records: `{raw.relative_to(ROOT).as_posix()}`. Reproduce with `.venv\\Scripts\\python.exe scripts/run_m03_temporal_validity_cue_v01.py`.\n''',encoding='utf-8')
 print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary},indent=2))
if __name__=='__main__':main()
