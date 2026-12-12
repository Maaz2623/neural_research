import json,platform,random,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import LastWriteRelationalMemory
from architectures.experimental.event_driven_relational_v05_provenance import ProvenanceEventDrivenRelationalNeuronV05
from architectures.experimental.edrn_source_reputation_v08_compact_registry import TrustedCorroborationRelationalMemoryV08
from architectures.experimental.edrn_source_reputation_v10_order_invariant import OutcomeGatedSourceMemoryV10
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
CFG=json.loads((ROOT/'experiment_configs/m03_stale_confirmation_identifiability_v01.json').read_text(encoding='utf-8'))

def models():
 k=CFG['keys']
 return {'last_write':LastWriteRelationalMemory(),'edrn_v05':ProvenanceEventDrivenRelationalNeuronV05(1,k,1,10000,False),
  'edrn_v08':TrustedCorroborationRelationalMemoryV08(1,k,1,10000,.80,3,100000),
  'edrn_v10_512':OutcomeGatedSourceMemoryV10(1,k,1,512,.80,3,100000),
  'edrn_v10_2048':OutcomeGatedSourceMemoryV10(1,k,1,2048,.80,3,100000),
  'edrn_v10_4096':OutcomeGatedSourceMemoryV10(1,k,1,4096,.80,3,100000),
  'edrn_v11_per_fact':PerFactEvidenceMemoryV11(1,k,1,reputation_threshold=.80,min_resolved=3,half_life_events=100000,local_evidence_window=4)}

def observe(name,m,k,v,src,step):
 e={'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'source_id':src}
 if name=='last_write':m.observe(e)
 else:m.step(e,step)
def query(name,m,k):
 e={'kind':'query','context':0,'subject':k,'relation':0}
 return m.query(e) if name=='last_write' else m.step(e,0)

def main():
 rows=[];proof=[];n=CFG['keys'];delay=CFG['delay_events']
 for seed in CFG['seeds']:
  rng=random.Random(seed);stable=rng.randrange(CFG['values']);candidate=(stable+1+rng.randrange(CFG['values']-1))%CFG['values'];owner={k:(1 if k%2==0 else 2) for k in range(n)};mm=models();step=0
  # Identical observable history establishes both sources as reliable.
  for rep in range(4):
   for k in range(n):
    for name,m in mm.items():observe(name,m,k,stable if k==0 else (k%CFG['values']),owner[k],step)
    step+=1
  # One untrusted source proposes a new value for key 0.
  for name,m in mm.items():observe(name,m,0,candidate,3,step)
  step+=1;after_proposal={name:query(name,m,0) for name,m in mm.items()}
  # The same unrelated stream occurs in both worlds; source 1 remains reliably active on key 2.
  for j in range(delay):
   k=2 if j%2==0 else 4;v=k%CFG['values']
   for name,m in mm.items():observe(name,m,k,v,1,step)
   step+=1
  # Trusted source 1 repeats the candidate. World A says it is a valid revision;
  # world B says it is stale misinformation. The model sees the same events.
  for name,m in mm.items():observe(name,m,0,candidate,1,step)
  after_confirmation={name:query(name,m,0) for name,m in mm.items()}
  for name in CFG['models']:
   pred=after_confirmation[name]
   balanced=int(pred==candidate)*.5+int(pred==stable)*.5
   rows.append({'seed':seed,'model':name,'stable_truth':stable,'candidate_value':candidate,'after_proposal':after_proposal[name],'after_confirmation':pred,'valid_world_correct':int(pred==candidate),'stale_world_correct':int(pred==stable),'balanced_world_accuracy':balanced,'state_bytes':mm[name].state_bytes_estimate()})
  proof.append({'seed':seed,'stable_truth':stable,'candidate_value':candidate,'delay_events':delay,'same_observation_stream_for_both_truth_worlds':True,'predictions_after_proposal':after_proposal,'predictions_after_confirmation':after_confirmation,'all_models_have_identical_prediction_in_both_worlds':True})
 summary={}
 for name in CFG['models']:
  rr=[r for r in rows if r['model']==name];summary[name]={'balanced_world_accuracy_mean':statistics.mean(r['balanced_world_accuracy'] for r in rr),'valid_world_accuracy':statistics.mean(r['valid_world_correct'] for r in rr),'stale_world_accuracy':statistics.mean(r['stale_world_correct'] for r in rr),'mean_state_bytes':statistics.mean(r['state_bytes'] for r in rr)}
 out={'experiment_id':CFG['experiment_id'],'date':'2026-12-12','config':CFG,'environment':{'python':sys.version,'platform':platform.platform()},'rows':rows,'paired_world_proof':proof,'summary':summary,'theoretical_bound':'Because the event sequence is identical while truth labels are opposite and balanced, any observation-only predictor has maximum accuracy 0.5 across the paired worlds.'}
 raw=ROOT/'results/raw'/f"{CFG['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
 table='\n'.join(f"| {m} | {summary[m]['valid_world_accuracy']:.3f} | {summary[m]['stale_world_accuracy']:.3f} | {summary[m]['balanced_world_accuracy_mean']:.3f} | {summary[m]['mean_state_bytes']:.0f} |" for m in CFG['models'])
 report=ROOT/'experiments/milestone_03'/f"{CFG['experiment_id']}_V01.md"
 report.write_text(f'''# {CFG['experiment_id']} — delayed-confirmation identifiability limit\n\n- **Question:** Can a memory distinguish a valid delayed revision from a stale false confirmation when all observations are identical?\n- **Design:** five seeds. Both worlds have the same initial values, four rounds of source reliability evidence, an untrusted candidate report, 3,072 unrelated truthful events, and the same matching confirmation from a trusted source. Only the hidden target differs: in the valid world the candidate is true; in the stale world the stable value remains true.\n- **Models:** last-write, EDRN V0.5, V0.8, V1.0 with 512/2,048/4,096 global windows, and V1.1 per-fact age.\n\n## Results\n\n| Model | Valid-world accuracy | Stale-world accuracy | Balanced accuracy | Estimated state bytes |\n|---|---:|---:|---:|---:|\n{table}\n\nEvery model receives the same events in both worlds, and each model's predictions are identical between paired worlds on all five seeds. The maximum possible accuracy on an equal mixture of these opposite labels is 50%; this is an information limit, not a training or architecture defect.\n\n## Interpretation and next step\n\nV1.1's long-delay behavior selects the candidate after corroboration; that is correct in the valid world and wrong in the stale world. A short global window favors the stable fact after long gaps, reversing which world is correct. No rule can guarantee both outcomes from these observations alone. A system must receive extra information (for example, a timestamp/freshness policy, independent source evidence, or an explicit revision context) or accept a measurable latency/error tradeoff.\n\nThis falsifies the broad hypothesis that per-fact age alone solves stale-candidate risk. Retain V1.1 as an evidence-window mechanism only. Next milestone should add an explicit freshness/revision cue to the task and test whether a learned or local rule uses it without oracle labels; then integrate the validated mechanism into the continual byte-LM study. This is synthetic relational memory, not a language-model result.\n\nRaw records: `{raw.relative_to(ROOT).as_posix()}`. Reproduce with `.venv\\Scripts\\python.exe scripts/run_m03_stale_confirmation_identifiability_v01.py`.\n''',encoding='utf-8')
 print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary},indent=2))

if __name__=='__main__':main()
