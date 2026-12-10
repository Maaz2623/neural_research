"""Controlled CBRM v0.1 held-out lexical transfer and noisy-revision benchmark."""
import json, random, time, statistics, sys
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from architectures.experimental.compositional_byte_relation_memory_v01 import CompositionalByteRelationMemory
from architectures.experimental.event_driven_relational_v02 import LastWriteRelationalMemory, EventDrivenRelationalNeuronV02
SEEDS=[8101,8107,8113,8119,8129]
TRAIN=['amber-fox','blue-fox','amber-wren','blue-wren','silver-otter','silver-lynx','copper-heron','copper-marten']
HELD=['amber-otter','blue-lynx','silver-heron','copper-wren']
def slot(i): return (i%4,(i//4)%12,(i//48)%3)
def run(seed):
 rng=random.Random(seed); facts={slot(i):TRAIN[i%len(TRAIN)] for i in range(48)}
 # test-only held-out spellings and systematic lexical combinations are assigned to selected slots
 testfacts=dict(facts)
 for j,k in enumerate(list(testfacts)[:len(HELD)]): testfacts[k]=HELD[j]
 outcomes={n:[] for n in ('cbrm','last_write','edrn','categorical_unknown')}; metrics={}
 for rep in range(10):
  memories={'cbrm':CompositionalByteRelationMemory(2),'last_write':LastWriteRelationalMemory(),'edrn':EventDrivenRelationalNeuronV02()}
  # shared stream: clean writes, then isolated conflicting noise; no test query labels are written
  stream=list(facts.items()); rng.shuffle(stream)
  for k,v in stream:
   for m in memories.values():
    if isinstance(m,CompositionalByteRelationMemory):m.observe(k,v)
    elif isinstance(m,LastWriteRelationalMemory):m.observe({'context':k[0],'subject':k[1],'relation':k[2],'value':v})
    else:m.step({'kind':'observe','context':k[0],'subject':k[1],'relation':k[2],'value':v},0)
  # one contradictory observation to random slots; then query evaluates retained truth
  noisy=set(rng.sample(list(facts),12))
  for k in noisy:
   bad='noise-'+str(rng.randrange(1000))
   for m in memories.values():
    if isinstance(m,CompositionalByteRelationMemory):m.observe(k,bad)
    elif isinstance(m,LastWriteRelationalMemory):m.observe({'context':k[0],'subject':k[1],'relation':k[2],'value':bad})
    else:m.step({'kind':'observe','context':k[0],'subject':k[1],'relation':k[2],'value':bad},1)
  for k,truth in testfacts.items():
   p=memories['cbrm'].query_text(k); outcomes['cbrm'].append(p==truth)
   p=memories['last_write'].query({'context':k[0],'subject':k[1],'relation':k[2]}); outcomes['last_write'].append(p==truth)
   p=memories['edrn'].step({'kind':'query','context':k[0],'subject':k[1],'relation':k[2]},2); outcomes['edrn'].append(p==truth)
   # Categorical baseline has no row for withheld vocabulary strings; reports explicit unknown failure.
   outcomes['categorical_unknown'].append(truth in TRAIN and truth==facts[k])
  metrics={'state_bytes':memories['cbrm'].state_bytes_estimate(),'cbrm_writes':memories['cbrm'].writes,'cbrm_revisions':memories['cbrm'].revisions}
 return {n:sum(v)/len(v) for n,v in outcomes.items()},metrics
def main():
 allr=[]
 for s in SEEDS:
  t=time.perf_counter();r,m=run(s);r['seed']=s;r['runtime_s']=time.perf_counter()-t;r.update(m);allr.append(r);print(json.dumps(r),flush=True)
 keys=[k for k in allr[0] if k not in ('seed',)]
 summary={k:{'mean':statistics.mean(x[k] for x in allr),'sd':statistics.stdev(x[k] for x in allr) if len(allr)>1 else 0} for k in keys}
 stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':'CBRM-COMPOSITIONAL-TRANSFER-V01','timestamp':stamp,'seeds':SEEDS,'protocol':{'train_values':TRAIN,'heldout_values':HELD,'heldout_slots':4,'repetitions':10,'noise':'one isolated conflicting observation on 12/48 slots; query should retain prior fact','metric':'exact stored-string retrieval; categorical baseline scores unseen spellings as unknown'},'runs':allr,'summary':summary}
 raw=ROOT/'results/raw'/f"CBRM-COMPOSITIONAL-TRANSFER-V01_{stamp}.json";raw.parent.mkdir(parents=True,exist_ok=True);raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
 report=ROOT/'experiments/milestone_04'/f"CBRM-COMPOSITIONAL-TRANSFER-V01_{stamp}.md";report.parent.mkdir(parents=True,exist_ok=True)
 rows='\n'.join(f"| {k} | {v['mean']*100:.2f}% ± {v['sd']*100:.2f} pp |" for k,v in summary.items() if k in ('cbrm','last_write','edrn','categorical_unknown'))
 report.write_text(f"# CBRM compositional transfer V01\n\n- Date: {stamp}; seeds: {SEEDS}; 10 repeated shared streams/seed.\n- Held out four compositional spellings from training vocabulary; values are written to memory as UTF-8 strings. Test queries retrieve from the same relation slots. Twelve of 48 slots receive one isolated contradictory write.\n- This tests exact storage/retrieval generalization to unseen strings, not neural inference of an unstored string. Categorical unknown is explicitly counted wrong.\n\n## Results\n\n| Method | Exact retrieval |\n|---|---:|\n{rows}\n\nCBRM mean estimated state: {summary['state_bytes']['mean']:.0f} bytes; mean runtime/seed: {summary['runtime_s']['mean']:.4f} s. See raw per-seed data: `{raw.relative_to(ROOT)}`.\n\n## Interpretation\n\nIf CBRM wins on held-out spellings, that is expected from storing strings directly and is not evidence of compositional inference. Its useful question is robustness and cost relative to categorical memory. Results do not establish language generation.\n",encoding='utf-8')
 print(f'REPORT={report}\nRAW={raw}')
if __name__=='__main__':main()
