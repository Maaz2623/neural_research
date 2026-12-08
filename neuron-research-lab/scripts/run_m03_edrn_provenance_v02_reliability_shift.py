"""Six-document stress test for provenance-aware EDRN V0.5."""
import csv, json, platform, random, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import LastWriteRelationalMemory, AdaptiveSparseBayesianRelationalNeuronV11, EventDrivenRelationalNeuronV04
from architectures.experimental.event_driven_relational_v05_provenance import ProvenanceEventDrivenRelationalNeuronV05
NAMES=('last_write','brn_v11','edrn_v04','edrn_v05_trust_on','edrn_v05_trust_off')
DOCS=('1_initialize','2_reliable_trusted_revisions','3_repeats_and_noise','4_reliability_shift','5_independent_recovery','6_final_audit')
def stats(xs): return {'mean':float(np.mean(xs)),'sd':float(np.std(xs,ddof=1)),'per_seed':[float(x) for x in xs]}
def event(k,v,src,trusted=False): return {'kind':'observe','context':k[0],'subject':k[1],'relation':k[2],'value':v,'source_id':src,'trusted':trusted}
def make_models(c):
 return {'last_write':LastWriteRelationalMemory(),
  'brn_v11':AdaptiveSparseBayesianRelationalNeuronV11(c['contexts'],c['subjects'],c['relations'],c['values'],.2,.1,.001),
  'edrn_v04':EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],2,512),
  'edrn_v05_trust_on':ProvenanceEventDrivenRelationalNeuronV05(c['contexts'],c['subjects'],c['relations'],512,True),
  'edrn_v05_trust_off':ProvenanceEventDrivenRelationalNeuronV05(c['contexts'],c['subjects'],c['relations'],512,False)}
def run_seed(seed,c):
 rng=random.Random(seed);keys=[(a,b,d) for a in range(c['contexts']) for b in range(c['subjects']) for d in range(c['relations'])]
 truth={k:k[2]*12+rng.randrange(12) for k in keys}
 changed=set(rng.sample(keys,round(len(keys)*c['trusted_revision_fraction'])))
 new={k:rng.choice([x for x in range(k[2]*12,(k[2]+1)*12) if x!=truth[k]]) for k in changed}
 badkeys=set(rng.sample([k for k in keys if k not in changed],round(len(keys)*c['trusted_error_fraction'])))
 bad={k:rng.choice([x for x in range(k[2]*12,(k[2]+1)*12) if x!=truth[k]]) for k in badkeys}
 pairkeys=set(rng.sample([k for k in keys if k not in changed and k not in badkeys],round(len(keys)*c['paired_revision_fraction'])))
 pairnew={k:rng.choice([x for x in range(k[2]*12,(k[2]+1)*12) if x!=truth[k]]) for k in pairkeys}
 docs=[[event(k,v,10) for k,v in truth.items()],
  [event(k,v,21,True) for k,v in new.items()],
  [event(k,new[k],21) for k in changed]+[event(k,bad[k],21) for k in badkeys],
  [event(k,bad[k],21,True) for k in badkeys]+[event(k,v,31) for k,v in pairnew.items()]+[event(k,v,32) for k,v in pairnew.items()],
  [event(k,truth[k],31) for k in badkeys]+[event(k,truth[k],32) for k in badkeys],[]]
 gold=[]
 for i in range(len(docs)):
  g=dict(truth)
  if i>=1:g.update(new)
  if i>=3:g.update(pairnew)
  gold.append(g)
 ms=make_models(c);steps={n:0 for n in NAMES};elapsed={n:0. for n in NAMES};out=[]
 for di,doc in enumerate(docs):
  rng.shuffle(doc)
  for e in doc:
   for n,m in ms.items():
    t=time.perf_counter()
    if n=='last_write':m.observe(e)
    else:m.step(e,steps[n]);steps[n]+=1
    elapsed[n]+=time.perf_counter()-t
  for n,m in ms.items():
   hits=revhits=stablehits=badaccepted=0
   for k in keys:
    q={'kind':'query','context':k[0],'subject':k[1],'relation':k[2]}
    ans=m.query(q) if n=='last_write' else m.step(q,steps[n])
    if n!='last_write':steps[n]+=1
    correct=ans==gold[di][k];hits+=correct
    active_revisions=(changed if di>=1 else set()) | (pairkeys if di>=3 else set())
    revised=k in active_revisions
    if revised:revhits+=correct
    else:stablehits+=correct
    if k in badkeys and di>=3:badaccepted+=ans==bad[k]
   out.append({'seed':seed,'document':DOCS[di],'model':n,'accuracy':hits/len(keys),'revision_accuracy':revhits/max(1,len(active_revisions)),'stable_accuracy':stablehits/max(1,len(keys)-len(active_revisions)),'stale_trust_error_acceptance':badaccepted/max(1,len(badkeys)),'state_bytes':int(m.state_bytes_estimate()),'cumulative_update_seconds':elapsed[n]})
 return out
def main():
 c=json.loads((ROOT/'experiment_configs/m03_edrn_provenance_v02_reliability_shift.json').read_text());rows=[]
 for seed in c['seeds']:
  rows+=run_seed(seed,c);print('completed seed',seed,flush=True)
 s={d:{n:{k:stats([r[k] for r in rows if r['document']==d and r['model']==n]) for k in ('accuracy','revision_accuracy','stable_accuracy','stale_trust_error_acceptance','state_bytes','cumulative_update_seconds')} for n in NAMES} for d in DOCS}
 stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':c['experiment_id'],'timestamp':stamp,'config':c,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor()},'runs':rows,'summary':s}
 (ROOT/'results/raw').mkdir(parents=True,exist_ok=True);raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2))
 colors=dict(zip(NAMES,('#697e94','#27768c','#be7849','#705b9a','#3b8c69')));svg=[];left=90;top=60;cw=160;h=290
 for i,d in enumerate(DOCS):
  x=left+i*cw;svg.append(f'<text x="{x}" y="46" font-size="10">{d.replace("_"," ")}</text>')
  for v in (0,.25,.5,.75,1):
   y=top+h*(1-v);svg.append(f'<line x1="{x}" y1="{y:.1f}" x2="{x+140}" y2="{y:.1f}" stroke="#ddd"/>')
  for j,n in enumerate(NAMES):
   a=s[d][n]['accuracy']['mean'];bh=h*a;svg.append(f'<rect x="{x+4+j*27}" y="{top+h-bh:.1f}" width="21" height="{bh:.1f}" fill="{colors[n]}"/>')
 legend=''.join(f'<rect x="{12+i*210}" y="380" width="13" height="13" fill="{colors[n]}"/><text x="{30+i*210}" y="391" font-size="10">{n}</text>' for i,n in enumerate(NAMES))
 plot=ROOT/'results/plots'/f'{c["experiment_id"]}_{stamp}.svg';plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="420"><rect width="100%" height="100%" fill="white"/><text x="15" y="23" font-size="17">Memory accuracy through a source reliability shift</text><text x="10" y="220" font-size="10" transform="rotate(-90 10 220)">Exact query accuracy, five-seed mean</text>{"".join(svg)}{legend}<text x="16" y="415" font-size="10">Synthetic tuples; trust metadata is external and intentionally stale at document 4.</text></svg>')
 final=s[DOCS[-1]];table='\n'.join(f"| {n} | {final[n]['accuracy']['mean']:.3f} ± {final[n]['accuracy']['sd']:.3f} | {final[n]['revision_accuracy']['mean']:.3f} | {final[n]['stale_trust_error_acceptance']['mean']:.3f} | {final[n]['state_bytes']['mean']:.0f} | {final[n]['cumulative_update_seconds']['mean']:.4f} |" for n in NAMES)
 bydoc='\n'.join('### '+d+'\n\n'+'\n'.join(f"- {n}: accuracy {s[d][n]['accuracy']['mean']:.3f} ± {s[d][n]['accuracy']['sd']:.3f}; revised-key {s[d][n]['revision_accuracy']['mean']:.3f}; stale-trust false acceptance {s[d][n]['stale_trust_error_acceptance']['mean']:.3f}." for n in NAMES) for d in DOCS)
 report=ROOT/'experiments/milestone_03'/f'{c["experiment_id"]}_{stamp}.md';report.parent.mkdir(parents=True,exist_ok=True)
 report.write_text(f"""# {c['experiment_id']} — sequential source reliability shift

- Seeds: {c['seeds']}; 144 keys; six sequential documents.
- Research question: {c['research_question']}
- Hypothesis: {c['hypothesis']}
- Input is pre-parsed relation tuples. Source identity and trust are supplied metadata, never inferred; trust deliberately becomes stale in document 4.
- Systems share identical events: last-write, BRN V0.11, EDRN V0.4, and EDRN V0.5 with trusted one-shot enabled or disabled.
- Environment: Python {sys.version.split()[0]}, {platform.platform()}, {platform.processor()}.

## Final document results

| Model | Accuracy mean ± SD | Revision accuracy | Stale-trust error acceptance | State B | Cumulative update seconds |
|---|---:|---:|---:|---:|---:|
{table}

![Accuracy by sequential document.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/{plot.relative_to(ROOT).as_posix()})

## Results at each document

{bydoc}

## Interpretation and limits

This isolates update rules from text parsing. Stale `trusted=true` metadata tests the failure of immediate commits; trust-off is an ablation measuring the cost of requiring corroboration. Document 5 sends independent correct reports for the previously corrupted keys. This does not test whether a system can infer source reliability, and it is neither language understanding nor generation. Timings exclude parsing and are local CPU measurements. Raw per-seed results: `{raw.relative_to(ROOT).as_posix()}`.

## Reproduction

`.venv\\Scripts\\python.exe scripts\\run_m03_edrn_provenance_v02_reliability_shift.py`
""",encoding='utf-8')
 board=ROOT/'results/leaderboard'/'edrn_provenance_reliability_shift.csv'
 with board.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['experiment','document','model','accuracy_mean','accuracy_sd','revision_accuracy','stale_trust_error_acceptance','state_bytes','cumulative_update_seconds']);w.writeheader()
  for d in DOCS:
   for n in NAMES:
    x=s[d][n];w.writerow({'experiment':c['experiment_id'],'document':d,'model':n,'accuracy_mean':x['accuracy']['mean'],'accuracy_sd':x['accuracy']['sd'],'revision_accuracy':x['revision_accuracy']['mean'],'stale_trust_error_acceptance':x['stale_trust_error_acceptance']['mean'],'state_bytes':x['state_bytes']['mean'],'cumulative_update_seconds':x['cumulative_update_seconds']['mean']})
 print('REPORT='+str(report));print('PLOT='+str(plot));print('RAW='+str(raw));print('LEADERBOARD='+str(board))
if __name__=='__main__':main()
