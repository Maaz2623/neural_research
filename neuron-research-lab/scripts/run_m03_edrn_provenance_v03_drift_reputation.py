"""Paired five-seed sequential benchmark for learned source-reliability EDRN V0.6."""
import csv,json,platform,random,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import LastWriteRelationalMemory,AdaptiveSparseBayesianRelationalNeuronV11,EventDrivenRelationalNeuronV04
from architectures.experimental.event_driven_relational_v05_provenance import ProvenanceEventDrivenRelationalNeuronV05
from architectures.experimental.event_driven_relational_v06_reputation import ReputationEventDrivenRelationalNeuronV06
NAMES=('last_write','brn_v11','edrn_v04','edrn_v05_trust_on','edrn_v05_trust_off','edrn_v06_reputation')
DOCS=('1_initialize','2_reliability_bootstrap','3_reliable_one_shots','4_source_drift','5_downgrade_probe','6_source_recovery','7_recovered_probe')
def stats(xs):return {'mean':float(np.mean(xs)),'sd':float(np.std(xs,ddof=1)),'per_seed':[float(x) for x in xs]}
def ev(k,v,s,trusted=False):return {'kind':'observe','context':k[0],'subject':k[1],'relation':k[2],'value':v,'source_id':s,'trusted':trusted}
def models(c):
 return {'last_write':LastWriteRelationalMemory(),
 'brn_v11':AdaptiveSparseBayesianRelationalNeuronV11(c['contexts'],c['subjects'],c['relations'],c['values'],.2,.1,.001),
 'edrn_v04':EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],2,c['evidence_window']),
 'edrn_v05_trust_on':ProvenanceEventDrivenRelationalNeuronV05(c['contexts'],c['subjects'],c['relations'],c['evidence_window'],True),
 'edrn_v05_trust_off':ProvenanceEventDrivenRelationalNeuronV05(c['contexts'],c['subjects'],c['relations'],c['evidence_window'],False),
 'edrn_v06_reputation':ReputationEventDrivenRelationalNeuronV06(c['contexts'],c['subjects'],c['relations'],c['evidence_window'],c['reputation_threshold'],c['reputation_min_resolved'],c['reputation_half_life_events'])}
def run_seed(seed,c):
 rng=random.Random(seed);keys=[(a,b,d) for a in range(c['contexts']) for b in range(c['subjects']) for d in range(c['relations'])];pool=keys[:];rng.shuffle(pool);i=0
 def take(n):
  nonlocal i
  x=pool[i:i+n];i+=n;return x
 boot,trained,bad,probe_low,recover,probe_high=(take(c[k]) for k in ('bootstrap_keys','trained_one_shot_keys','drift_error_keys','low_confidence_probe_keys','recovery_keys','recovered_probe_keys'))
 truth={k:k[2]*12+rng.randrange(12) for k in keys}
 def changed_map(ks):return {k:rng.choice([x for x in range(k[2]*12,(k[2]+1)*12) if x!=truth[k]]) for k in ks}
 bootval,trainval,probeval,recoverval,highval=(changed_map(ks) for ks in (boot,trained,probe_low,recover,probe_high))
 wrong={k:rng.choice([x for x in range(k[2]*12,(k[2]+1)*12) if x!=truth[k]]) for k in bad}
 docs=[ [ev(k,v,10) for k,v in truth.items()],
  [e for k,v in bootval.items() for e in (ev(k,v,21),ev(k,v,22))],
  [ev(k,v,21,True) for k,v in trainval.items()],
  [ev(k,v,21,True) for k,v in wrong.items()],
  [ev(k,truth[k],31) for k in bad]+[ev(k,truth[k],32) for k in bad]+[ev(k,v,21,True) for k,v in probeval.items()],
  [ev(k,v,300+keys.index(k)) for k,v in probeval.items()]+[e for k,v in recoverval.items() for e in (ev(k,v,21),ev(k,v,500+keys.index(k)))],
  [ev(k,v,21,True) for k,v in highval.items()]]
 gold=[]
 for d in range(len(docs)):
  g=dict(truth)
  if d>=1:g.update(bootval)
  if d>=2:g.update(trainval)
  if d>=4:g.update(probeval)
  if d>=5:g.update(recoverval)
  if d>=6:g.update(highval)
  gold.append(g)
 ms=models(c);steps={n:0 for n in NAMES};elapsed={n:0. for n in NAMES};out=[]
 for di,doc in enumerate(docs):
  if di==4:
   corrections=[e for e in doc if e['source_id'] in (31,32)]
   probes=[e for e in doc if e['source_id']==21]
   rng.shuffle(corrections);doc=corrections+probes
  else:rng.shuffle(doc)
  for e in doc:
   for n,m in ms.items():
    t=time.perf_counter()
    if n=='last_write':m.observe(e)
    else:m.step(e,steps[n]);steps[n]+=1
    elapsed[n]+=time.perf_counter()-t
  for n,m in ms.items():
   hits=revision_hits=stable_hits=false_drift=0
   active=(set(boot) if di>=1 else set())|(set(trained) if di>=2 else set())|(set(probe_low) if di>=4 else set())|(set(recover) if di>=5 else set())|(set(probe_high) if di>=6 else set())
   for k in keys:
    q={'kind':'query','context':k[0],'subject':k[1],'relation':k[2]};ans=m.query(q) if n=='last_write' else m.step(q,steps[n])
    ok=ans==gold[di][k];hits+=ok
    if k in active:revision_hits+=ok
    else:stable_hits+=ok
    if k in bad and di==3:false_drift+=ans==wrong[k]
   row={'seed':seed,'document':DOCS[di],'model':n,'accuracy':hits/len(keys),'revision_accuracy':revision_hits/max(1,len(active)),'stable_accuracy':stable_hits/max(1,len(keys)-len(active)),'drift_error_acceptance':false_drift/max(1,len(bad)),'state_bytes':int(m.state_bytes_estimate()),'cumulative_update_seconds':elapsed[n]}
   if n=='edrn_v06_reputation':
    row['source21_reputation']=m.source_score(21,steps[n])[0];row['source21_evidence']=m.source_score(21,steps[n])[1]
    row['source21_alpha']=m.reputation.get(21,[1.,1.,0])[0];row['source21_beta']=m.reputation.get(21,[1.,1.,0])[1]
   out.append(row)
 return out
def main():
 c=json.loads((ROOT/'experiment_configs/m03_edrn_provenance_v03_drift_reputation.json').read_text());rows=[]
 for seed in c['seeds']:
  rows+=run_seed(seed,c);print('completed seed',seed,flush=True)
 docs={d:{n:{metric:stats([r[metric] for r in rows if r['document']==d and r['model']==n]) for metric in ('accuracy','revision_accuracy','stable_accuracy','drift_error_acceptance','state_bytes','cumulative_update_seconds')} for n in NAMES} for d in DOCS}
 rep={d:{metric:stats([r[metric] for r in rows if r['document']==d and r['model']=='edrn_v06_reputation']) for metric in ('source21_reputation','source21_evidence')} for d in DOCS}
 stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');o={'experiment_id':c['experiment_id'],'timestamp':stamp,'config':c,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor()},'runs':rows,'summary':docs,'source_reputation':rep}
 raw=ROOT/'results/raw'/f'{c["experiment_id"]}_{stamp}.json';raw.parent.mkdir(parents=True,exist_ok=True);raw.write_text(json.dumps(o,indent=2))
 colors=dict(zip(NAMES,('#697e94','#27768c','#be7849','#705b9a','#3b8c69','#d19b26')));els=[];left=92;top=62;cw=155;h=270
 for ix,d in enumerate(DOCS):
  x=left+ix*cw;els.append(f'<text x="{x}" y="47" font-size="9">{d.replace("_"," ")}</text>')
  for v in (0,.25,.5,.75,1):y=top+h*(1-v);els.append(f'<line x1="{x}" y1="{y:.1f}" x2="{x+134}" y2="{y:.1f}" stroke="#ddd"/>')
  for j,n in enumerate(NAMES):a=docs[d][n]['accuracy']['mean'];bh=a*h;els.append(f'<rect x="{x+2+j*22}" y="{top+h-bh:.1f}" width="18" height="{bh:.1f}" fill="{colors[n]}"/>')
 legend=''.join(f'<rect x="{12+i*178}" y="365" width="12" height="12" fill="{colors[n]}"/><text x="{28+i*178}" y="375" font-size="9">{n}</text>' for i,n in enumerate(NAMES))
 plot=ROOT/'results/plots'/f'{c["experiment_id"]}_{stamp}.svg';plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="400"><rect width="100%" height="100%" fill="white"/><text x="15" y="24" font-size="16">Sequential accuracy: decaying source reputation vs fixed memory policies</text><text x="12" y="220" font-size="10" transform="rotate(-90 12 220)">Exact accuracy (mean over five seeds)</text>{"".join(els)}{legend}<text x="15" y="397" font-size="10">Pre-parsed synthetic facts; V0.6 ignores trusted flags. Seven documents include source drift and recovery.</text></svg>')
 final=docs[DOCS[-1]];table='\n'.join(f"| {n} | {final[n]['accuracy']['mean']:.3f} ± {final[n]['accuracy']['sd']:.3f} | {final[n]['revision_accuracy']['mean']:.3f} | {final[n]['drift_error_acceptance']['mean']:.3f} | {final[n]['state_bytes']['mean']:.0f} | {final[n]['cumulative_update_seconds']['mean']:.4f} |" for n in NAMES)
 bydoc='\n'.join('### '+d+'\n\n'+'\n'.join(f"- {n}: accuracy {docs[d][n]['accuracy']['mean']:.3f} ± {docs[d][n]['accuracy']['sd']:.3f}; revisions {docs[d][n]['revision_accuracy']['mean']:.3f}; false drift accepted {docs[d][n]['drift_error_acceptance']['mean']:.3f}." for n in NAMES)+f"\n- V0.6 source 21 reputation: {rep[d]['source21_reputation']['mean']:.3f} ± {rep[d]['source21_reputation']['sd']:.3f}; effective evidence {rep[d]['source21_evidence']['mean']:.2f}." for d in DOCS)
 report=ROOT/'experiments/milestone_03'/f'{c["experiment_id"]}_{stamp}.md';report.parent.mkdir(parents=True,exist_ok=True);report.write_text(f"""# {c['experiment_id']} — drift-aware source reputation

- Seeds: {c['seeds']}; 144 facts; seven ordered documents.
- Question: {c['research_question']}
- Hypothesis: {c['hypothesis']}
- V0.6 parameters were fixed before this run: threshold {c['reputation_threshold']}, minimum resolved evidence {c['reputation_min_resolved']}, half-life {c['reputation_half_life_events']} event steps, candidate window {c['evidence_window']}.
- Source IDs are supplied, but V0.6 ignores the supplied `trusted` flag. The update rule never sees evaluation ground truth. Streams are identical across all systems.
- Environment: Python {sys.version.split()[0]}, {platform.platform()}, {platform.processor()}.

## Final audit

| Model | Exact accuracy mean ± SD | Revision accuracy | Drift error acceptance | State B | Cumulative update seconds |
|---|---:|---:|---:|---:|---:|
{table}

![Sequential accuracy comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/{plot.relative_to(ROOT).as_posix()})

## Results by document

{bydoc}

## Interpretation and limitations

The key outcomes are whether V0.6's reputation falls after source 21 is contradicted, whether it withholds single-source updates while uncertain, and whether corroborated recovery restores its one-shot path. A source's reputation is only as reliable as the event stream used to adjudicate it; collusion and incorrect consensus remain fundamental risks. This synthetic pre-parsed tuple test is not language understanding or generation. Memory estimates and timings are local implementation measurements; timings exclude parsing. The five seeds vary fact assignments, while update proportions are fixed.

## Reproduction

`.venv\\Scripts\\python.exe scripts\\run_m03_edrn_provenance_v03_drift_reputation.py`
""",encoding='utf-8')
 board=ROOT/'results/leaderboard'/'edrn_provenance_drift_reputation.csv';board.parent.mkdir(parents=True,exist_ok=True)
 with board.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['experiment','document','model','accuracy_mean','accuracy_sd','revision_accuracy','drift_error_acceptance','state_bytes','cumulative_update_seconds']);w.writeheader()
  for d in DOCS:
   for n in NAMES:x=docs[d][n];w.writerow({'experiment':c['experiment_id'],'document':d,'model':n,'accuracy_mean':x['accuracy']['mean'],'accuracy_sd':x['accuracy']['sd'],'revision_accuracy':x['revision_accuracy']['mean'],'drift_error_acceptance':x['drift_error_acceptance']['mean'],'state_bytes':x['state_bytes']['mean'],'cumulative_update_seconds':x['cumulative_update_seconds']['mean']})
 print('REPORT='+str(report));print('RAW='+str(raw));print('PLOT='+str(plot));print('LEADERBOARD='+str(board))
if __name__=='__main__':main()
