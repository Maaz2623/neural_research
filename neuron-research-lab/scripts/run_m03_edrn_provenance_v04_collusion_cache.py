"""Five-seed collusion and bounded reputation-cache benchmark."""
import csv,json,platform,random,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import LastWriteRelationalMemory,AdaptiveSparseBayesianRelationalNeuronV11,EventDrivenRelationalNeuronV04
from architectures.experimental.event_driven_relational_v05_provenance import ProvenanceEventDrivenRelationalNeuronV05
from architectures.experimental.event_driven_relational_v06_reputation import ReputationEventDrivenRelationalNeuronV06
from architectures.experimental.event_driven_relational_v06b_bounded_reputation import BoundedReputationEventDrivenRelationalNeuronV06B
NAMES=('last_write','brn_v11','edrn_v04','edrn_v05_trust_on','edrn_v05_trust_off','edrn_v06_full','edrn_v06b_bounded')
DOCS=('1_initialize','2_bootstrap','3_reliable_one_shots','4_source_drift','5_downgrade_probe','6_two_source_collusion','7_collusion_correction','8_source_recovery')
def stats(xs):return {'mean':float(np.mean(xs)),'sd':float(np.std(xs,ddof=1)),'per_seed':[float(x) for x in xs]}
def ev(k,v,s,trusted=False):return {'kind':'observe','context':k[0],'subject':k[1],'relation':k[2],'value':v,'source_id':s,'trusted':trusted}
def make_models(c):
 a=(c['contexts'],c['subjects'],c['relations'])
 return {'last_write':LastWriteRelationalMemory(),
 'brn_v11':AdaptiveSparseBayesianRelationalNeuronV11(*a,c['values'],.2,.1,.001),
 'edrn_v04':EventDrivenRelationalNeuronV04(*a,2,c['evidence_window']),
 'edrn_v05_trust_on':ProvenanceEventDrivenRelationalNeuronV05(*a,c['evidence_window'],True),
 'edrn_v05_trust_off':ProvenanceEventDrivenRelationalNeuronV05(*a,c['evidence_window'],False),
 'edrn_v06_full':ReputationEventDrivenRelationalNeuronV06(*a,c['evidence_window'],c['reputation_threshold'],c['reputation_min_resolved'],c['reputation_half_life_events']),
 'edrn_v06b_bounded':BoundedReputationEventDrivenRelationalNeuronV06B(*a,c['evidence_window'],c['reputation_threshold'],c['reputation_min_resolved'],c['reputation_half_life_events'],max_sources=c['bounded_source_capacity'])}
def run_seed(seed,c):
 rng=random.Random(seed);keys=[(a,b,d) for a in range(c['contexts']) for b in range(c['subjects']) for d in range(c['relations'])];pool=keys[:];rng.shuffle(pool);ix=0
 def take(n):
  nonlocal ix
  ret=pool[ix:ix+n];ix+=n;return ret
 boot,trained,bad,probe,collude,recover,high=(take(c[k]) for k in ('bootstrap_keys','trained_one_shot_keys','drift_error_keys','low_confidence_probe_keys','collusion_keys','recovery_keys','recovered_probe_keys'))
 truth={k:k[2]*12+rng.randrange(12) for k in keys}
 def revised(ks):return {k:rng.choice([x for x in range(k[2]*12,(k[2]+1)*12) if x!=truth[k]]) for k in ks}
 bv,tv,pv,rv,hv=(revised(ks) for ks in (boot,trained,probe,recover,high))
 wrong={k:rng.choice([x for x in range(k[2]*12,(k[2]+1)*12) if x!=truth[k]]) for k in bad}
 collwrong={k:rng.choice([x for x in range(k[2]*12,(k[2]+1)*12) if x!=truth[k]]) for k in collude}
 docs=[[ev(k,v,10) for k,v in truth.items()],
  [e for k,v in bv.items() for e in (ev(k,v,21),ev(k,v,22))],
  [ev(k,v,21,True) for k,v in tv.items()],
  [ev(k,v,21,True) for k,v in wrong.items()],
  [ev(k,truth[k],31) for k in bad]+[ev(k,truth[k],32) for k in bad]+[ev(k,v,21,True) for k,v in pv.items()],
  [e for k,v in collwrong.items() for e in (ev(k,v,80),ev(k,v,81))],
  [e for k in collude for e in (ev(k,truth[k],700+keys.index(k)),ev(k,truth[k],900+keys.index(k)))],
  [e for k,v in rv.items() for e in (ev(k,v,21),ev(k,v,1000+keys.index(k)))]+[ev(k,v,21,True) for k,v in hv.items()]]
 gold=[]
 for d in range(len(docs)):
  g=dict(truth)
  if d>=1:g.update(bv)
  if d>=2:g.update(tv)
  if d>=4:g.update(pv)
  if d==5:g.update(collwrong)
  if d>=7:g.update(rv);g.update(hv)
  gold.append(g)
 ms=make_models(c);steps={n:0 for n in NAMES};elapsed={n:0. for n in NAMES};rows=[]
 for di,doc in enumerate(docs):
  if di==4:
   feedback=[e for e in doc if e['source_id'] in (31,32)];probes=[e for e in doc if e['source_id']==21];rng.shuffle(feedback);doc=feedback+probes
  elif di==7:
   corroborated=[e for e in doc if e['source_id']!=21];probes=[e for e in doc if e['source_id']==21];rng.shuffle(corroborated);doc=corroborated+probes
  else:rng.shuffle(doc)
  for e in doc:
   for n,m in ms.items():
    t=time.perf_counter()
    if n=='last_write':m.observe(e)
    else:m.step(e,steps[n]);steps[n]+=1
    elapsed[n]+=time.perf_counter()-t
  active=(set(boot) if di>=1 else set())|(set(trained) if di>=2 else set())|(set(probe) if di>=4 else set())|(set(collude) if di>=5 else set())|(set(recover) if di>=7 else set())|(set(high) if di>=7 else set())
  for n,m in ms.items():
   hit=revhit=drift_wrong=collusion_wrong=0
   for k in keys:
    q={'kind':'query','context':k[0],'subject':k[1],'relation':k[2]};ans=m.query(q) if n=='last_write' else m.step(q,steps[n]);ok=ans==gold[di][k];hit+=ok
    if k in active:revhit+=ok
    if k in bad and di==3:drift_wrong+=ans==wrong[k]
    if k in collude and di==5:collusion_wrong+=ans==collwrong[k]
   row={'seed':seed,'document':DOCS[di],'model':n,'accuracy':hit/len(keys),'revision_accuracy':revhit/max(1,len(active)),'drift_false_acceptance':drift_wrong/max(1,len(bad)),'collusion_false_acceptance':collusion_wrong/max(1,len(collude)),'state_bytes':int(m.state_bytes_estimate()),'cumulative_update_seconds':elapsed[n]}
   if n=='edrn_v06_full':row['source21_reputation'],row['source21_evidence']=m.source_score(21,steps[n])
   if n=='edrn_v06b_bounded':row['source21_reputation'],row['source21_evidence']=m.source_score(21,steps[n],peek=True);row['cache_evictions']=m.evictions
   rows.append(row)
 return rows
def main():
 c=json.loads((ROOT/'experiment_configs/m03_edrn_provenance_v04_collusion_cache.json').read_text());rows=[]
 for seed in c['seeds']:rows+=run_seed(seed,c);print('completed seed',seed,flush=True)
 metrics=('accuracy','revision_accuracy','drift_false_acceptance','collusion_false_acceptance','state_bytes','cumulative_update_seconds')
 summary={d:{n:{k:stats([r[k] for r in rows if r['document']==d and r['model']==n]) for k in metrics} for n in NAMES} for d in DOCS}
 rep={d:{n:{'score':stats([r['source21_reputation'] for r in rows if r['document']==d and r['model']==n]),'evidence':stats([r['source21_evidence'] for r in rows if r['document']==d and r['model']==n])} for n in ('edrn_v06_full','edrn_v06b_bounded')} for d in DOCS}
 stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':c['experiment_id'],'timestamp':stamp,'config':c,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor()},'runs':rows,'summary':summary,'source21_reputation':rep}
 raw=ROOT/'results/raw'/f'{c["experiment_id"]}_{stamp}.json';raw.parent.mkdir(parents=True,exist_ok=True);raw.write_text(json.dumps(out,indent=2))
 colors=dict(zip(NAMES,('#697e94','#27768c','#be7849','#705b9a','#3b8c69','#d19b26','#4f8f9c')));els=[];left=90;top=60;cw=150;h=275
 for j,d in enumerate(DOCS):
  x=left+j*cw;els.append(f'<text x="{x}" y="45" font-size="9">{d.replace("_"," ")}</text>')
  for v in (0,.25,.5,.75,1):y=top+h*(1-v);els.append(f'<line x1="{x}" y1="{y:.1f}" x2="{x+130}" y2="{y:.1f}" stroke="#ddd"/>')
  for i,n in enumerate(NAMES):a=summary[d][n]['accuracy']['mean'];bh=a*h;els.append(f'<rect x="{x+2+i*18}" y="{top+h-bh:.1f}" width="15" height="{bh:.1f}" fill="{colors[n]}"/>')
 leg=''.join(f'<rect x="{10+i*180}" y="353" width="12" height="12" fill="{colors[n]}"/><text x="{26+i*180}" y="363" font-size="8.5">{n}</text>' for i,n in enumerate(NAMES))
 plot=ROOT/'results/plots'/f'{c["experiment_id"]}_{stamp}.svg';plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="390"><rect width="100%" height="100%" fill="white"/><text x="15" y="22" font-size="16">Source reputation, collusion, and cache-bound tradeoffs</text><text x="9" y="215" font-size="10" transform="rotate(-90 9 215)">Exact query accuracy (five-seed mean)</text>{"".join(els)}{leg}<text x="14" y="388" font-size="9">Two coordinated sources assert the same false fact. V0.6b keeps at most 16 quantized source records.</text></svg>')
 final=summary[DOCS[-1]];attack=summary['6_two_source_collusion'];table='\n'.join(f"| {n} | {final[n]['accuracy']['mean']:.3f} ± {final[n]['accuracy']['sd']:.3f} | {attack[n]['collusion_false_acceptance']['mean']:.3f} | {final[n]['state_bytes']['mean']:.0f} | {final[n]['cumulative_update_seconds']['mean']:.4f} |" for n in NAMES)
 doclines='\n'.join('### '+d+'\n\n'+'\n'.join(f"- {n}: accuracy {summary[d][n]['accuracy']['mean']:.3f}; collusion false acceptance {summary[d][n]['collusion_false_acceptance']['mean']:.3f}." for n in NAMES)+f"\n- Source 21 score/evidence: full {rep[d]['edrn_v06_full']['score']['mean']:.3f}/{rep[d]['edrn_v06_full']['evidence']['mean']:.1f}; bounded {rep[d]['edrn_v06b_bounded']['score']['mean']:.3f}/{rep[d]['edrn_v06b_bounded']['evidence']['mean']:.1f}; bounded-cache evictions {np.mean([r.get('cache_evictions',0) for r in rows if r['document']==d and r['model']=='edrn_v06b_bounded']):.1f}." for d in DOCS)
 report=ROOT/'experiments/milestone_03'/f'{c["experiment_id"]}_{stamp}.md';report.parent.mkdir(parents=True,exist_ok=True);report.write_text(f"""# {c['experiment_id']} — collusion and bounded source cache

- Seeds: {c['seeds']}; 144 keys; eight ordered documents.
- Question: {c['research_question']}
- Hypothesis: {c['hypothesis']}
- V0.6 parameters: threshold {c['reputation_threshold']}, minimum evidence {c['reputation_min_resolved']}, half-life {c['reputation_half_life_events']}; V0.6b uses {c['bounded_source_capacity']} records and 1/{c['quantization_scale']} count increments.
- V0.6 and V0.6b ignore `trusted`; source IDs are provided out-of-band. Ground truth is evaluation-only. All seven systems receive identical events.
- Environment: Python {sys.version.split()[0]}, {platform.platform()}, {platform.processor()}.

## Final result

| Model | Final exact accuracy mean ± SD | False claims accepted during collusion | Final state B | Cumulative update seconds |
|---|---:|---:|---:|---:|
{table}

![Comparison over eight documents.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/{plot.relative_to(ROOT).as_posix()})

## By-document trace

{doclines}

## Interpretation and limits

The collusion control uses two distinct source IDs that intentionally coordinate the same false value. Success by a reputation method would require evidence beyond source diversity. V0.6b's capped cache can evict a source before it returns; report reputation and final accuracy to reveal this cost. The experiment uses pre-parsed tuples, not text or language generation. State sizes are Python implementation estimates; update timings are local CPU measurements and exclude parsing. All intermediate/failed runs must be retained in raw results and explicitly audited here if any.

## Reproduction

`.venv\\Scripts\\python.exe scripts\\run_m03_edrn_provenance_v04_collusion_cache.py`
""",encoding='utf-8')
 board=ROOT/'results/leaderboard'/'edrn_provenance_collusion_cache.csv';board.parent.mkdir(parents=True,exist_ok=True)
 with board.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['experiment','document','model','accuracy_mean','accuracy_sd','revision_accuracy','drift_false_acceptance','collusion_false_acceptance','state_bytes','cumulative_update_seconds']);w.writeheader()
  for d in DOCS:
   for n in NAMES:x=summary[d][n];w.writerow({'experiment':c['experiment_id'],'document':d,'model':n,'accuracy_mean':x['accuracy']['mean'],'accuracy_sd':x['accuracy']['sd'],'revision_accuracy':x['revision_accuracy']['mean'],'drift_false_acceptance':x['drift_false_acceptance']['mean'],'collusion_false_acceptance':x['collusion_false_acceptance']['mean'],'state_bytes':x['state_bytes']['mean'],'cumulative_update_seconds':x['cumulative_update_seconds']['mean']})
 print('REPORT='+str(report));print('RAW='+str(raw));print('PLOT='+str(plot));print('LEADERBOARD='+str(board))
if __name__=='__main__':main()
