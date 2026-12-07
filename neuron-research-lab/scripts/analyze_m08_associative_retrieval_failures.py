"""Replay the associative test stream and split BRN/last-write retrieval errors."""
from __future__ import annotations
import importlib.util,json,random,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('assoc_runner',ROOT/'scripts/run_m08_brn_associative_confidence_v01.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
spec2=importlib.util.spec_from_file_location('confidence_runner',ROOT/'scripts/run_m08_brn_confidence_copy_v01.py');r=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(r)
RAW=ROOT/'results/raw/M08-BRN-ASSOCIATIVE-CONFIDENCE-V01_20261204_122954.json'

def main():
 d=json.loads(RAW.read_text(encoding='utf-8'));cfg=d['config'];groups={k:{'brn':[],'last_write':[]} for k in ('unseen','seen_no_revision','revised','noisy_final')};conf_bins=[[] for _ in range(10)];nqueries=0
 for seed in cfg['seeds']:
  for ep in range(cfg['test_episodes']):
   events,queries=a.generate_association_episode(cfg,seed+200000,ep,cfg['noise_rates']);rng=random.Random(seed*902117+ep+200000);qs=rng.sample(queries,cfg['test_queries_per_episode']);seen=set();revised=set();last_event={}
   # Reconstruct latent-state chronology and annotate whether each key's most
   # recent event was an actual observation corruption or a valid emission.
   # The generator is replayed with identical seeds; to label event semantics,
   # reproduce its transition process from its deterministic stream.
   genrng=random.Random((seed+200000)*780011+ep*31);truth=[genrng.randrange(cfg['values']) for _ in range(cfg['subjects'])];annot=[];n=cfg['updates_per_episode'];switch=int(n*cfg['switch_fraction']);prev=[None]*cfg['subjects'];
   for t in range(n):
    key=genrng.randrange(cfg['subjects']);noise=cfg['noise_rates'][0] if t<switch else cfg['noise_rates'][1];u=genrng.random();was_revision=False;was_noise=False
    if u<cfg['revision_probability']:
     old=truth[key];new=genrng.randrange(cfg['values']-1);new+=int(new>=old);truth[key]=new;observed=new;was_revision=True;revised.add(key)
    elif u<cfg['revision_probability']+noise:
     observed=genrng.randrange(cfg['values']-1);observed+=int(observed>=truth[key]);was_noise=True
    else:observed=truth[key]
    annot.append((0,key,0,observed));seen.add(key);last_event[key]=(was_noise,was_revision,t)
   if [(x[1],x[3]) for x in annot]!=[(int(x['subject']),int(x['value'])) for x in events]:raise AssertionError('generator replay mismatch')
   brn=r.b.AdaptiveSparseBayesianRelationalNeuronV11(1,cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step']);lw=r.b.LastWriteRelationalMemory()
   for t,(c,k,rel,v) in enumerate(annot):
    row={'kind':'observe','context':c,'subject':k,'relation':rel,'value':v};brn.step(row,t);lw.observe(row)
   for q in qs:
    key=q['subject'];row={'kind':'query','context':0,'subject':key,'relation':0};bp=brn.step(row,n);lp=lw.query(row);truthval=q['target'];category='unseen' if key not in seen else 'revised' if key in revised else 'seen_no_revision'
    if key in last_event and last_event[key][0]:category='noisy_final'
    groups[category]['brn'].append(int(bp==truthval));groups[category]['last_write'].append(int(lp==truthval));nqueries+=1
    if bp is not None:
     idx=brn._index(row);c=float(brn.p1[idx] if bp+1==brn.top1[idx] else brn.p2[idx] if bp+1==brn.top2[idx] else brn._per_residual(idx));conf_bins[min(9,int(c*10))].append(int(bp==truthval))
 out={'experiment':'M08-BRN-ASSOCIATIVE-CONFIDENCE-V01','source_raw':RAW.relative_to(ROOT).as_posix(),'queries':nqueries,'groups':{},'overall':{},'confidence_bins':[]}
 for name,z in groups.items():
  if not z['brn']:continue
  out['groups'][name]={'n':len(z['brn']),'brn_accuracy':statistics.mean(z['brn']),'last_write_accuracy':statistics.mean(z['last_write']),'paired_brn_minus_last_write':statistics.mean([x-y for x,y in zip(z['brn'],z['last_write'])])}
 for m in ('brn','last_write'):
  vals=[v for cat in groups.values() for v in cat[m]];out['overall'][m]=statistics.mean(vals)
 for i,vals in enumerate(conf_bins):
  if vals:out['confidence_bins'].append({'lower':i/10,'upper':(i+1)/10,'n':len(vals),'brn_retrieval_accuracy':statistics.mean(vals)})
 out['seed_block']=cfg['seeds'];out['interpretation']='Unseen queries test coverage (neither memory can know unseen key values). Noisy-final keys isolate whether the most recent event was corrupt. Revised keys include a true change at least once.'
 path=ROOT/'results/processed/M08-BRN-ASSOCIATIVE-RETRIEVAL-DIAGNOSTIC.json';path.write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
