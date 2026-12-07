"""Evaluate per-key likelihood evidence for revisions against memory baselines."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('event_runner',ROOT/'scripts/run_m08_event_confirm_memory_v01.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
spec2=importlib.util.spec_from_file_location('evidence_mem',ROOT/'architectures/experimental/revision_evidence_memory_v01.py');em=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(em)

def make_memory(method,cfg,profile):
 if method=='last_write':return base.mm.LastWriteRelationalMemory()
 if method=='brn_sparse_v11':return base.mm.AdaptiveSparseBayesianRelationalNeuronV11(1,cfg['subjects'],1,cfg['values'],profile['revision_probability'],profile['noise_probability'],.0005)
 if method=='event_confirm_threshold_2':return base.mm.EventDrivenRelationalNeuronV04(1,cfg['subjects'],1,2,cfg['event_memory']['evidence_window'])
 if method=='adaptive_event_v09':return base.mm.AdaptiveEventMemoryV09(1,cfg['subjects'],1,cfg['values'],cfg['event_memory']['evidence_window'],profile['revision_probability'],profile['noise_probability'],cfg['event_memory']['forgetting'])
 if method.startswith('revision_evidence_odds_'):
  odds=float(method.rsplit('_',1)[1]);return em.RevisionEvidenceMemoryV01(1,cfg['subjects'],1,cfg['values'],profile['revision_probability'],profile['noise_probability'],odds,cfg['event_memory']['evidence_window'])
 raise ValueError(method)
def run_episode(cfg,profile,method,events,queries):
 mem=make_memory(method,cfg,profile);t=time.perf_counter()
 for i,(key,val,_) in enumerate(events):
  e={'kind':'observe','context':0,'subject':key,'relation':0,'value':val}
  if method=='last_write':mem.observe(e)
  else:mem.step(e,i)
 upd=time.perf_counter()-t;pred=[]
 for key,_ in queries:
  e={'kind':'query','context':0,'subject':key,'relation':0};pred.append(mem.query(e) if method=='last_write' else mem.step(e,len(events)+key))
 return [int(p==target) for p,(_,target) in zip(pred,queries)],upd,mem.state_bytes_estimate()
def msd(x):return {'mean':statistics.mean(x),'sd':statistics.stdev(x),'per_seed':x}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_revision_evidence_memory_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text());out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform()},'summary':{},'paired':{},'episode_count':0}
 for profile in cfg['profiles']:
  per={m:{s:[] for s in cfg['seeds']} for m in cfg['methods']};cats={m:{k:[] for k in ('unchanged_clean','revised_clean','noisy_final','unseen')} for m in cfg['methods']};timing={m:[] for m in cfg['methods']};sizes={m:[] for m in cfg['methods']}
  for seed in cfg['seeds']:
   for ep in range(cfg['episodes_per_seed_profile']):
    events,queries,revised,noisy=base.episode(cfg,seed,ep,profile);seen={k for k,_,_ in events};out['episode_count']+=1
    for method in cfg['methods']:
     correct,secs,state=run_episode(cfg,profile,method,events,queries);per[method][seed].append(statistics.mean(correct));timing[method].append(secs);sizes[method].append(state)
     for (key,_),ok in zip(queries,correct):
      group='unseen' if key not in seen else 'noisy_final' if key in noisy else 'revised_clean' if key in revised else 'unchanged_clean';cats[method][group].append(ok)
  out['summary'][profile['name']]={}
  for method in cfg['methods']:
   seedmeans=[statistics.mean(per[method][s]) for s in cfg['seeds']];out['summary'][profile['name']][method]={'accuracy':msd(seedmeans),'update_seconds_per_episode_mean':statistics.mean(timing[method]),'state_bytes_mean':statistics.mean(sizes[method]),'categories':{k:{'n':len(v),'accuracy':statistics.mean(v) if v else None} for k,v in cats[method].items()}}
  lw={s:statistics.mean(per['last_write'][s]) for s in cfg['seeds']};out['paired'][profile['name']]={}
  for method in cfg['methods']:
   if method=='last_write':continue
   out['paired'][profile['name']][f'{method}_minus_last_write']=msd([statistics.mean(per[method][s])-lw[s] for s in cfg['seeds']])
 crit=cfg['criterion'];profile=crit['profile'];cand=crit['candidate'];baseline=crit['baseline'];target=crit['target_baseline'];cv=out['summary'][profile][cand]['accuracy']['per_seed'];bv=out['summary'][profile][baseline]['accuracy']['per_seed'];tv=out['summary'][profile][target]['accuracy']['per_seed'];gain=msd([x-y for x,y in zip(cv,bv)]);target_gap=statistics.mean([x-y for x,y in zip(cv,tv)]);wins=sum(x>0 for x in gain['per_seed']);out['criterion_check']={'candidate_minus_fixed_mean':gain['mean'],'positive_paired_seeds':wins,'candidate_minus_brn_mean':target_gap,'passed':gain['mean']>=crit['min_gain_over_fixed'] and wins>=crit['min_positive_seeds'] and target_gap>=-crit['max_gap_to_brn'],'predeclared':crit};out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
 stamp=time.strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps({'raw':raw.relative_to(ROOT).as_posix(),'criterion':out['criterion_check'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
