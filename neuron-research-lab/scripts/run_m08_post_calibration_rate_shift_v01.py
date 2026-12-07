"""Frozen-vs-online parameter adaptation under controlled exclusive-event shifts."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time,os,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
brn=load('brn',Path('architectures/experimental/event_driven_relational_v02.py'))
joint=load('joint',Path('architectures/experimental/exclusive_event_posterior_memory_v02.py'))

def key_draw(rng,cfg,sampling):
 if sampling['distribution']=='uniform':return rng.randrange(cfg['subjects'])
 return rng.choices(range(cfg['subjects']),weights=[(k+1)**(-sampling['alpha']) for k in range(cfg['subjects'])],k=1)[0]
def generate_static(cfg,seed,ep,r,n,sampling):
 rng=random.Random(seed*891011+ep*37);truth=[rng.randrange(cfg['values']) for _ in range(cfg['subjects'])];events=[]
 for _ in range(512):
  k=key_draw(rng,cfg,sampling);u=rng.random()
  if u<r:
   old=truth[k];z=rng.randrange(cfg['values']-1);y=z+int(z>=old);truth[k]=y
  elif u<r+n:
   z=rng.randrange(cfg['values']-1);y=z+int(z>=truth[k])
  else:y=truth[k]
  events.append((k,y))
 return events
def generate_shift(cfg,seed,ep,shift,sampling):
 rng=random.Random(seed*891011+ep*37);truth=[rng.randrange(cfg['values']) for _ in range(cfg['subjects'])];events=[];snapshots={}
 total=2*cfg['phase_updates'];checkpoints=set(cfg['checkpoints'])
 for i in range(total):
  r=shift['pre_revision'] if i<cfg['phase_updates'] else shift['post_revision'];n=shift['pre_noise'] if i<cfg['phase_updates'] else shift['post_noise']
  k=key_draw(rng,cfg,sampling);u=rng.random()
  if u<r:
   old=truth[k];z=rng.randrange(cfg['values']-1);y=z+int(z>=old);truth[k]=y
  elif u<r+n:
   z=rng.randrange(cfg['values']-1);y=z+int(z>=truth[k])
  else:y=truth[k]
  events.append((k,y))
  if i+1 in checkpoints:snapshots[i+1]=list(enumerate(truth))
 return events,snapshots

def moments(V,r,n):
 c=1-r-n;a=r/(V-1);b=n/(V-1);t=(r+n)/(V-1)
 q1=c*c+(V-1)*(a*c+b*t);wy=(1-r)*c+r*t;wo=a*c+(1-r+(V-2)*a)*t
 return q1,c*wy+(V-1)*(a*wy+b*wo)
def estimate_rates(cfg,events,step=.004):
 V=cfg['values']
 # Calibration episodes restart latent state, so never form lag pairs across
 # episode boundaries. Online adaptation passes one continuous event stream.
 streams=events if events and isinstance(events[0],list) else [events]
 counts={1:[0,0],2:[0,0]}
 for stream in streams:
  seq=[[] for _ in range(cfg['subjects'])]
  for k,y in stream:seq[k].append(y)
  for x in seq:
   for lag in (1,2):
    pairs=len(x)-lag
    if pairs>0:counts[lag][0]+=sum(x[i]==x[i+lag] for i in range(pairs));counts[lag][1]+=pairs
 if counts[1][1]<20 or counts[2][1]<10:return None
 q1=counts[1][0]/counts[1][1];q2=counts[2][0]/counts[2][1];best=(float('inf'),None,None)
 for ri in range(1,int(.8/step)+1):
  r=ri*step
  for ni in range(1,int((.95-r)/step)+1):
   n=ni*step;a,b=moments(V,r,n);loss=(a-q1)**2+(b-q2)**2
   if loss<best[0]:best=(loss,r,n)
 return {'revision_probability':best[1],'noise_probability':best[2],'lag1_pairs':counts[1][1],'lag2_pairs':counts[2][1]}
def build(method,cfg,pre,est):
 args=(1,cfg['subjects'],1,cfg['values']);r=pre['pre_revision'];n=pre['pre_noise']
 if method=='last_write':return brn.LastWriteRelationalMemory()
 if method=='brn_oracle_initial':return brn.SparseBayesianRelationalNeuronV10(*args,r,n)
 if method in ('brn_frozen_estimated','brn_online_estimated_v11'):return brn.AdaptiveSparseBayesianRelationalNeuronV11(*args,est['revision_probability'],est['noise_probability'],.0005) if method=='brn_online_estimated_v11' else brn.SparseBayesianRelationalNeuronV10(*args,est['revision_probability'],est['noise_probability'])
 if method in ('top2_frozen_estimated','top2_online_estimated'):return joint.CompressedExclusiveEventPosteriorMemoryV01(*args,est['revision_probability'],est['noise_probability'],2)
 if method in ('top2_oracle_initial','top2_oracle_phase'):return joint.CompressedExclusiveEventPosteriorMemoryV01(*args,r,n,2)
 if method=='joint_exact_oracle_phase':return joint.ExclusiveEventPosteriorMemoryV02(*args,r,n)
 raise ValueError(method)
def set_rates(mem,r,n):
 if hasattr(mem,'revision_probability'): # BRN online only exposes revision as a fixed constructor field.
  mem.revision_probability=r
 if hasattr(mem,'p_revision'):mem.p_revision=r
 if hasattr(mem,'p_noise'):mem.p_noise=n
 if hasattr(mem,'p_repeat'):mem.p_repeat=1-r-n
 if hasattr(mem,'r'):mem.r=r
 if hasattr(mem,'n'):mem.n=n
 if hasattr(mem,'c'):mem.c=1-r-n
 if hasattr(mem,'rev'):mem.rev=r/(mem.values-1)
 if hasattr(mem,'noise'):mem.noise=n/(mem.values-1)
 if hasattr(mem,'p_repeat'):mem.p_repeat=1-r-n

def evaluate(cfg,shift,est,method,events,snapshots):
 mem=build(method,cfg,shift,est);history=[];checkpoint_scores={};online_rates={};states=[]
 interval=cfg['online_update_interval'];window=cfg['online_window_updates'];phase=cfg['phase_updates']
 for i,(k,y) in enumerate(events):
  if i==phase and method in ('top2_oracle_phase','joint_exact_oracle_phase'):set_rates(mem,shift['post_revision'],shift['post_noise'])
  e={'kind':'observe','context':0,'subject':k,'relation':0,'value':y}
  mem.observe(e) if method=='last_write' else mem.step(e,i)
  history.append((k,y))
  if method=='top2_online_estimated' and (i+1)%interval==0:
   window_events=history[-window:];rates=estimate_rates(cfg,window_events,step=.01)
   if rates:
    set_rates(mem,rates['revision_probability'],rates['noise_probability'])
    online_rates[i+1]=rates
  if i+1 in cfg['checkpoints']:
   truth=snapshots[i+1];seen={key for key,_ in history};correct=[];seen_correct=[]
   for key,target in truth:
    q={'kind':'query','context':0,'subject':key,'relation':0};pred=mem.query(q) if method=='last_write' else mem.step(q,i+1+key)
    ok=int(pred==target);correct.append(ok)
    if key in seen:seen_correct.append(ok)
   checkpoint_scores[i+1]={'accuracy':statistics.mean(correct),'seen_accuracy':statistics.mean(seen_correct) if seen_correct else None,'coverage':len(seen)/cfg['subjects']}
 states.append(mem.state_bytes_estimate())
 return checkpoint_scores,online_rates,statistics.mean(states)
def stat(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs),'per_seed':xs}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_post_calibration_rate_shift_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text())
 out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'execution':'CPU only'},'calibration':{},'summary':{},'online_rate_estimates':{},'paired':{}}
 # Calibration pools are separate and keyed by access plus initial rate pair.
 cal={}
 for sampling in cfg['key_sampling']:
  for shift in cfg['shifts']:
   key=sampling['name']+'__'+str(shift['pre_revision'])+'__'+str(shift['pre_noise'])
   if key not in cal:
    pool=[generate_static(cfg,s,e,shift['pre_revision'],shift['pre_noise'],sampling) for s in cfg['calibration_seeds'] for e in range(cfg['calibration_episodes_per_seed'])]
    rates=estimate_rates(cfg,pool,step=.004);cal[key]=rates
    out['calibration'][key]={'true_pre_rates':{'revision_probability':shift['pre_revision'],'noise_probability':shift['pre_noise']},'estimated_pre_rates':rates}
 for sampling in cfg['key_sampling']:
  for shift in cfg['shifts']:
   cond=sampling['name']+'__'+shift['name'];ck=sampling['name']+'__'+str(shift['pre_revision'])+'__'+str(shift['pre_noise']);est=cal[ck]
   names=cfg['methods'];store={m:{cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoints']} for m in names};seenstore={m:{cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoints']} for m in names};cov={cp:{s:[] for s in cfg['evaluation_seeds']} for cp in cfg['checkpoints']};ratesout={}
   timing={m:[] for m in names};states={m:[] for m in names}
   for seed in cfg['evaluation_seeds']:
    for ep in range(cfg['evaluation_episodes_per_seed_condition']):
     events,snapshots=generate_shift(cfg,seed,ep,shift,sampling)
     for m in names:
      t=time.perf_counter();scores,onlinerates,state=evaluate(cfg,shift,est,m,events,snapshots);elapsed=time.perf_counter()-t
      timing[m].append(elapsed/len(events));states[m].append(state)
      for cp,val in scores.items():
       if m=='last_write':cov[cp][seed].append(val['coverage'])
       store[m][cp][seed].append(val['accuracy']);seenstore[m][cp][seed].append(val['seen_accuracy'])
      if m=='top2_online_estimated':
       for cp in onlinerates:
        ratesout.setdefault(str(cp),{'revision':[],'noise':[]})
        ratesout[str(cp)]['revision'].append(onlinerates[cp]['revision_probability']);ratesout[str(cp)]['noise'].append(onlinerates[cp]['noise_probability'])
   out['online_rate_estimates'][cond]={k:{'revision_mean':statistics.mean(v['revision']),'noise_mean':statistics.mean(v['noise'])} for k,v in ratesout.items()}
   out['summary'][cond]={}
   for m in names:
    out['summary'][cond][m]={}
    for cp in cfg['checkpoints']:
     out['summary'][cond][m][str(cp)]={'accuracy':stat([statistics.mean(store[m][cp][s]) for s in cfg['evaluation_seeds']]),'seen_accuracy':stat([statistics.mean(seenstore[m][cp][s]) for s in cfg['evaluation_seeds']]),'coverage_mean':statistics.mean([statistics.mean(cov[cp][s]) for s in cfg['evaluation_seeds']])}
    out['summary'][cond][m]['median_seconds_per_episode']=statistics.median(timing[m]);out['summary'][cond][m]['state_bytes_mean']=statistics.mean(states[m])
   out['paired'][cond]={}
   for cp in cfg['checkpoints']:
    keycp=str(cp);out['paired'][cond][keycp]={}
    for m in ('top2_frozen_estimated','top2_online_estimated','top2_oracle_initial','joint_exact_oracle_phase'):
     out['paired'][cond][keycp][m+'_minus_top2_oracle_phase']=stat([statistics.mean(store[m][cp][s])-statistics.mean(store['top2_oracle_phase'][cp][s]) for s in cfg['evaluation_seeds']])
    out['paired'][cond][keycp]['top2_online_minus_frozen']=stat([statistics.mean(store['top2_online_estimated'][cp][s])-statistics.mean(store['top2_frozen_estimated'][cp][s]) for s in cfg['evaluation_seeds']])
 c=cfg['predeclared_criteria'];late=str(c['late_checkpoint']);pre=str(cfg['phase_updates']);within=0;gain=0;pre_reg=[]
 for cond,methods in out['summary'].items():
  exact_delta=methods['top2_online_estimated'][late]['accuracy']['mean']-methods['top2_oracle_phase'][late]['accuracy']['mean']
  frozen_delta=methods['top2_online_estimated'][late]['accuracy']['mean']-methods['top2_frozen_estimated'][late]['accuracy']['mean']
  within+=int(exact_delta>=-c['max_accuracy_gap_to_phase_oracle']);gain+=int(frozen_delta>=c['min_late_gain_over_frozen'])
  pre_reg.append(methods['top2_online_estimated'][pre]['accuracy']['mean']-methods['top2_frozen_estimated'][pre]['accuracy']['mean'])
 rate_ok=0
 for cond,rates in out['online_rate_estimates'].items():
  shift=next(s for s in cfg['shifts'] if cond.endswith(s['name']))
  final=rates.get(str(cfg['phase_updates']*2),{})
  if final and abs(final['revision_mean']-shift['post_revision'])<=.05 and abs(final['noise_mean']-shift['post_noise'])<=.05:rate_ok+=1
 out['criterion_check']={'conditions_within_2pp_of_phase_oracle':within,'conditions_with_at_least_1pp_gain_over_frozen':gain,'conditions_with_final_online_rates_within_0_05':rate_ok,'pre_shift_online_minus_frozen_mean':statistics.mean(pre_reg),'passed':within>=c['min_conditions_within_2pp_of_phase_oracle'] and gain>=c['min_conditions_with_1pp_online_gain'] and rate_ok>=c['min_conditions_post_rate_error_within_0_05'] and statistics.mean(pre_reg)>=-c['max_pre_shift_regression_vs_frozen'],'predeclared':c}
 out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
 compact={'raw':path.relative_to(ROOT).as_posix(),'criteria':out['criterion_check'],'calibration':out['calibration'],'online_rates':out['online_rate_estimates'],'final_accuracy':{cond:{m:round(out['summary'][cond][m][str(cfg['predeclared_criteria']['late_checkpoint'])]['accuracy']['mean'],5) for m in names} for cond in out['summary']}}
 print(json.dumps(compact,indent=2))
if __name__=='__main__':main()
