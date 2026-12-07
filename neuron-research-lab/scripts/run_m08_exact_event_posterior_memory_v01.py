"""Paired comparison of exact event posterior and relational memory baselines."""
from __future__ import annotations
import argparse, importlib.util, json, platform, statistics, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('event_runner',ROOT/'scripts/run_m08_event_confirm_memory_v01.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
spec=importlib.util.spec_from_file_location('exact_mem',ROOT/'architectures/experimental/exact_event_posterior_memory_v01.py')
exact=importlib.util.module_from_spec(spec);spec.loader.exec_module(exact)
spec=importlib.util.spec_from_file_location('brn_module',ROOT/'architectures/experimental/event_driven_relational_v02.py')
brn=importlib.util.module_from_spec(spec);spec.loader.exec_module(brn)

def make(method,cfg,p):
    if method=='last_write': return brn.LastWriteRelationalMemory()
    if method=='brn_known_rate_v10': return brn.SparseBayesianRelationalNeuronV10(1,cfg['subjects'],1,cfg['values'],p['revision_probability'],p['noise_probability'])
    if method=='brn_online_rate_v11': return brn.AdaptiveSparseBayesianRelationalNeuronV11(1,cfg['subjects'],1,cfg['values'],p['revision_probability'],p['noise_probability'],.0005)
    if method=='event_confirm_threshold_2': return brn.EventDrivenRelationalNeuronV04(1,cfg['subjects'],1,2,512)
    if method=='exact_event_posterior_v01': return exact.ExactEventPosteriorMemoryV01(1,cfg['subjects'],1,cfg['values'],p['revision_probability'],p['noise_probability'])
    raise ValueError(method)

def run(cfg,p,m,events,queries):
    mem=make(m,cfg,p);t=time.perf_counter()
    for i,(key,value,_) in enumerate(events):
        e={'kind':'observe','context':0,'subject':key,'relation':0,'value':value}
        if m=='last_write': mem.observe(e)
        else: mem.step(e,i)
    elapsed=time.perf_counter()-t;ok=[]
    for key,target in queries:
        e={'kind':'query','context':0,'subject':key,'relation':0}
        pred=mem.query(e) if m=='last_write' else mem.step(e,len(events)+key)
        ok.append(int(pred==target))
    return statistics.mean(ok),elapsed,mem.state_bytes_estimate()

def stats(xs): return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs),'per_seed':xs}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_exact_event_posterior_memory_v01.json')
    cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
    out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform()},'summary':{},'paired':{},'episodes':0}
    for p in cfg['profiles']:
        scores={m:{s:[] for s in cfg['seeds']} for m in cfg['methods']};times={m:[] for m in cfg['methods']};sizes={m:[] for m in cfg['methods']}
        for seed in cfg['seeds']:
            for ep in range(cfg['episodes_per_seed_profile']):
                events,queries,_,_=base.episode(cfg,seed,ep,p);out['episodes']+=1
                for m in cfg['methods']:
                    acc,elapsed,size=run(cfg,p,m,events,queries)
                    scores[m][seed].append(acc);times[m].append(elapsed);sizes[m].append(size)
        out['summary'][p['name']]={}
        for m in cfg['methods']:
            out['summary'][p['name']][m]={'accuracy':stats([statistics.mean(scores[m][s]) for s in cfg['seeds']]),'update_seconds_per_episode_mean':statistics.mean(times[m]),'state_bytes_mean':statistics.mean(sizes[m])}
        out['paired'][p['name']]={}
        for m in cfg['methods']:
            if m=='last_write':continue
            out['paired'][p['name']][m+'_minus_last_write']=stats([statistics.mean(scores[m][s])-statistics.mean(scores['last_write'][s]) for s in cfg['seeds']])
        for m in cfg['methods']:
            if m=='last_write':continue
            out['paired'][p['name']][m+'_minus_brn_known_rate_v10']=stats([statistics.mean(scores[m][s])-statistics.mean(scores['brn_known_rate_v10'][s]) for s in cfg['seeds']])
    crit=cfg['criterion'];p=crit['profile'];cand=crit['candidate'];base_m=crit['baseline'];diff=out['paired'][p][cand+'_minus_'+base_m];guard=out['summary'][crit['guard_profile']][cand]['accuracy']['mean']-out['summary'][crit['guard_profile']][base_m]['accuracy']['mean']
    out['criterion_check']={'candidate_minus_brn_mean':diff['mean'],'positive_paired_seeds':sum(x>0 for x in diff['per_seed']),'guard_profile_gain':guard,'passed':diff['mean']>=crit['min_gain'] and sum(x>0 for x in diff['per_seed'])>=crit['min_positive_seeds'] and guard>=-crit['max_guard_regression'],'predeclared':crit}
    out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'criterion_check':out['criterion_check'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
