"""Fresh confirmation and compression sweep for event-posterior memory."""
from __future__ import annotations
import argparse,importlib.util,json,platform,statistics,sys,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,ROOT/path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
base=load('event_runner',Path('scripts/run_m08_event_confirm_memory_v01.py'))
brn=load('brn_module',Path('architectures/experimental/event_driven_relational_v02.py'))
exact=load('exact_module',Path('architectures/experimental/exact_event_posterior_memory_v01.py'))
comp=load('compressed_module',Path('architectures/experimental/compressed_event_posterior_memory_v02.py'))

def reference_check():
    """Independent matrix-form recurrence vs production exact-filter state."""
    r,n,v=.17,.23,4;observations=[2,1,2,0,0,3,2]
    mem=exact.ExactEventPosteriorMemoryV01(1,1,1,v,r,n)
    state=[1/v]*v
    for t,y in enumerate(observations):
        event={'kind':'observe','context':0,'subject':0,'relation':0,'value':y};mem.step(event,t)
        if t==0:
            state=[state[z]*((1-n) if z==y else n/(v-1)) for z in range(v)]
        else:
            predicted=[]
            for z in range(v):
                predicted.append(sum(state[u]*((1-r) if u==z else r/(v-1)) for u in range(v)))
            state=[predicted[z]*((1-n) if z==y else n/(v-1)) for z in range(v)]
        norm=sum(state);state=[x/norm for x in state]
        actual=list(mem.posterior[:v])
        if max(abs(a-b) for a,b in zip(state,actual))>2e-6:raise AssertionError('exact filter differs from independent matrix recurrence')
    return {'passed':True,'steps':len(observations),'max_abs_tolerance':2e-6}

def compressed_mass_check():
    observations=[2,1,2,0,0,3,2,1,1,3,0]
    reports={}
    for k in (2,4):
        mem=comp.CompressedEventPosteriorMemoryV02(1,1,1,6,.17,.23,k)
        worst=0.0
        for i,y in enumerate(observations):
            mem.step({'kind':'observe','context':0,'subject':0,'relation':0,'value':y},i)
            total=sum(mem.probs[j] for j in range(k))+mem.residual[0]
            worst=max(worst,abs(total-1.0))
        if worst>3e-5:raise AssertionError('compressed posterior mass did not normalize')
        reports[str(k)]={'steps':len(observations),'max_mass_error':worst}
    return {'passed':True,'top_k':reports}

def make(m,cfg,p):
    args=(1,cfg['subjects'],1,cfg['values'])
    if m=='last_write':return brn.LastWriteRelationalMemory()
    if m=='brn_known_rate_v10':return brn.SparseBayesianRelationalNeuronV10(*args,p['revision_probability'],p['noise_probability'])
    if m=='brn_online_rate_v11':return brn.AdaptiveSparseBayesianRelationalNeuronV11(*args,p['revision_probability'],p['noise_probability'],.0005)
    if m=='event_confirm_threshold_2':return brn.EventDrivenRelationalNeuronV04(1,cfg['subjects'],1,2,512)
    if m=='exact_event_posterior_v01':return exact.ExactEventPosteriorMemoryV01(*args,p['revision_probability'],p['noise_probability'])
    if m=='compressed_posterior_top2_v02':return comp.CompressedEventPosteriorMemoryV02(*args,p['revision_probability'],p['noise_probability'],2)
    if m=='compressed_posterior_top4_v02':return comp.CompressedEventPosteriorMemoryV02(*args,p['revision_probability'],p['noise_probability'],4)
    raise ValueError(m)

def run(cfg,p,m,events,queries):
    mem=make(m,cfg,p);t=time.perf_counter()
    for i,(key,value,_) in enumerate(events):
        e={'kind':'observe','context':0,'subject':key,'relation':0,'value':value}
        mem.observe(e) if m=='last_write' else mem.step(e,i)
    elapsed=time.perf_counter()-t;correct=[]
    for key,target in queries:
        e={'kind':'query','context':0,'subject':key,'relation':0}
        pred=mem.query(e) if m=='last_write' else mem.step(e,len(events)+key)
        correct.append(int(pred==target))
    return statistics.mean(correct),elapsed,mem.state_bytes_estimate()

def stats(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs),'per_seed':xs}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_exact_event_posterior_compression_v02.json')
    cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));checks={'independent_reference':reference_check(),'compressed_mass':compressed_mass_check()}
    out={'config':cfg,'environment':{'python':sys.version,'platform':platform.platform(),'cpu_model':platform.processor(),'cpu_logical_count':os.cpu_count(),'execution':'CPU only'},'validation':checks,'summary':{},'paired':{},'episodes':0}
    for p in cfg['profiles']:
        scores={m:{s:[] for s in cfg['seeds']} for m in cfg['methods']};times={m:[] for m in cfg['methods']};sizes={m:[] for m in cfg['methods']}
        for seed in cfg['seeds']:
            for ep in range(cfg['episodes_per_seed_profile']):
                events,queries,_,_=base.episode(cfg,seed,ep,p);out['episodes']+=1
                for m in cfg['methods']:
                    acc,elapsed,size=run(cfg,p,m,events,queries);scores[m][seed].append(acc);times[m].append(elapsed);sizes[m].append(size)
        out['summary'][p['name']]={}
        for m in cfg['methods']:
            out['summary'][p['name']][m]={'accuracy':stats([statistics.mean(scores[m][s]) for s in cfg['seeds']]),'update_seconds_per_episode_mean':statistics.mean(times[m]),'state_bytes_mean':statistics.mean(sizes[m])}
        out['paired'][p['name']]={}
        for m in cfg['methods']:
            if m=='last_write':continue
            for b in ('last_write','brn_known_rate_v10','exact_event_posterior_v01'):
                if m==b:continue
                out['paired'][p['name']][m+'_minus_'+b]=stats([statistics.mean(scores[m][s])-statistics.mean(scores[b][s]) for s in cfg['seeds']])
    c=cfg['criterion'];p=c['profile'];cand=c['candidate'];b=c['baseline'];delta=out['paired'][p][cand+'_minus_'+b];cm=c['compression'];compdelta=out['paired'][p][cm+'_minus_'+cand]
    out['criterion_check']={'exact_minus_brn_mean':delta['mean'],'exact_positive_seeds':sum(x>0 for x in delta['per_seed']),'compressed_minus_exact_mean':compdelta['mean'],'compression_gap_within_limit':compdelta['mean']>=-c['max_compression_gap_to_exact'],'passed':delta['mean']>=c['min_gain'] and sum(x>0 for x in delta['per_seed'])>=c['min_positive_seeds'],'predeclared':c}
    out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());stamp=time.strftime('%Y%m%d_%H%M%S');path=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";path.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps({'raw':path.relative_to(ROOT).as_posix(),'validation':checks,'criterion_check':out['criterion_check'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
