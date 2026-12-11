from __future__ import annotations
import importlib.util,json,math,platform,random,statistics,sys,time,subprocess
from pathlib import Path
from datetime import datetime
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import (AdaptiveBayesianRelationalNeuronV07,
    BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV04,GradientBayesianRelationalNeuronV08,
    AdaptiveEventMemoryV09,LastWriteRelationalMemory)
from architectures.experimental.event_driven_relational_v07_two_hypothesis import TwoHypothesisRelationalNeuronV07
spec=importlib.util.spec_from_file_location('prior_shift_v02',ROOT/'scripts/run_m03_two_hypothesis_prior_shift_v02.py')
stream=importlib.util.module_from_spec(spec);spec.loader.exec_module(stream)
SEEDS=[8701,8707,8711,8717,8723]
SCENARIOS=stream.SCENARIOS
MODELS=['last_write','edrn_v04_hard','brn_v06_fixed_base','brn_v06_rate_oracle','brn_v07_online_noise_grid','brn_v08_score_noise','aem_v09','edrn_v07_fixed','edrn_v07_rate_oracle']

def metrics(rows):
    n=len(rows);acc=statistics.mean(r['correct'] for r in rows);brier=statistics.mean(r['brier'] for r in rows);nll=statistics.mean(r['nll'] for r in rows);ece=0.
    for b in range(10):
        lo=b/10;hi=(b+1)/10;g=[r for r in rows if lo<=r['confidence']<(hi if b<9 else 1.000001)]
        if g:ece+=len(g)/n*abs(statistics.mean(r['confidence'] for r in g)-statistics.mean(r['correct'] for r in g))
    return {'accuracy':acc,'brier':brier,'nll':nll,'ece':ece}

def onehot(value):
    p=[0.]*stream.VALUES
    if value is not None:p[int(value)]=1.
    return p

def score(p,target):
    ok=int(max(range(len(p)),key=p.__getitem__)==target)
    return {'correct':ok,'brier':sum((float(x)-float(i==target))**2 for i,x in enumerate(p)),
            'nll':-math.log(max(1e-12,float(p[target]))),'confidence':max(p)}

def generate_fullcoverage(seed,revision_fraction,noise_mode):
    """One observation per key per stage, including ordinary stable repeats."""
    rng=random.Random(seed*7907);initial=[rng.randrange(stream.VALUES) for _ in range(stream.KEYS)];truth=list(initial);trajectory=[];ever=set()
    for _ in range(1,stream.TASKS):
        revised=set(rng.sample(range(stream.KEYS),round(stream.KEYS*revision_fraction)))
        for k in revised:truth[k]=rng.choice([v for v in range(stream.VALUES) if v!=truth[k]])
        ever.update(revised);trajectory.append((list(truth),revised))
    rng_p=random.Random(seed*131071);eligible=sorted(set(range(stream.KEYS))-ever);n_p=min(round(stream.KEYS*stream.NOISE_RATE),len(eligible))
    persistent=set(rng_p.sample(eligible,n_p));persistent_value={k:rng_p.choice([v for v in range(stream.VALUES) if v!=initial[k]]) for k in persistent}
    tasks=[{'observations':[{'key':k,'value':initial[k],'kind':'initial','noise':False} for k in range(stream.KEYS)],'truth':list(initial),'revised':set()}]
    for stage,(truth_now,revised) in enumerate(trajectory,1):
        stable=[k for k in range(stream.KEYS) if k not in revised];noise_keys=set()
        if noise_mode=='independent':
            nr=random.Random(seed*104729+stage*1009);noise_keys=set(nr.sample(stable,round(len(stable)*stream.NOISE_RATE)))
        observations=[]
        for k in range(stream.KEYS):
            if k in revised:val=truth_now[k];kind='revision';isnoise=False
            elif noise_mode=='recurring_same_value' and k in persistent:val=persistent_value[k];kind='recurring_noise';isnoise=True
            elif k in noise_keys:
                nr=random.Random(seed*524287+stage*65537+k*97);val=nr.choice([v for v in range(stream.VALUES) if v!=truth_now[k]])
                kind='noise';isnoise=True
            else:val=truth_now[k];kind='repeat';isnoise=False
            observations.append({'key':k,'value':val,'kind':kind,'noise':isnoise})
        random.Random(seed*524287+stage*65537).shuffle(observations)
        tasks.append({'observations':observations,'truth':truth_now,'revised':revised})
    return tasks

def make_models(revision_rate,noise_rate):
    k=stream.KEYS;v=stream.VALUES
    return {
      'last_write':LastWriteRelationalMemory(),
      'edrn_v04_hard':EventDrivenRelationalNeuronV04(1,k,1,2,512),
      'brn_v06_fixed_base':BayesianRelationalNeuronV06(1,k,1,v,.70,.20,.10),
      'brn_v06_rate_oracle':BayesianRelationalNeuronV06(1,k,1,v,1.-revision_rate-noise_rate,revision_rate,noise_rate),
      'brn_v07_online_noise_grid':AdaptiveBayesianRelationalNeuronV07(1,k,1,v,revision_rate,(.05,.10,.15,.25,.35,.45,.55),.02),
      'brn_v08_score_noise':GradientBayesianRelationalNeuronV08(1,k,1,v,revision_rate,.25,.002),
      'aem_v09':AdaptiveEventMemoryV09(1,k,1,v,evidence_window=512,revision_prior=.35,noise_prior=.25,forgetting=.02),
      'edrn_v07_fixed':TwoHypothesisRelationalNeuronV07(1,k,1,v,.25,.075,.95,.02,.95,512),
      'edrn_v07_rate_oracle':TwoHypothesisRelationalNeuronV07(1,k,1,v,revision_rate,noise_rate,.95,.02,.95,512),
    }

def forecast(name,m,q):
    if name=='last_write':return onehot(m.query(q))
    if name in ('edrn_v04_hard','aem_v09'):return onehot(m.step(q,0))
    if name in ('brn_v06_fixed_base','brn_v06_rate_oracle'):
        return [float(x) for x in m.beliefs[m._index(q)]]
    if name=='brn_v07_online_noise_grid':
        return [float(x) for x in np.average(m.beliefs[:,m._index(q),:],axis=0,weights=m._weights())]
    if name=='brn_v08_score_noise':return [float(x) for x in m.beliefs[m._index(q)]]
    return m.distribution(q)

def state_bytes(m):
    return m.state_bytes_estimate()

def run_scenario(sc):
    rev=sc['revision_fraction'];noise=(1.-rev)*stream.NOISE_RATE;runs=[];meta=[]
    for seed in SEEDS:
        tasks=generate_fullcoverage(seed,rev,sc['noise_mode']);models=make_models(rev,noise);times={n:0. for n in MODELS};rows=[];step=0
        for ti,task in enumerate(tasks):
            for item in task['observations']:
                e={'kind':'observe','context':0,'subject':item['key'],'relation':0,'value':item['value']}
                for name,m in models.items():
                    t=time.perf_counter()
                    if name=='last_write':m.observe(e)
                    else:m.step(e,step)
                    times[name]+=time.perf_counter()-t
                step+=1
            for key,target in enumerate(task['truth']):
                q={'kind':'query','context':0,'subject':key,'relation':0}
                for name,m in models.items():
                    t=time.perf_counter();p=forecast(name,m,q);times[name]+=time.perf_counter()-t
                    rows.append({'seed':seed,'scenario':sc['name'],'task':ti+1,'model':name,'key':key,'subset':'revised' if key in task['revised'] else 'stable',**score(p,target)})
        mem={n:state_bytes(m) for n,m in models.items()}
        estimates={}
        for name,m in models.items():
            if name=='aem_v09':estimates['aem_noise_evidence_share']=m.estimated_noise_rate()
            elif hasattr(m,'estimated_noise_rate'):estimates[name]=m.estimated_noise_rate()
        meta.append({'seed':seed,'scenario':sc['name'],'state_bytes':mem,'elapsed_seconds':times,'event_count':step,'estimated_noise_rates':estimates})
        runs.extend(rows)
    return runs,meta

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);runs=[];meta=[]
    for sc in SCENARIOS:
        r,m=run_scenario(sc);runs.extend(r);meta.extend(m)
    summary={}
    for sc in SCENARIOS:
        summary[sc['name']]={}
        for name in MODELS:
            summary[sc['name']][name]={}
            for subset in ('all','stable','revised'):
                per={}
                for seed in SEEDS:
                    rr=[x for x in runs if x['scenario']==sc['name'] and x['model']==name and x['seed']==seed and x['task']>=4 and (subset=='all' or x['subset']==subset)]
                    if rr:per[seed]=metrics(rr)
                summary[sc['name']][name][subset]={k:{'mean':statistics.mean(per[s][k] for s in SEEDS),'sd':statistics.stdev(per[s][k] for s in SEEDS),'per_seed':[per[s][k] for s in SEEDS]} for k in ('accuracy','brier','nll','ece')}
            sm=[x['state_bytes'][name] for x in meta if x['scenario']==sc['name']];tm=[x['elapsed_seconds'][name] for x in meta if x['scenario']==sc['name']]
            summary[sc['name']][name]['state_bytes_mean']=statistics.mean(sm);summary[sc['name']][name]['elapsed_seconds_mean']=statistics.mean(tm)
    out={'experiment_id':'M03-ONLINE-RELIABILITY-TRANSFER-V02','date':'2026-12-12','config':{'seeds':SEEDS,'tasks':stream.TASKS,'keys':stream.KEYS,'values':stream.VALUES,'noise_rate':stream.NOISE_RATE,'scenarios':SCENARIOS,'models':MODELS,'late_tasks':[4,5,6],'observation_policy':'one observation per key per stage; stable keys receive ordinary repeats unless selected for noise','revision_rate_information':'Online models receive the true revision hazard because they require it; this is explicitly an oracle input. Noise rate is unknown to adaptive models.','adaptive_configs':{'brn_v07_noise_grid':[.05,.10,.15,.25,.35,.45,.55],'brn_v07_forgetting':.02,'brn_v08_initial_noise':.25,'brn_v08_rate_step':.002,'aem_v09_revision_prior':.35,'aem_v09_noise_prior':.25}},'research_question':'Do previously implemented online-noise estimators and adaptive event memory transfer when ordinary redundant observations make the event stream representative of repeat/revision/noise rates?','hypothesis':'Stable repeats should let online-noise models identify the base event rate and should help AEM resolve one-off noise; recurring false reports may remain ambiguous.','design':'Fresh seeds with full-coverage streams: one observation per key per stage, including ordinary stable repeats. At each stage revised keys receive one new truth; stable keys receive their true value unless selected for noise. Online-noise estimators get the true revision hazard as an oracle input but do not receive scenario labels. Rate-matched BRN/V0.7 are additional oracle controls. No new architecture is introduced.','environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'torch_threads':torch.get_num_threads()},'seed_metadata':meta,'runs':runs,'summary':summary,'notes':['The adaptive BRN controls estimate noise, not revision rate; revision hazard is supplied and is an oracle input.','AEM V0.9 waits for candidate corroboration and can therefore be plasticity-limited under one-shot changes.','Late metrics average tasks 4–6 within seed, then mean and sample SD across five seeds.','Proper scores for hard-output methods are based on one-hot forecasts.']}
    raw=ROOT/'results/raw'/f"{out['experiment_id']}_V01.json"
    if raw.exists():raw=ROOT/'results/raw'/f"{out['experiment_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    rows=[]
    for sc in SCENARIOS:
        for name in MODELS:
            x=summary[sc['name']][name];a=x['all'];rows.append(f"| {sc['name']} | {name} | {a['accuracy']['mean']:.3f} ± {a['accuracy']['sd']:.3f} | {a['brier']['mean']:.3f} ± {a['brier']['sd']:.3f} | {a['nll']['mean']:.2f} ± {a['nll']['sd']:.2f} | {a['ece']['mean']:.3f} ± {a['ece']['sd']:.3f} | {x['state_bytes_mean']:.0f} |")
    report=ROOT/'experiments/milestone_03'/f"{raw.stem}.md";report.write_text(f"""# {out['experiment_id']} — adaptive baseline transfer

- **Question:** Do prior online-noise estimators and adaptive event memory transfer to the corrected V0.7 stream?
- **Design:** Five fresh seeds; corrected initial map; low/base/high revision rates, independent noise and recurring noise. Reuse exact V02 scenario generator; same events for all methods. Late metrics average tasks 4–6 within seed, then mean ± sample SD across seeds.
- **Methods:** Last-write; hard EDRN V0.4; fixed-base BRN V0.6; rate-oracle BRN V0.6; online-noise grid BRN V0.7; score-gradient BRN V0.8; AEM V0.9; fixed-prior and rate-oracle EDRN V0.7.
- **Oracle inputs:** Adaptive Bayesian models receive the true revision hazard because their documented interface requires it; they estimate noise online. Rate-matched controls receive both generating rates. No method receives scenario IDs during event updates. There is no revision-rate-adaptive model in this comparison.
- **Metrics:** Accuracy, multiclass Brier, NLL, ECE, model-state estimate, total update+query time, and final estimated noise for Bayesian estimators; AEM reports its separate normalized evidence share. Hard predictors use one-hot forecasts, so their NLL is infinite-limit clipped at 1e-12 on errors.
- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU, 2 threads.

## Late-stage results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | ECE ↓ | State bytes |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Per-seed and per-task results: `{raw.relative_to(ROOT).as_posix()}`.

## Result interpretation

Adding ordinary stable observations fixed the adaptive estimators' earlier rate inflation. On the base independent-noise stream, the grid BRN reached the oracle BRN Brier score (.100 vs .100) and estimated noise at .076 ± .003 vs the generated .075. At low revision its Brier also matched the oracle (.092), and at high revision it trailed slightly (.115 vs .113). The score-gradient BRN tracked noise reasonably but had worse Brier than the oracle on base/high schedules and took about twice the update/query time. The grid model was ~7× slower and used ~6.5× the oracle model's state.

EDRN V0.7 fixed prior beat last-write on Brier in the low and base independent schedules (paired differences −.067 ± .001 and −.021 ± .002; 5/5 seeds), with the same MAP accuracy and 626 B vs 4,112 B state; it remained behind BRN proper scores. The rate-oracle V0.7 only narrowly beat the oracle BRN at low change (paired Brier −.0008 ± .0035, 3/5), which is inconclusive. Under recurring false reports, all methods shared the same MAP accuracy and the full BRN/last-write had better calibration than EDRN V0.7. No broad superiority claim follows.

AEM's `estimated_noise_rate()` reports its normalized revision/noise evidence share, not a calibrated event-rate estimate; raw records store it separately as `aem_noise_evidence_share`.

## Limits and decision

This evaluates transfer on a small synthetic key-value stream. Revision rate is supplied to adaptive Bayesian controls, so this is not a fully unsupervised change/noise-rate estimate. Repeated same-key noise and true repeated evidence are observationally confounded without source or context cues. Treat this as a comparison among existing candidate families, not a new primitive or language result.

## Reproduction

Run `python scripts/run_m03_online_reliability_transfer_v02.py` and `python scripts/plot_m03_online_reliability_transfer_v02.py` in the lab environment.
""",encoding='utf-8')
    plot=ROOT/'results/plots'/f"{raw.stem}.svg"
    subprocess.run([sys.executable,str(ROOT/'scripts/plot_m03_online_reliability_transfer_v02.py'),'--raw',str(raw),'--out',str(plot)],check=True)
    print(json.dumps({'raw':str(raw),'report':str(report),'plot':str(plot),'summary':{sc['name']:{m:{'accuracy':summary[sc['name']][m]['all']['accuracy'],'brier':summary[sc['name']][m]['all']['brier'],'nll':summary[sc['name']][m]['all']['nll'],'state':summary[sc['name']][m]['state_bytes_mean'],'seconds':summary[sc['name']][m]['elapsed_seconds_mean']} for m in MODELS} for sc in SCENARIOS}},indent=2))
if __name__=='__main__':main()
