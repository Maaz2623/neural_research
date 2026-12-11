from __future__ import annotations
import importlib.util,json,math,random,statistics,sys,time,platform
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import EventDrivenRelationalNeuronV04,LastWriteRelationalMemory,BayesianRelationalNeuronV06
from architectures.experimental.event_driven_relational_v07_two_hypothesis import TwoHypothesisRelationalNeuronV07
spec=importlib.util.spec_from_file_location('confirmation_sweep',ROOT/'scripts/run_m03_revision_confirmation_sweep_v01.py');sweep=importlib.util.module_from_spec(spec);spec.loader.exec_module(sweep)
SEEDS=[8401,8407,8411,8417,8423]
CONDITIONS=[{'name':'one_confirmation','repeats':1,'window':512},{'name':'two_confirmations','repeats':2,'window':512},{'name':'four_confirmations','repeats':4,'window':512},{'name':'two_confirmations_window8','repeats':2,'window':8}]
MODELS=['edrn_v04_hard','last_write','brn_v06_full_posterior','edrn_v07_two_hypothesis']

def metrics(rows):
    n=len(rows);correct=0;brier=[];nll=[];conf=[]
    for target,p in rows:
        winner=max(range(len(p)),key=p.__getitem__);ok=winner==target;correct+=ok;brier.append(sum((p[i]-(i==target))**2 for i in range(len(p))));nll.append(-math.log(max(1e-12,p[target])));conf.append((max(p),float(ok)))
    ece=0.
    for lo in (i/10 for i in range(10)):
        group=[x for x in conf if lo<=x[0]<(lo+.1 if lo<.9 else 1.0000001)]
        if group:ece+=len(group)/max(1,n)*abs(statistics.mean(x[0] for x in group)-statistics.mean(x[1] for x in group))
    return {'accuracy':correct/max(1,n),'brier':statistics.mean(brier),'nll':statistics.mean(nll),'ece':ece}

def point(values,pred):
    p=[0.]*values
    if pred is not None:p[int(pred)]=1.
    return p

def run_condition(condition):
    c={'tasks':6,'keys':32,'values':12,'revision_fraction':.25,'stable_noise_fraction':.10,'observation_noise':.05,'repeats_per_initial_key':3,'repeats_per_revision':condition['repeats'],'edrn_support_threshold':2,'edrn_evidence_window':condition['window'],'mlp_hidden':64,'replay_capacity':128,'seeds':SEEDS}
    base=sweep.base;base.CFG={**base.CFG,**c};base.make_stream=lambda seed,n=condition['repeats']:sweep.make_matched_stream(seed,n)
    runrows=[];seedmeta=[]
    for seed in SEEDS:
        tasks=base.make_stream(seed);edrn=EventDrivenRelationalNeuronV04(1,c['keys'],1,2,condition['window']);last=LastWriteRelationalMemory();brn=BayesianRelationalNeuronV06(1,c['keys'],1,c['values'],.70,.20,.10)
        post=TwoHypothesisRelationalNeuronV07(1,c['keys'],1,c['values'],revision_prior=.25,false_candidate_prior=.075,repeat_likelihood=.95,false_repeat_likelihood=.05/(c['values']-1),commit_probability=.95,evidence_window=condition['window'])
        systems={'edrn_v04_hard':edrn,'last_write':last,'brn_v06_full_posterior':brn,'edrn_v07_two_hypothesis':post};updates={m:0. for m in MODELS};stage_records=[];step=0
        for ti,task in enumerate(tasks):
            for item in task['observations']:
                event={'kind':'observe','context':0,'subject':item['key'],'relation':0,'value':item['value']}
                for name,mem in systems.items():
                    t=time.perf_counter()
                    if name=='last_write':mem.observe(event)
                    else:mem.step(event,step)
                    updates[name]+=time.perf_counter()-t
                step+=1
            truth=task['truth'];revised=task['revised'];stable=[k for k in range(c['keys']) if k not in revised]
            forecasts={name:[] for name in MODELS};subset={'all':list(range(c['keys'])),'stable':stable,'revised':sorted(revised)}
            for key in range(c['keys']):
                q={'kind':'query','context':0,'subject':key,'relation':0}
                forecasts['edrn_v04_hard'].append(point(c['values'],edrn.step(q,step)))
                forecasts['last_write'].append(point(c['values'],last.query(q)))
                idx=brn._index(q);forecasts['brn_v06_full_posterior'].append([float(x) for x in brn.beliefs[idx]])
                forecasts['edrn_v07_two_hypothesis'].append(post.distribution(q))
            for name,ps in forecasts.items():
                for subset_name,keys in subset.items():
                    vals=metrics([(truth[k],ps[k]) for k in keys]) if keys else None
                    if vals is not None:stage_records.append({'seed':seed,'condition':condition['name'],'task':ti+1,'model':name,'subset':subset_name,**vals,'n':len(keys)})
        state={
          'edrn_v04_hard':edrn.state_bytes_estimate(),'last_write':last.state_bytes_estimate(),'brn_v06_full_posterior':brn.state_bytes_estimate(),'edrn_v07_two_hypothesis':post.state_bytes_estimate()}
        seedmeta.append({'seed':seed,'condition':condition['name'],'state_bytes':state,'update_seconds':updates,'observations':step})
        runrows.extend(stage_records)
    return runrows,seedmeta,c

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);runs=[];meta=[];condition_cfg=[];fullcfg=None
    for condition in CONDITIONS:
        r,m,c=run_condition(condition);runs.extend(r);meta.extend(m);condition_cfg.append(condition);fullcfg=c
    summary={}
    for condition in CONDITIONS:
        summary[condition['name']]={}
        for model in MODELS:
            summary[condition['name']][model]={}
            for subset in ('all','stable','revised'):
                byseed={s:{metric:statistics.mean(x[metric] for x in runs if x['condition']==condition['name'] and x['model']==model and x['subset']==subset and x['seed']==s and x['task']>=4) for metric in ('accuracy','brier','nll','ece')} for s in SEEDS}
                summary[condition['name']][model][subset]={metric:{'mean':statistics.mean(byseed[s][metric] for s in SEEDS),'sd':statistics.stdev(byseed[s][metric] for s in SEEDS),'per_seed':[byseed[s][metric] for s in SEEDS]} for metric in ('accuracy','brier','nll','ece')}
            vals=[x['state_bytes'][model] for x in meta if x['condition']==condition['name']];times=[x['update_seconds'][model] for x in meta if x['condition']==condition['name']]
            summary[condition['name']][model]['state_bytes_mean']=statistics.mean(vals);summary[condition['name']][model]['update_seconds_mean']=statistics.mean(times)
    out={'experiment_id':'M03-TWO-HYPOTHESIS-POSTERIOR-V01','date':'2026-12-11','config':{'seeds':SEEDS,'conditions':condition_cfg,'tasks':fullcfg['tasks'],'keys':fullcfg['keys'],'values':fullcfg['values'],'revision_fraction':fullcfg['revision_fraction'],'stable_noise_fraction':fullcfg['stable_noise_fraction'],'observation_noise':fullcfg['observation_noise'],'posterior_parameters':{'revision_prior':.25,'false_candidate_prior':.075,'repeat_likelihood':.95,'false_repeat_likelihood':.05/(fullcfg['values']-1),'commit_probability':.95}},'research_question':'Can a compact two-hypothesis event-driven memory retain uncertainty after ambiguous single conflicts and match full Bayesian categorical forecasts with lower state?','hypothesis':'A two-value stable/candidate posterior will improve Brier/NLL calibration over hard EDRN under one-shot ambiguity, while approaching BRN V0.6 forecast quality with substantially less per-key state; repeated evidence should still allow fast commitment.','environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'torch_threads':torch.get_num_threads()},'seed_metadata':meta,'runs':runs,'summary':summary,'notes':['Five matched seeds per schedule; same mapping trajectories and event streams supplied to all methods.','Late metrics average stages 4–6 within seed before cross-seed mean and sample SD.','Brier is sum of squared multiclass probability errors; lower is better. NLL uses a 1e-12 floor for point predictors. ECE uses 10 confidence bins.','V07 posterior priors are fixed, declared configuration values; they are not learned. BRN V0.6 supplies its full per-value belief distribution.','Parser-free symbolic memory probe; no text or language modeling claims.']}
    raw=ROOT/'results/raw'/f"{out['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    rows=[]
    for cond in CONDITIONS:
        for model in MODELS:
            x=summary[cond['name']][model]['all'];rows.append(f"| {cond['name']} | {model} | {x['accuracy']['mean']:.3f} ± {x['accuracy']['sd']:.3f} | {x['brier']['mean']:.3f} ± {x['brier']['sd']:.3f} | {x['nll']['mean']:.3f} ± {x['nll']['sd']:.3f} | {x['ece']['mean']:.3f} ± {x['ece']['sd']:.3f} | {summary[cond['name']][model]['state_bytes_mean']:.0f} |")
    report=ROOT/'experiments/milestone_03'/f"{out['experiment_id']}_V01.md";report.write_text(f"""# {out['experiment_id']} — compressed two-hypothesis posterior

- **Question:** {out['research_question']}
- **Hypothesis:** {out['hypothesis']}
- **Seeds:** {SEEDS}; all methods receive identical per-seed mapping trajectories and events within each schedule.
- **Protocol:** Four revision schedules (1, 2, or 4 confirmations; plus 2 confirmations with evidence window 8), 32 keys, 12 values, six stages, 25% revised keys/stage, one-off conflicts on 10% of stable keys, and 5% label noise.
- **Methods:** EDRN V0.4 hard stable output; last-write; full-distribution BRN V0.6; V07 stable/candidate posterior. V07's declared priors are revision .25, false-candidate .075; confirmation likelihood .95 vs false-repeat .05/11; commits at posterior ≥.95.
- **Metrics:** Accuracy, multiclass Brier score, negative log likelihood, 10-bin expected calibration error (ECE), persistent-state estimate, and update seconds. Late metrics average stages 4–6 within seed before mean ± sample SD over five seeds.
- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU, 2 threads.

## Late-stage overall forecasts

| Schedule | Model | Accuracy | Brier ↓ | NLL ↓ | ECE ↓ | State bytes |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Stable and revised-key subsets, per-seed records, and update timings are in `{raw.relative_to(ROOT).as_posix()}`.

## Literature and interpretation

Online change-point methods commonly keep a posterior over possible change times rather than collapsing immediately to one state; V07 uses a far simpler two-value approximation. Bayesian online change-point detection provides a relevant probabilistic framing ([Adams & MacKay, 2007](https://www.cs.princeton.edu/~rpa/pubs/adams2007changepoint.pdf)). Continual-learning work also treats calibration as a separate concern from accuracy ([Calibration of Continual Learning Models, CVPRW 2024](https://openaccess.thecvf.com/content/CVPR2024W/CLVISION/papers/Li_Calibration_of_Continual_Learning_Models_CVPRW_2024_paper.pdf)). This small symbolic benchmark does not validate general change-point inference. V07's posterior is assumption-dependent; prior mismatch and recurring noise can make it confidently wrong.

## Reproduction

Run `python scripts/run_m03_two_hypothesis_posterior_v01.py` in the lab CPU environment. The runner writes all per-seed/per-stage records and summaries.
""",encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':{k:{m:{'all':v['all']} for m,v in z.items()} for k,z in summary.items()}},indent=2))
if __name__=='__main__':main()
