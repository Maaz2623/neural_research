from __future__ import annotations
import json,math,platform,random,statistics,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import EventDrivenRelationalNeuronV04,LastWriteRelationalMemory,BayesianRelationalNeuronV06
from architectures.experimental.event_driven_relational_v07_two_hypothesis import TwoHypothesisRelationalNeuronV07
SEEDS=[8501,8507,8511,8517,8523]
SCENARIOS=[{'name':'low_revision_independent_noise','revision_fraction':.10,'noise_mode':'independent'},{'name':'base_revision_independent_noise','revision_fraction':.25,'noise_mode':'independent'},{'name':'high_revision_independent_noise','revision_fraction':.40,'noise_mode':'independent'},{'name':'base_revision_recurring_noise','revision_fraction':.25,'noise_mode':'recurring_same_value'}]
MODELS=['last_write','edrn_v04_hard','brn_v06_rate_matched','v07_fixed_prior','v07_rate_matched']
TASKS=6;KEYS=32;VALUES=12;NOISE_RATE=.10

def generate(seed,revision_fraction,noise_mode):
    rng_truth=random.Random(seed*7907);initial=[rng_truth.randrange(VALUES) for _ in range(KEYS)];truth=list(initial);trajectory=[];ever_revised=set()
    for task in range(1,TASKS):
        revised=set(rng_truth.sample(range(KEYS),round(KEYS*revision_fraction)))
        for k in revised:truth[k]=rng_truth.choice([v for v in range(VALUES) if v!=truth[k]])
        ever_revised.update(revised);trajectory.append((list(truth),revised))
    # Recurring reports target keys that remain unchanged throughout the stream.
    rng_persistent=random.Random(seed*131071);eligible=sorted(set(range(KEYS))-ever_revised)
    n_persistent=min(round(KEYS*NOISE_RATE),len(eligible));persistent_keys=set(rng_persistent.sample(eligible,n_persistent))
    persistent_values={k:rng_persistent.choice([v for v in range(VALUES) if v!=initial[k]]) for k in persistent_keys}
    tasks=[{'observations':[{'key':k,'value':initial[k],'kind':'initial','noise':False} for k in range(KEYS)],'truth':list(initial),'revised':set()}]
    for task,(task_truth,revised) in enumerate(trajectory,1):
        obs=[{'key':k,'value':task_truth[k],'kind':'revision','noise':False} for k in revised]
        stable=[k for k in range(KEYS) if k not in revised]
        if noise_mode=='independent':
            rng_noise=random.Random(seed*104729+task*1009);badkeys=rng_noise.sample(stable,round(len(stable)*NOISE_RATE))
            for k in badkeys:
                bad=rng_noise.choice([v for v in range(VALUES) if v!=task_truth[k]])
                obs.append({'key':k,'value':bad,'kind':'noise','noise':True})
        else:
            for k in persistent_keys:obs.append({'key':k,'value':persistent_values[k],'kind':'recurring_noise','noise':True})
        random.Random(seed*524287+task*65537).shuffle(obs);tasks.append({'observations':obs,'truth':task_truth,'revised':revised})
    return tasks

def score(probs,target):
    pred=max(range(len(probs)),key=probs.__getitem__);ok=pred==target
    return {'accuracy':float(ok),'brier':sum((p-float(i==target))**2 for i,p in enumerate(probs)),'nll':-math.log(max(1e-12,probs[target])),'confidence':max(probs),'correct':float(ok)}

def ece(rows):
    total=len(rows);out=0.
    for b in range(10):
        lo=b/10;hi=(b+1)/10;group=[r for r in rows if lo<=r['confidence']<(hi if b<9 else 1.0000001)]
        if group:out+=len(group)/max(1,total)*abs(statistics.mean(r['confidence'] for r in group)-statistics.mean(r['correct'] for r in group))
    return out

def point(v,x):
    p=[0.]*VALUES
    if x is not None:p[int(x)]=1.
    return p

def run_scenario(sc):
    rev=sc['revision_fraction'];false_prior=(1.-rev)*NOISE_RATE;p_repeat=1.-rev-false_prior
    fixed={.25:.25,.075:.075};allruns=[];metadata=[]
    for seed in SEEDS:
        tasks=generate(seed,rev,sc['noise_mode']);edrn=EventDrivenRelationalNeuronV04(1,KEYS,1,2,512);last=LastWriteRelationalMemory();brn=BayesianRelationalNeuronV06(1,KEYS,1,VALUES,p_repeat,rev,false_prior)
        vfixed=TwoHypothesisRelationalNeuronV07(1,KEYS,1,VALUES,revision_prior=fixed[.25],false_candidate_prior=fixed[.075],repeat_likelihood=.95,false_repeat_likelihood=.02,commit_probability=.95,evidence_window=512)
        vmatched=TwoHypothesisRelationalNeuronV07(1,KEYS,1,VALUES,revision_prior=rev,false_candidate_prior=false_prior,repeat_likelihood=.95,false_repeat_likelihood=.02,commit_probability=.95,evidence_window=512)
        systems={'last_write':last,'edrn_v04_hard':edrn,'brn_v06_rate_matched':brn,'v07_fixed_prior':vfixed,'v07_rate_matched':vmatched};times={m:0. for m in MODELS};step=0;records=[]
        for ti,task in enumerate(tasks):
            for item in task['observations']:
                event={'kind':'observe','context':0,'subject':item['key'],'relation':0,'value':item['value']}
                for name,mem in systems.items():
                    t=time.perf_counter();mem.observe(event) if name=='last_write' else mem.step(event,step);times[name]+=time.perf_counter()-t
                step+=1
            groups={'all':list(range(KEYS)),'stable':[k for k in range(KEYS) if k not in task['revised']],'revised':sorted(task['revised'])}
            for key in range(KEYS):
                q={'kind':'query','context':0,'subject':key,'relation':0};idx=brn._index(q)
                forecasts={'last_write':point(VALUES,last.query(q)),'edrn_v04_hard':point(VALUES,edrn.step(q,step)),'brn_v06_rate_matched':[float(x) for x in brn.beliefs[idx]],'v07_fixed_prior':vfixed.distribution(q),'v07_rate_matched':vmatched.distribution(q)}
                for name,probs in forecasts.items():
                    m=score(probs,task['truth'][key]);records.append({'seed':seed,'scenario':sc['name'],'noise_mode':sc['noise_mode'],'task':ti+1,'model':name,'key':key,'subset':'revised' if key in task['revised'] else 'stable',**m})
        state={'last_write':last.state_bytes_estimate(),'edrn_v04_hard':edrn.state_bytes_estimate(),'brn_v06_rate_matched':brn.state_bytes_estimate(),'v07_fixed_prior':vfixed.state_bytes_estimate(),'v07_rate_matched':vmatched.state_bytes_estimate()}
        metadata.append({'seed':seed,'scenario':sc['name'],'revision_prior':rev,'false_candidate_prior':false_prior,'state_bytes':state,'update_seconds':times,'observations':step,'recurring_noise_keys':round(KEYS*NOISE_RATE) if sc['noise_mode']=='recurring_same_value' else 0})
        allruns.extend(records)
    return allruns,metadata,{'scenario':sc,'matched_brn':{'p_repeat':p_repeat,'p_revision':rev,'p_noise':false_prior},'v07_matched_priors':{'revision':rev,'false_candidate':false_prior}}

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);runs=[];metadata=[];cfg=[]
    for sc in SCENARIOS:
        r,m,c=run_scenario(sc);runs.extend(r);metadata.extend(m);cfg.append(c)
    summary={}
    for sc in SCENARIOS:
        summary[sc['name']]={}
        for model in MODELS:
            summary[sc['name']][model]={}
            for subset in ('all','stable','revised'):
                per_seed={}
                for seed in SEEDS:
                    rr=[r for r in runs if r['scenario']==sc['name'] and r['model']==model and r['seed']==seed and r['task']>=4 and (subset=='all' or r['subset']==subset)]
                    if not rr:continue
                    per_seed[seed]={k:statistics.mean(r[k] for r in rr) for k in ('accuracy','brier','nll')};per_seed[seed]['ece']=ece(rr)
                summary[sc['name']][model][subset]={k:{'mean':statistics.mean(per_seed[s][k] for s in SEEDS if s in per_seed),'sd':statistics.stdev(per_seed[s][k] for s in SEEDS if s in per_seed),'per_seed':[per_seed[s][k] for s in SEEDS if s in per_seed]} for k in ('accuracy','brier','nll','ece')}
            summary[sc['name']][model]['state_bytes_mean']=statistics.mean(x['state_bytes'][model] for x in metadata if x['scenario']==sc['name']);summary[sc['name']][model]['update_seconds_mean']=statistics.mean(x['update_seconds'][model] for x in metadata if x['scenario']==sc['name'])
    out={'experiment_id':'M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V02','date':'2026-12-12','config':{'seeds':SEEDS,'tasks':TASKS,'keys':KEYS,'values':VALUES,'noise_rate':NOISE_RATE,'scenarios':cfg,'methods':MODELS},'research_question':'Does the compact two-hypothesis posterior remain calibrated when change rates shift or false reports recur?','hypothesis':'Rate-matched odds should improve V07 proper scores over fixed priors on low/high change regimes, while persistent same-value noise may expose irreversible overconfidence in both V07 variants.','design':'One-shot revisions; five seeds; six sequential stages. Scenario truth trajectories are deterministic by seed; within a scenario all systems get the same events. Independent noise selects a fresh random key/value each stage; recurring noise repeats the same false value for a persistent subset of stable keys. BRN V0.6 and one V07 variant receive rate-matched priors; the other V07 keeps (.25,.075).','environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'torch_threads':torch.get_num_threads()},'seed_metadata':metadata,'runs':runs,'summary':summary,'notes':['One-shot true revisions stress immediate plasticity.','Persistent repeated noise is intentionally adversarial and can be observationally indistinguishable from a genuine mapping revision without provenance.','State estimates and Python update timings are implementation-level measurements, not hardware-independent operation counts.','The initial task provides one clean observation of every key. Recurring-noise keys are selected from keys never revised, so repeated reports stay false. Late metrics average tasks 4–6 within seed before across-seed summaries.']}
    raw=ROOT/'results/raw'/f"{out['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    rows=[]
    for sc in SCENARIOS:
        for model in MODELS:
            s=summary[sc['name']][model]['all'];rows.append(f"| {sc['name']} | {model} | {s['accuracy']['mean']:.3f} ± {s['accuracy']['sd']:.3f} | {s['brier']['mean']:.3f} ± {s['brier']['sd']:.3f} | {s['nll']['mean']:.3f} ± {s['nll']['sd']:.3f} | {s['ece']['mean']:.3f} ± {s['ece']['sd']:.3f} | {summary[sc['name']][model]['state_bytes_mean']:.0f} |")
    report=ROOT/'experiments/milestone_03'/f"{out['experiment_id']}_V01.md";report.write_text(f"""# {out['experiment_id']} — prior and recurring-noise sensitivity

- **Question:** Does V07's two-value posterior remain useful under revision-rate mismatch and repeated same-value noise?
- **Hypothesis:** Rate-matched odds will improve V07 proper scores over its fixed default in low/high revision regimes; repeated false reports may make both V07 variants overconfident.
- **Seeds:** {SEEDS}; same event stream for every memory method within each scenario and seed.
- **Protocol:** Six stages: one clean initial observation per key, followed by five revision/noise stages; 32 keys, 12 values, one-observation revisions, 10% stable-key noise, no random observation corruption. Revision fractions .10/.25/.40. Noise is either independently reselected per stage or repeats the same wrong value for a fixed set of stable keys. All revisions and noise are direct symbolic observations.
- **Methods:** Last-write; hard EDRN V0.4; rate-matched BRN V0.6; V07 with fixed prior (.25/.075); V07 with scenario-matched prior. Brier, NLL, ECE, MAP accuracy, state and update time.
- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU, 2 threads.

## Late-stage forecast results (tasks 4–6 averaged within seed; mean ± sample SD over five seeds)

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | ECE ↓ | State bytes |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Stable/revised subsets and per-seed data: `{raw.relative_to(ROOT).as_posix()}`.

## Interpretation limits

These schedules test explicit prior mismatch and repeated adversarial reports, not a public continual-learning benchmark. V01 omitted all initial map observations and is retained as an invalid pilot; V02 corrects that startup omission. Recurring false reports then repeatedly contradict known stable values and can be judged against retained evidence. A rate-matched prior uses the data-generating rate and is an oracle sensitivity control, not a deployable learner. No language or broad architecture claim follows.

## Reproduction

Run `python scripts/run_m03_two_hypothesis_prior_shift_v02.py` in the lab CPU environment.
""",encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':{k:{m:{'all':v['all']} for m,v in z.items()} for k,z in summary.items()}},indent=2))
if __name__=='__main__':main()
