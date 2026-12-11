from __future__ import annotations
import importlib.util,json,random,statistics,sys,platform
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('shifted_replay',ROOT/'scripts/run_m03_shifted_relational_replay_v01.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
SEEDS=[8301,8307,8311,8317,8323]
CONDITIONS=[{'name':'one_confirmation','repeats':1,'window':512},{'name':'two_confirmations','repeats':2,'window':512},{'name':'four_confirmations','repeats':4,'window':512},{'name':'two_confirmations_window8','repeats':2,'window':8}]

def make_matched_stream(seed,repeats):
    c=base.CFG;truth_rng=random.Random(seed*7919);truth=[truth_rng.randrange(c['values']) for _ in range(c['keys'])];tasks=[]
    for task in range(c['tasks']):
        revised=set()
        if task:
            revised=set(truth_rng.sample(range(c['keys']),round(c['keys']*c['revision_fraction'])))
            for key in revised:truth[key]=truth_rng.choice([v for v in range(c['values']) if v!=truth[key]])
        obs=[]
        targets=range(c['keys']) if task==0 else revised;nrep=c['repeats_per_initial_key'] if task==0 else repeats
        for key in targets:
            for rep in range(nrep):
                noise_rng=random.Random(seed*1000003+task*10007+key*101+rep)
                label=truth[key];is_noise=noise_rng.random()<c['observation_noise']
                if is_noise:label=noise_rng.choice([v for v in range(c['values']) if v!=truth[key]])
                obs.append({'key':key,'value':label,'noise':is_noise,'kind':'revision' if key in revised else 'initial'})
        if task:
            stable=[k for k in range(c['keys']) if k not in revised];noise_rng=random.Random(seed*131071+task*997)
            for key in noise_rng.sample(stable,round(len(stable)*c['stable_noise_fraction'])):
                label=noise_rng.choice([v for v in range(c['values']) if v!=truth[key]])
                obs.append({'key':key,'value':label,'noise':True,'kind':'one_off_conflict'})
        random.Random(seed*524287+task*65537).shuffle(obs)
        tasks.append({'observations':obs,'truth':list(truth),'revised':revised,'previous_truth':None})
    return tasks

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);all_runs=[];seed_meta=[];case_configs=[]
    for condition in CONDITIONS:
        base.CFG={**base.CFG,'seeds':SEEDS,'repeats_per_revision':condition['repeats'],'edrn_support_threshold':2,'edrn_evidence_window':condition['window']}
        base.make_stream=lambda seed,n=condition['repeats']:make_matched_stream(seed,n)
        case_configs.append(condition)
        for seed in SEEDS:
            records,meta=base.run_seed(seed);all_runs.extend([{**r,'condition':condition['name']} for r in records]);seed_meta.append({**meta,'condition':condition['name']})
    models=['edrn_v04_packed','last_write','brn_v06','mlp_online','mlp_replay'];summary={}
    for condition in CONDITIONS:
        summary[condition['name']]={}
        for model in models:
            seedmeans={s:statistics.mean(r['accuracy'] for r in all_runs if r['condition']==condition['name'] and r['model']==model and r['seed']==s and r['task']>=4) for s in SEEDS}
            revisedmeans={s:statistics.mean(r['revision_accuracy'] for r in all_runs if r['condition']==condition['name'] and r['model']==model and r['seed']==s and r['task']>=4 and r['revision_accuracy'] is not None) for s in SEEDS}
            stablemeans={s:statistics.mean(r['stable_retention'] for r in all_runs if r['condition']==condition['name'] and r['model']==model and r['seed']==s and r['task']>=4) for s in SEEDS}
            summary[condition['name']][model]={}
            for metric,vals in [('accuracy',seedmeans),('revision_accuracy',revisedmeans),('stable_retention',stablemeans)]:summary[condition['name']][model][metric]={'mean':statistics.mean(vals.values()),'sd':statistics.stdev(vals.values()),'per_seed':[vals[s] for s in SEEDS]}
            md=[x['memory_bytes_estimate'][model] for x in seed_meta if x['condition']==condition['name']]
            summary[condition['name']][model]['state_bytes_mean']=statistics.mean(md)
        summary[condition['name']]['paired_edrn_minus']={}
        for other in models[1:]:
            deltas=[summary[condition['name']]['edrn_v04_packed']['accuracy']['per_seed'][i]-summary[condition['name']][other]['accuracy']['per_seed'][i] for i in range(len(SEEDS))]
            summary[condition['name']]['paired_edrn_minus'][other]={'mean':statistics.mean(deltas),'sd':statistics.stdev(deltas),'positive_seeds':sum(d>0 for d in deltas),'per_seed':deltas}
    out={'experiment_id':'M03-REVISION-CONFIRMATION-SWEEP-V01','date':'2026-12-11','config':{'seeds':SEEDS,'conditions':case_configs,'tasks':base.CFG['tasks'],'keys':base.CFG['keys'],'values':base.CFG['values'],'revision_fraction':base.CFG['revision_fraction'],'stable_noise_fraction':base.CFG['stable_noise_fraction'],'observation_noise':base.CFG['observation_noise'],'edrn_support_threshold':2,'models':models},'design':'Every condition shares the same per-seed truth trajectories, revised keys, and one-off stable-key conflict schedule. Repetition count changes the number of valid revision observations; EDRN evidence window varies only in the final condition. All models consume the same event stream per condition/seed.','environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'torch_threads':torch.get_num_threads()},'seed_metadata':seed_meta,'runs':all_runs,'summary':summary,'notes':['Five paired fresh seeds per condition.','Late-stage metrics average stages 4–6 within each seed, then report across-seed sample SD.','Replay receives one additional reservoir example per optimizer update, so its example-compute budget exceeds online MLP.','The one-confirmation condition intentionally tests a valid mapping change below EDRN support threshold 2.','This is parser-free symbolic relational updating, not a general continual-learning benchmark.']}
    raw=ROOT/'results/raw'/f"{out['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    rows=[]
    for condition in CONDITIONS:
        s=summary[condition['name']]
        for model in models:
            z=s[model];rows.append(f"| {condition['name']} | {model} | {z['accuracy']['mean']:.3f} ± {z['accuracy']['sd']:.3f} | {z['stable_retention']['mean']:.3f} ± {z['stable_retention']['sd']:.3f} | {z['revision_accuracy']['mean']:.3f} ± {z['revision_accuracy']['sd']:.3f} | {z['state_bytes_mean']:.0f} |")
    report=ROOT/'experiments/milestone_03'/f"{out['experiment_id']}_V01.md";report.write_text(f"""# {out['experiment_id']} — confirmation and evidence-window sensitivity

- **Question:** Does EDRN's retention/adaptation gain survive valid revision evidence counts and temporal spacing that vary around its support rule?
- **Hypothesis:** EDRN will outperform last-write/BRN on stable retention when revisions have two or more confirmations, but will lag last-write when a true revision appears once or when evidence expires before its second confirmation.
- **Seeds:** {SEEDS}, paired across conditions. Each condition uses identical underlying truth trajectories, revised slots, and selected one-off stable-key conflict slots per seed.
- **Conditions:** 1, 2, or 4 observations of a revised mapping with EDRN threshold 2/window 512; plus 2 observations with window 8 to test interleaving/expiry. Each stage changes 25% of 32 relations; 10% stable-key conflicts and 5% observation label noise. Six stages, 12 values.
- **Models:** EDRN V0.4, last-write, BRN V0.6, online MLP, and 128-entry reservoir-replay MLP. Symbolic keys are supplied directly. Replay sees an extra example/update.
- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU, 2 Torch threads.

## Late-stage results (stages 4–6 averaged within seed, mean ± sample SD across five seeds)

| Condition | Model | Overall accuracy | Stable retention | Revision accuracy | State bytes estimate |
|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

Per-seed contrasts, all per-stage rows, update times, and example counts are in `{raw.relative_to(ROOT).as_posix()}`.

## Interpretation limits

EDRN's support count is directly stressed by this design, but it still uses symbolic input and a small key-value table. Four confirmations provide more training observations than one, so comparisons across confirmation conditions measure both evidence threshold and exposure amount; within each condition, model comparisons use identical streams. Replay processes more examples per optimizer step. No language or learned-parser claim follows.

## Reproduction

Run `python scripts/run_m03_revision_confirmation_sweep_v01.py` with the lab's CPU environment. The runner records configs, seeds, raw per-stage metrics, and across-seed summaries.
""",encoding='utf-8')
    plot=ROOT/'results/plots'/f"{out['experiment_id']}_V01.svg";plot.parent.mkdir(parents=True,exist_ok=True)
    W,H=920,470;left,right,top,bottom=85,30,60,110;chart_h=H-top-bottom;chart_w=W-left-right
    colors={'edrn_v04_packed':'#2563eb','last_write':'#64748b','mlp_replay':'#d97706'};labels={'edrn_v04_packed':'EDRN','last_write':'Last write','mlp_replay':'Replay MLP'};bars=[]
    group_w=chart_w/len(CONDITIONS);bar_w=28
    for ci,condition in enumerate(CONDITIONS):
        center=left+group_w*(ci+.5)
        for mi,model in enumerate(colors):
            value=summary[condition['name']][model]['accuracy']['mean'];x=center+(mi-1)*(bar_w+7)-bar_w/2;y=top+chart_h*(1-value)
            bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{chart_h*value:.1f}" fill="{colors[model]}"/><text x="{x+bar_w/2:.1f}" y="{y-7:.1f}" text-anchor="middle" font-size="10">{value:.2f}</text>')
        label=condition['name'].replace('_',' ');bars.append(f'<text x="{center:.1f}" y="{H-bottom+25}" text-anchor="middle" font-size="11">{label}</text>')
    grid=''.join(f'<line x1="{left}" x2="{W-right}" y1="{top+chart_h*(1-v):.1f}" y2="{top+chart_h*(1-v):.1f}" stroke="#e5e7eb"/><text x="{left-10}" y="{top+chart_h*(1-v)+4:.1f}" text-anchor="end" font-size="11">{v:.1f}</text>' for v in (0,.25,.5,.75,1.))
    legend=''.join(f'<rect x="{left+i*165}" y="{H-28}" width="13" height="13" fill="{colors[m]}"/><text x="{left+i*165+19}" y="{H-17}" font-size="11">{labels[m]}</text>' for i,m in enumerate(colors))
    plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="28" text-anchor="middle" font-size="18">Late-stage accuracy under revision evidence schedules</text><text x="20" y="{top+chart_h/2}" text-anchor="middle" font-size="12" transform="rotate(-90 20 {top+chart_h/2})">Accuracy</text>{grid}{"".join(bars)}{legend}</svg>',encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':{k:{m:{'accuracy':v['accuracy'],'revision_accuracy':v['revision_accuracy'],'stable_retention':v['stable_retention']} for m,v in z.items() if m in models} for k,z in summary.items()}},indent=2))
if __name__=='__main__':main()
