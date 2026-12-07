"""Validation tuning of model-weight forgetting with dense rate evidence."""
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import AdaptiveBayesianRelationalNeuronV07,BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from datasets.synthetic.relational_stream import make_episode_switching_noise

def evaluate(name,eps,c,forgetting=.02):
    rows=[];elapsed=0.;average_noise=[]
    for events in eps:
        if name.startswith('adaptive'):
            m=AdaptiveBayesianRelationalNeuronV07(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability'],c['noise_candidates'],forgetting)
        elif name=='known_mean':
            pn=sum(c['noise_rates'])/2;pr=c['revision_probability'];m=BayesianRelationalNeuronV06(c['contexts'],c['subjects'],c['relations'],c['values'],1-pr-pn,pr,pn)
        elif name=='edrn_v04':m=EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],c['support_threshold'],c['evidence_window'])
        else:m=LastWriteRelationalMemory()
        good=total=0;t=time.perf_counter()
        for i,e in enumerate(events):
            if e['kind']=='observe':m.observe(e) if name=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if name=='last_write' else m.step(e,i);good+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;rows.append(good/total)
        if name.startswith('adaptive'):average_noise.append(m.estimated_noise_rate())
    return {'accuracy':float(np.mean(rows)),'accuracy_std_episode':float(np.std(rows,ddof=1)),'estimated_noise_rate_final':float(np.mean(average_noise)) if average_noise else None,'processing_seconds_per_episode':elapsed/len(eps)}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_online_rate_tuning_v13.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));start=datetime.now(timezone.utc).isoformat();rows=[]
    for seed in c['validation_seeds']:
        eps=[make_episode_switching_noise(seed*1000000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],c['revision_probability'],tuple(c['noise_rates']),c['switch_fraction']) for i in range(c['episodes_per_seed'])]
        for f in c['forgetting_values']:rows.append({'seed':seed,'architecture':f'adaptive_forgetting_{f:g}','forgetting':f,**evaluate('adaptive',eps,c,f)})
        for name in ('known_mean','edrn_v04','last_write'):rows.append({'seed':seed,'architecture':name,**evaluate(name,eps,c)})
    names=list(dict.fromkeys(r['architecture'] for r in rows));summary={}
    for n in names:
        rr=[r for r in rows if r['architecture']==n];summary[n]={k:{'mean':float(np.mean([r[k] for r in rr if r[k] is not None])),'std':float(np.std([r[k] for r in rr if r[k] is not None],ddof=1))} for k in ('accuracy','estimated_noise_rate_final','processing_seconds_per_episode') if any(r[k] is not None for r in rr)}
    selected=max((n for n in names if n.startswith('adaptive')),key=lambda n:summary[n]['accuracy']['mean']);result={'config':c,'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),'protocol':'validation-only; 720 updates per episode; noise switches 0.05→0.50 midway; revision rate fixed at 0.35; rate hypotheses supplied as a grid; revision rate supplied','runs':rows,'summary':summary,'selected_by_accuracy':selected};stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Start UTC: {start}",f"- Config: `{json.dumps(c)}`",'- Validation only: these results select forgetting strength and are not a held-out claim.','- Each stream has 36 relation slots and 720 updates, giving much denser repeated evidence than V12. Noise shifts from 0.05 to 0.50 at midpoint; revision probability remains 0.35.','- Adaptive filter receives the revision rate and a grid of possible noise rates but not the true noise rate. Candidate model weights use recency forgetting.','', '## Mean ± sample SD over five validation seeds','']
    for n,v in summary.items():lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; final estimated noise {v.get('estimated_noise_rate_final',{}).get('mean',float('nan')):.3f}; processing {v['processing_seconds_per_episode']['mean']:.5f}s/episode.")
    lines += ['',f'- Accuracy-selected setting: `{selected}`. Confirm only on fresh seeds.',f"- Raw: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'selected':selected,'summary':summary},indent=2))
if __name__=='__main__':main()
