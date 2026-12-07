"""Tune a single-state score-gradient noise estimator on validation streams."""
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import GradientBayesianRelationalNeuronV08,LastWriteRelationalMemory
from datasets.synthetic.relational_stream import make_episode_switching_noise

def evaluate(events,c,step):
    m=GradientBayesianRelationalNeuronV08(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability'],c['initial_noise'],step);good=total=0;t=time.perf_counter()
    for i,e in enumerate(events):
        if e['kind']=='observe':m.step(e,i)
        else:good+=int(m.step(e,i)==e['value']);total+=1
    return {'accuracy':good/total,'estimated_noise_rate_final':m.estimated_noise_rate(),'processing_seconds_per_episode':time.perf_counter()-t,'state_bytes':m.state_bytes_estimate()}

def evaluate_last_write(events):
    m=LastWriteRelationalMemory();good=total=0;t=time.perf_counter()
    for e in events:
        if e['kind']=='observe':m.observe(e)
        else:good+=int(m.query(e)==e['value']);total+=1
    return {'accuracy':good/total,'processing_seconds_per_episode':time.perf_counter()-t,'state_bytes':m.state_bytes_estimate()}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_score_rate_tuning_v15.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));start=datetime.now(timezone.utc).isoformat();rows=[]
    for seed in c['validation_seeds']:
        eps=[make_episode_switching_noise(seed*1000000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],c['revision_probability'],tuple(c['noise_rates']),c['switch_fraction']) for i in range(c['episodes_per_seed'])]
        for lr in c['rate_steps']:
            for ep in eps:rows.append({'seed':seed,'rate_step':lr,**evaluate(ep,c,lr)})
        for ep in eps:rows.append({'seed':seed,'rate_step':'last_write',**evaluate_last_write(ep)})
    summary=[]
    for lr in c['rate_steps']:
        rr=[r for r in rows if r['rate_step']==lr];summary.append({'rate_step':lr,**{k:{'mean':float(np.mean([r[k] for r in rr])),'std':float(np.std([r[k] for r in rr],ddof=1))} for k in ('accuracy','estimated_noise_rate_final','processing_seconds_per_episode','state_bytes')}})
    rr=[r for r in rows if r['rate_step']=='last_write'];summary.append({'rate_step':'last_write',**{k:{'mean':float(np.mean([r[k] for r in rr])),'std':float(np.std([r[k] for r in rr],ddof=1))} for k in ('accuracy','processing_seconds_per_episode','state_bytes')}})
    chosen=max((s for s in summary if isinstance(s['rate_step'],float)),key=lambda x:x['accuracy']['mean']);result={'config':c,'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),'protocol':'validation only; 720 updates, noise 0.05→0.50, revision rate fixed/known at 0.35','runs':rows,'summary':summary,'selected_by_validation_accuracy':chosen['rate_step']};stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {start}",f"- Config: `{json.dumps(c)}`",'- Validation-only tuning: selected rate step needs fresh-seed confirmation.','- Single categorical belief vector per relation; one score update changes the noise-rate estimate per observation. Revision rate is supplied.','- Each stream has 720 updates and shifts noise from 0.05 to 0.50 midway; five seeds and 64 episodes per seed.','', '## Mean ± sample SD across five seeds','']
    for s in summary:
        label=f"Step {s['rate_step']:.3f}" if isinstance(s['rate_step'],float) else s['rate_step']
        lines.append(f"- {label}: accuracy {s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f}; final noise estimate {s.get('estimated_noise_rate_final',{}).get('mean',float('nan')):.3f}; time {s['processing_seconds_per_episode']['mean']:.5f}s; state {s['state_bytes']['mean']:.0f} B.")
    lines += ['',f"- Validation-selected step: {chosen['rate_step']:.3f}.",f"- Raw: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'selected':chosen['rate_step'],'summary':summary},indent=2))
if __name__=='__main__':main()
