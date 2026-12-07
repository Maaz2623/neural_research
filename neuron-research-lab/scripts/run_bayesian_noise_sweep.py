"""Fresh-seed noise-rate sweep for Bayesian and event-driven memory rules."""
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import BayesianRelationalNeuronV05,BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV03,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from datasets.synthetic.relational_stream import make_episode_repeated_evidence

def eval_one(kind,episodes,c,probs):
    scores=[];sizes=[];writes=[];elapsed=0.
    for evs in episodes:
        if kind=='bayes_v05':m=BayesianRelationalNeuronV05(c['values'],*probs)
        elif kind=='bayes_v06_packed':m=BayesianRelationalNeuronV06(c['contexts'],c['subjects'],c['relations'],c['values'],*probs)
        elif kind=='edrn_v03':m=EventDrivenRelationalNeuronV03(c['support_threshold'],c['evidence_window'])
        elif kind=='edrn_v04_packed':m=EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],c['support_threshold'],c['evidence_window'])
        else:m=LastWriteRelationalMemory()
        good=total=0;t=time.perf_counter()
        for i,e in enumerate(evs):
            if e['kind']=='observe':m.observe(e) if kind=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if kind=='last_write' else m.step(e,i);good+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;scores.append(good/total);sizes.append(m.state_bytes_estimate());writes.append(m.writes)
    return {'accuracy':float(np.mean(scores)),'episode_accuracy_std':float(np.std(scores,ddof=1)),'processing_seconds_per_episode':elapsed/len(episodes),'state_bytes':float(np.mean(sizes)),'writes':float(np.mean(writes))}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_bayesian_noise_sweep_v10.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));started=datetime.now(timezone.utc).isoformat();runs=[];methods=('bayes_v05','bayes_v06_packed','edrn_v03','edrn_v04_packed','last_write')
    for noise in c['noise_rates']:
        redundant=1-c['revision_probability']-noise
        if redundant<0:raise ValueError('noise + revision exceeds 1')
        probs=(redundant,c['revision_probability'],noise)
        for seed in c['seeds']:
            ep=[make_episode_repeated_evidence(seed*1000000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],probs) for i in range(c['episodes_per_seed'])]
            for m in methods:runs.append({'seed':seed,'noise_rate':noise,'architecture':m,**eval_one(m,ep,c,probs)})
    summary=[]
    for noise in c['noise_rates']:
        for method in methods:
            rr=[r for r in runs if r['noise_rate']==noise and r['architecture']==method];summary.append({'noise_rate':noise,'architecture':method,**{k:{'mean':float(np.mean([r[k] for r in rr])),'std':float(np.std([r[k] for r in rr],ddof=1))} for k in ('accuracy','processing_seconds_per_episode','state_bytes','writes')}})
    result={'config':c,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':{'python':sys.version,'platform':__import__('platform').platform(),'numpy':np.__version__,'device':'cpu'},'protocol':'persistent revisions vs transient noise; final delayed queries; exact event rate given to Bayesian filter; five fresh seeds, 256 episodes/seed/condition','runs':runs,'summary':summary}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {started}",f"- Config: `{json.dumps(c)}`",f"- Environment: `{json.dumps(result['environment'])}`",'- Question: does Bayesian relational filtering gain accuracy over last-write when noise varies relative to real revisions?','- Bayesian filter receives the exact generator rates (oracle calibration); event labels remain hidden. Other event memories receive only observations.','- Identical fresh test episodes per seed and noise rate are replayed across all four methods. Five seeds, 256 episodes per seed per condition. Revision probability is fixed at 0.35; redundant probability fills the remainder.','', '## Mean ± sample SD across five seeds','']
    for s in summary:lines.append(f"- Noise {s['noise_rate']:.2f}, **{s['architecture']}**: accuracy {s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f}; state {s['state_bytes']['mean']:.0f} B; writes {s['writes']['mean']:.1f}; processing {s['processing_seconds_per_episode']['mean']:.6f}s/episode.")
    lines+=['','- Interpretation: this tests an oracle-calibrated Bayesian mechanism, not online estimation of unknown event rates. Compare accuracy and cost at each noise condition; no cross-condition aggregate is reported.',f"- Raw record: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8')
    # Lines show accuracy trade-off across the sweep.
    plot=ROOT/'results/plots'/f"{c['experiment_id']}_{stamp}.svg";W,H=980,430;L,R,T,B=78,30,55,75;PW,PH=W-L-R,H-T-B;colors={'bayes_v05':'#167c80','bayes_v06_packed':'#14805e','edrn_v03':'#8a6fb0','edrn_v04_packed':'#cf7a42','last_write':'#54799d'};ss=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fbfaf7"/><text x="{W/2}" y="27" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Accuracy as transient noise increases</text>']
    for tick in range(0,101,20):
        y=T+PH*(1-tick/100);ss.append(f'<line x1="{L}" y1="{y}" x2="{W-R}" y2="{y}" stroke="#ddd"/><text x="{L-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
    for method in methods:
        pts=[]
        for noise in c['noise_rates']:
            s=next(z for z in summary if z['noise_rate']==noise and z['architecture']==method);x=L+PW*noise/.55;y=T+PH*(1-s['accuracy']['mean']);pts.append((x,y,s))
        ss.append(f'<polyline fill="none" stroke="{colors[method]}" stroke-width="3" points="'+ ' '.join(f'{x:.1f},{y:.1f}' for x,y,_ in pts)+'"/>')
        for x,y,s in pts:ss.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[method]}"/><title>{method}, noise {s["noise_rate"]}: {s["accuracy"]["mean"]:.3f} ± {s["accuracy"]["std"]:.3f}</title>')
    for noise in c['noise_rates']:
        x=L+PW*noise/.55;ss.append(f'<text x="{x:.1f}" y="{H-45}" text-anchor="middle" font-family="Arial" font-size="11">{noise:.2f}</text>')
    ss.append(f'<text x="{W/2}" y="{H-18}" text-anchor="middle" font-family="Arial" font-size="12">Noise rate (revision rate fixed at 0.35)</text>')
    for i,m in enumerate(methods):ss.append(f'<line x1="{L+10+i*175}" y1="{H-4}" x2="{L+34+i*175}" y2="{H-4}" stroke="{colors[m]}" stroke-width="3"/><text x="{L+40+i*175}" y="{H}" font-family="Arial" font-size="10">{m}</text>')
    ss.append('</svg>');plot.write_text('\n'.join(ss),encoding='utf-8');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
