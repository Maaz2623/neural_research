"""Paired held-out comparison for Bayesian relational belief updates."""
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import BayesianRelationalNeuronV05,EventDrivenRelationalNeuronV02,EventDrivenRelationalNeuronV03,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from datasets.synthetic.relational_stream import make_episode_repeated_evidence

def evaluate(name,episodes,c):
    scores=[];writes=[];sizes=[];elapsed=0.;probs=(c['redundant_probability'],c['revision_probability'],c['noise_probability'])
    for events in episodes:
        if name=='edrn_v02':m=EventDrivenRelationalNeuronV02()
        elif name=='edrn_v03':m=EventDrivenRelationalNeuronV03(2,24)
        elif name=='edrn_v04_packed':m=EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],2,24)
        elif name=='bayes_v05':m=BayesianRelationalNeuronV05(c['values'],*probs)
        else:m=LastWriteRelationalMemory()
        correct=total=0;t=time.perf_counter()
        for i,e in enumerate(events):
            if e['kind']=='observe':m.observe(e) if name=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if name=='last_write' else m.step(e,i);correct+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;scores.append(correct/total);writes.append(m.writes);sizes.append(m.state_bytes_estimate())
    return {'accuracy':float(np.mean(scores)),'episode_accuracy_std':float(np.std(scores,ddof=1)),'processing_seconds_per_episode':elapsed/len(episodes),'mean_relation_writes':float(np.mean(writes)),'mean_state_bytes_estimate':float(np.mean(sizes))}

def write_svg(path,summary):
    names=list(summary);W,H=930,430;L,R,T,B=75,25,54,85;pw,ph=W-L-R,H-T-B;gap=18;bw=(pw-gap*(len(names)-1))/len(names);colors=['#167c80','#8a6fb0','#cf7a42','#54799d','#168a5b','#77766f'];s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fbfaf7"/><text x="{W/2}" y="28" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Held-out relational recall — accuracy ± SD</text>']
    for tick in range(0,101,20):
        y=T+ph*(1-tick/100);s.append(f'<line x1="{L}" y1="{y}" x2="{W-R}" y2="{y}" stroke="#ddd"/><text x="{L-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
    for i,n in enumerate(names):
        x=L+i*(bw+gap);v=summary[n]['accuracy']['mean'];sd=summary[n]['accuracy']['std'];y=T+ph*(1-v);err=ph*sd;s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{T+ph-y:.1f}" rx="4" fill="{colors[i%len(colors)]}"/><line x1="{x+bw/2:.1f}" y1="{y-err:.1f}" x2="{x+bw/2:.1f}" y2="{y+err:.1f}" stroke="#222" stroke-width="2"/><text x="{x+bw/2:.1f}" y="{y-7:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{v:.3f}</text><text x="{x+bw/2:.1f}" y="{H-57}" text-anchor="middle" font-family="Arial" font-size="11">{n}</text><text x="{x+bw/2:.1f}" y="{H-36}" text-anchor="middle" font-family="Arial" font-size="10">{summary[n]['parameters']['mean']:.0f} params</text>')
    s.append('</svg>');path.write_text('\n'.join(s),encoding='utf-8')

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_bayesian_relational_v09.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));paired=json.loads((ROOT/'results/raw'/c['paired_neural_run']).read_text(encoding='utf-8'));started=datetime.now(timezone.utc).isoformat();names=('edrn_v02','edrn_v03','edrn_v04_packed','bayes_v05','last_write');rows={n:[] for n in names};probs=(c['redundant_probability'],c['revision_probability'],c['noise_probability'])
    for seed in c['seeds']:
        eps=[make_episode_repeated_evidence(seed*1000000+500000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],probs) for i in range(c['test_episodes'])]
        for n in names:rows[n].append({'seed':seed,**evaluate(n,eps,c)})
    summary={}
    for n,rr in rows.items():summary[n]={k:{'mean':float(np.mean([x[k] for x in rr])),'std':float(np.std([x[k] for x in rr],ddof=1))} for k in ('accuracy','processing_seconds_per_episode','mean_relation_writes','mean_state_bytes_estimate')};summary[n]['parameters']={'mean':0.,'std':0.}
    for n in ('rnn','gru','lstm'):
        rr=[x for x in paired['runs'] if x['architecture']==n];summary[n]={k:{'mean':float(np.mean([x[k] for x in rr])),'std':float(np.std([x[k] for x in rr],ddof=1))} for k in ('accuracy','parameters','train_seconds','inference_seconds','peak_rss_bytes_sampled')}
    env={'platform':paired['environment']['platform'],'python':paired['environment']['python'],'torch':paired['environment']['torch'],'numpy':paired['environment']['numpy'],'device':'cpu','paired_neural_run':c['paired_neural_run']};res={'config':c,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':env,'probabilities_provided_to_model':probs,'memory_runs':rows,'summary':summary}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(res,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {started}",f"- Config: `{json.dumps(c)}`",f"- Environment: `{json.dumps(env)}`",'- Research question: does per-relation Bayesian filtering improve recall when persistent revisions and transient noise share the same observation format?','- Representation: maintain a probability distribution over the possible true values for each relation. On an observation y, posterior mass for y is proportional to `belief[y] * p_redundant + (1-belief[y]) * p_revision/(V-1)`; mass for other states is proportional to their prior belief times `p_noise/(V-1)`. Normalize and answer with the maximum-posterior value.','- Prior: this first version is given the generator probabilities (0.30 redundant, 0.35 revision, 0.35 noise). The network does not receive per-event labels. This is an oracle-calibrated mechanism check, not an unsupervised rate-estimation result.','- Protocol: replay the same five held-out seeds/episodes as V07/V08. RNN/GRU/LSTM metrics are paired from V07, using identical training and evaluation data.','- Metrics: final delayed recall, per-episode CPU processing time and estimated stored state; neural baseline parameter counts, training/inference time and sampled RSS are from the paired V07 run.','', '## Mean ± sample SD across five seeds','']
    for n,v in summary.items():
        if n in ('rnn','gru','lstm'):lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; params {v['parameters']['mean']:.0f}; train {v['train_seconds']['mean']:.2f}s; inference {v['inference_seconds']['mean']:.3f}s (paired V07).")
        else:lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; writes {v['mean_relation_writes']['mean']:.1f}; state estimate {v['mean_state_bytes_estimate']['mean']:.0f} B; processing {v['processing_seconds_per_episode']['mean']:.6f}s/episode.")
    lines+=['','- Interpretation: only this known-probability synthetic stream is tested. A winning result would motivate an online rate estimator and fresh-seed confirmation; it would not establish a general language-learning advantage.',f"- Paired neural source: `{c['paired_neural_run']}`",f"- Raw record: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8');plot=ROOT/'results/plots'/f"{c['experiment_id']}_{stamp}.svg";write_svg(plot,summary);print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
