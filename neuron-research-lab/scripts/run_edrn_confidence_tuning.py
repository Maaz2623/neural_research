"""Tune v0.3 evidence support/window on a validation stream, not a final test."""
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import EventDrivenRelationalNeuronV02,EventDrivenRelationalNeuronV03,LastWriteRelationalMemory
from datasets.synthetic.relational_stream import make_episode_repeated_evidence

def evaluate(name,episodes,threshold=2,window=12):
    scores=[];writes=[];sizes=[];elapsed=0.
    for events in episodes:
        m=EventDrivenRelationalNeuronV02() if name=='edrn_v02' else LastWriteRelationalMemory() if name=='last_write' else EventDrivenRelationalNeuronV03(threshold,window)
        correct=total=0;t=time.perf_counter()
        for i,e in enumerate(events):
            if e['kind']=='observe':m.observe(e) if name=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if name=='last_write' else m.step(e,i);correct+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;scores.append(correct/total);writes.append(m.writes);sizes.append(m.state_bytes_estimate())
    return {'accuracy':float(np.mean(scores)),'episode_accuracy_std':float(np.std(scores,ddof=1)),'processing_seconds_per_episode':elapsed/len(episodes),'mean_writes':float(np.mean(writes)),'mean_state_bytes_estimate':float(np.mean(sizes))}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_edrn_confidence_tuning_v06.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));started=datetime.now(timezone.utc).isoformat();rows=[]
    probs=(c['redundant_probability'],c['revision_probability'],c['noise_probability'])
    for seed in c['validation_seeds']:
        eps=[make_episode_repeated_evidence(seed*1000000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],probs) for i in range(c['episodes_per_seed'])]
        for name,t,w in [('edrn_v02',0,0),('last_write',0,0)]+[(f'v03_t{t}_w{w}',t,w) for t in c['support_thresholds'] for w in c['evidence_windows']]:
            rows.append({'seed':seed,'architecture':name,'threshold':t,'window':w,**evaluate(name,eps,t,w)})
    names=list(dict.fromkeys(r['architecture'] for r in rows));summary={}
    for n in names:
        rr=[r for r in rows if r['architecture']==n];summary[n]={k:{'mean':float(np.mean([r[k] for r in rr])),'std':float(np.std([r[k] for r in rr],ddof=1))} for k in ('accuracy','processing_seconds_per_episode','mean_writes','mean_state_bytes_estimate')}
    result={'config':c,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'protocol':'validation-only replay of independent continuous streams; revisions persist, noise is one-off, final queries occur after all 108 updates','runs':rows,'summary':summary}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {started}",f"- Validation config: `{json.dumps(c)}`",'- Purpose: tune the v0.3 support threshold and evidence horizon using validation seeds only. These scores must not be reported as a fresh-seed confirmation.','- Identical validation episodes are replayed for all candidate policies. The event stream has 36 initial bindings, 108 updates, then final delayed recall.','', '## Mean ± sample SD across five validation seeds','']
    for n,v in summary.items():lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; writes {v['mean_writes']['mean']:.1f}; state {v['mean_state_bytes_estimate']['mean']:.0f} B; processing {v['processing_seconds_per_episode']['mean']:.6f}±{v['processing_seconds_per_episode']['std']:.6f}s/episode.")
    best=max((n for n in names if n.startswith('v03_')),key=lambda n:summary[n]['accuracy']['mean']);result['selected_candidate_by_validation_accuracy']=best;raw.write_text(json.dumps(result,indent=2),encoding='utf-8');lines += ['',f'- Highest validation accuracy setting: `{best}`. This selection is exploratory and requires confirmation on fresh seeds.', '- Next: run a held-out seed comparison of the selected v0.3 setting with v0.2, last-write, RNN, GRU, and LSTM; do not retune on that held-out set.',f"- Raw record: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8')
    # Compact SVG validation chart, useful for choosing a follow-up without treating it as a test result.
    plot=ROOT/'results/plots'/f"{c['experiment_id']}_{stamp}.svg";W,H=1030,450;left,top,bottom=70,55,85;pw,ph=W-left-25,H-top-bottom;colors=['#167c80','#8a6fb0','#cf7a42','#54799d','#9d5960','#77766f'];bw=40;gap=12;items=names
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fbfaf7"/><text x="{W/2}" y="28" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Validation accuracy — v0.3 evidence-rule sweep</text>']
    for tick in range(0,101,20):
        y=top+ph*(1-tick/100);svg.append(f'<line x1="{left}" y1="{y}" x2="{W-25}" y2="{y}" stroke="#ddd"/><text x="{left-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
    for i,n in enumerate(items):
        x=left+10+i*(bw+gap);v=summary[n]['accuracy']['mean'];sd=summary[n]['accuracy']['std'];y=top+ph*(1-v);err=ph*sd
        svg.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{top+ph-y}" fill="{colors[i%len(colors)]}" rx="3"/><line x1="{x+bw/2}" y1="{y-err}" x2="{x+bw/2}" y2="{y+err}" stroke="#222" stroke-width="2"/><text x="{x+bw/2}" y="{H-58}" text-anchor="middle" font-family="Arial" font-size="10">{n.replace("v03_","")}</text><text x="{x+bw/2}" y="{y-6}" text-anchor="middle" font-family="Arial" font-size="10">{v:.2f}</text>')
    svg.append('</svg>');plot.write_text('\n'.join(svg),encoding='utf-8');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),'selected':best,'summary':summary},indent=2))
if __name__=='__main__':main()
