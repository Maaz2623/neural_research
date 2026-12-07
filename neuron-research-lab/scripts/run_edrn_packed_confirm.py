"""Compare packed v0.4 with v0.2/v0.3/last-write and paired V07 baselines."""
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import EventDrivenRelationalNeuronV02,EventDrivenRelationalNeuronV03,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from datasets.synthetic.relational_stream import make_episode_repeated_evidence

def evaluate(name,episodes,c):
    per=[];writes=[];sizes=[];elapsed=0.
    for events in episodes:
        if name=='edrn_v02':m=EventDrivenRelationalNeuronV02()
        elif name=='edrn_v03':m=EventDrivenRelationalNeuronV03(c['support_threshold'],c['evidence_window'])
        elif name=='edrn_v04_packed':m=EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],c['support_threshold'],c['evidence_window'])
        else:m=LastWriteRelationalMemory()
        correct=total=0;t=time.perf_counter()
        for i,e in enumerate(events):
            if e['kind']=='observe':m.observe(e) if name=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if name=='last_write' else m.step(e,i);correct+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;per.append(correct/total);writes.append(m.writes);sizes.append(m.state_bytes_estimate())
    return {'accuracy':float(np.mean(per)),'episode_accuracy_std':float(np.std(per,ddof=1)),'processing_seconds_per_episode':elapsed/len(episodes),'mean_relation_writes':float(np.mean(writes)),'mean_state_bytes_estimate':float(np.mean(sizes))}

def svg(path,summary):
    names=list(summary);W,H=930,430;left,right,top,bottom=75,25,54,85;pw=W-left-right;ph=H-top-bottom;gap=18;bw=(pw-gap*(len(names)-1))/len(names);colors=['#167c80','#8a6fb0','#cf7a42','#54799d','#9d5960','#77766f'];s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fbfaf7"/><text x="{W/2}" y="28" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Held-out delayed relational recall — mean accuracy ± SD</text>']
    for tick in range(0,101,20):
        y=top+ph*(1-tick/100);s.append(f'<line x1="{left}" y1="{y}" x2="{W-right}" y2="{y}" stroke="#ddd"/><text x="{left-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
    for i,n in enumerate(names):
        x=left+i*(bw+gap);v=summary[n]['accuracy']['mean'];sd=summary[n]['accuracy']['std'];y=top+ph*(1-v);err=ph*sd
        s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{top+ph-y:.1f}" rx="4" fill="{colors[i%len(colors)]}"/><line x1="{x+bw/2:.1f}" y1="{y-err:.1f}" x2="{x+bw/2:.1f}" y2="{y+err:.1f}" stroke="#222" stroke-width="2"/><text x="{x+bw/2:.1f}" y="{y-7:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{v:.3f}</text><text x="{x+bw/2:.1f}" y="{H-57}" text-anchor="middle" font-family="Arial" font-size="11">{n}</text><text x="{x+bw/2:.1f}" y="{H-36}" text-anchor="middle" font-family="Arial" font-size="10">{summary[n]['parameters']['mean']:.0f} params</text>')
    s.append('</svg>');path.write_text('\n'.join(s),encoding='utf-8')

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_edrn_packed_confirm_v08.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));pair=ROOT/'results/raw'/c['paired_neural_run'];base=json.loads(pair.read_text(encoding='utf-8'));started=datetime.now(timezone.utc).isoformat();probs=(c['redundant_probability'],c['revision_probability'],c['noise_probability']);memory_runs={n:[] for n in ('edrn_v02','edrn_v03','edrn_v04_packed','last_write')}
    for seed in c['seeds']:
        eps=[make_episode_repeated_evidence(seed*1000000+500000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],probs) for i in range(c['test_episodes'])]
        for n in memory_runs:memory_runs[n].append({'seed':seed,**evaluate(n,eps,c)})
    summary={}
    for n,rows in memory_runs.items():summary[n]={k:{'mean':float(np.mean([r[k] for r in rows])),'std':float(np.std([r[k] for r in rows],ddof=1))} for k in ('accuracy','processing_seconds_per_episode','mean_relation_writes','mean_state_bytes_estimate')};summary[n]['parameters']={'mean':0.,'std':0.}
    for n in ('rnn','gru','lstm'):
        rows=[r for r in base['runs'] if r['architecture']==n];summary[n]={k:{'mean':float(np.mean([r[k] for r in rows])),'std':float(np.std([r[k] for r in rows],ddof=1))} for k in ('accuracy','parameters','train_seconds','inference_seconds','peak_rss_bytes_sampled')}
    env={'paired_neural_result':c['paired_neural_run'],'platform':base['environment']['platform'],'python':base['environment']['python'],'torch':base['environment']['torch'],'numpy':base['environment']['numpy'],'device':'cpu'};result={'config':c,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':env,'paired_neural_result':c['paired_neural_run'],'memory_runs':memory_runs,'summary':summary}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {started}",f"- Config: `{json.dumps(c)}`",f"- Environment: `{json.dumps(env)}`",'- Research question: can packed per-slot evidence state preserve v0.3 behavior while reducing memory and processing overhead?','- Hypothesis: primitive arrays will reduce Python object overhead without changing the v0.3 update decisions.','- Protocol: exact same five held-out seeds and generated test episodes as V07. The recurrent baseline scores are paired from V07, not retrained. Memory policies are replayed directly on identical streams.','- Representation: dense fixed-slot arrays encode stable value, provisional value, support count, and evidence timestamp. This introduces a bounded, known slot universe and is not directly applicable to unbounded entities without an allocation layer.','', '## Mean ± sample SD across five paired seeds','']
    for n,v in summary.items():
        if n in ('rnn','gru','lstm'):lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; params {v['parameters']['mean']:.0f}; train {v['train_seconds']['mean']:.2f}s; inference {v['inference_seconds']['mean']:.3f}s; sampled RSS {v['peak_rss_bytes_sampled']['mean']:.0f} B (paired V07 run).")
        else:lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; writes {v['mean_relation_writes']['mean']:.1f}; state estimate {v['mean_state_bytes_estimate']['mean']:.0f} B; processing {v['processing_seconds_per_episode']['mean']:.6f}s/episode.")
    lines += ['', '- State-size caveat: packed representation includes four array headers and buffers via `sys.getsizeof`; dictionary estimates include Python keys and values. This is comparable as an in-process object estimate, but excludes interpreter/shared runtime overhead and is not peak RSS.', '- Decision: keep packed storage only if replayed behavior matches v0.3 and its measured resource profile improves. This benchmark does not test open-world slot creation or unseen IDs.', f"- Paired recurrent baseline source: `{c['paired_neural_run']}`",f"- Raw record: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8');plot=ROOT/'results/plots'/f"{c['experiment_id']}_{stamp}.svg";svg(plot,summary);print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
