"""Fresh-seed comparison of single-state adaptive Bayesian updates."""
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import AdaptiveBayesianRelationalNeuronV07,AdaptiveEventMemoryV09,AdaptiveSparseBayesianRelationalNeuronV11,BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV04,GradientBayesianRelationalNeuronV08,LastWriteRelationalMemory,SparseBayesianRelationalNeuronV10
from datasets.synthetic.relational_stream import make_episode_switching_noise,corrupt_relation_keys

def run(name,eps,c):
    rows=[];elapsed=0.
    for events in eps:
        if name=='score_online':m=GradientBayesianRelationalNeuronV08(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability'],c['initial_noise'],c['rate_step'])
        elif name=='candidate_online':m=AdaptiveEventMemoryV09(c['contexts'],c['subjects'],c['relations'],c['values'],c.get('candidate_window',48),c['revision_probability'],c['initial_noise'],c.get('candidate_forgetting',.02))
        elif name=='sparse_known':m=SparseBayesianRelationalNeuronV10(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability'],sum(c['noise_rates'])/2)
        elif name=='sparse_online':m=AdaptiveSparseBayesianRelationalNeuronV11(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability'],c.get('initial_noise',.25),c.get('rate_step',.002))
        elif name=='ensemble_online':m=AdaptiveBayesianRelationalNeuronV07(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability'],(.05,.15,.25,.35,.45,.55),.02)
        elif name=='known_mean':
            pn=sum(c['noise_rates'])/2;pr=c['revision_probability'];m=BayesianRelationalNeuronV06(c['contexts'],c['subjects'],c['relations'],c['values'],1-pr-pn,pr,pn)
        elif name=='packed_edrn':m=EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],c['support_threshold'],c['evidence_window'])
        else:m=LastWriteRelationalMemory()
        good=total=0;t=time.perf_counter()
        for i,e in enumerate(events):
            if e['kind']=='observe':m.observe(e) if name=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if name=='last_write' else m.step(e,i);good+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;row={'accuracy':good/total,'state_bytes':m.state_bytes_estimate(),'writes':m.writes}
        if name in ('score_online','ensemble_online','candidate_online','sparse_online'):row['estimated_noise_final']=m.estimated_noise_rate()
        rows.append(row)
    keys=rows[0].keys();return {k:{'mean':float(np.mean([r[k] for r in rows])),'std':float(np.std([r[k] for r in rows],ddof=1))} for k in keys}|{'processing_seconds_per_episode':{'mean':elapsed/len(eps),'std':float('nan')}}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_score_rate_confirm_v16.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));start=datetime.now(timezone.utc).isoformat();methods=('sparse_online','sparse_known','candidate_online','score_online','ensemble_online','known_mean','packed_edrn','last_write');results={}
    for name in methods:
        results[name]=[]
        for seed in c['seeds']:
            eps=[corrupt_relation_keys(make_episode_switching_noise(seed*1000000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],c['revision_probability'],tuple(c['noise_rates']),c['switch_fraction']),seed*1000000+i+700000,c.get('key_noise_probability',0.),c['contexts'],c['subjects'],c['relations']) for i in range(c['episodes_per_seed'])]
            results[name].append({'seed':seed,**run(name,eps,c)})
    summary={}
    for name,rr in results.items():
        keys=rr[0].keys()-{'seed'};summary[name]={k:{'mean':float(np.mean([r[k]['mean'] for r in rr])),'std':float(np.std([r[k]['mean'] for r in rr],ddof=1))} for k in keys}
    diff=[results['score_online'][i]['accuracy']['mean']-results['last_write'][i]['accuracy']['mean'] for i in range(len(c['seeds']))];cand_diff=[results['candidate_online'][i]['accuracy']['mean']-results['last_write'][i]['accuracy']['mean'] for i in range(len(c['seeds']))];paired={'score_online_minus_last_write_mean':float(np.mean(diff)),'score_online_minus_last_write_sd':float(np.std(diff,ddof=1)),'candidate_online_minus_last_write_mean':float(np.mean(cand_diff)),'candidate_online_minus_last_write_sd':float(np.std(cand_diff,ddof=1))};res={'config':c,'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),'protocol':f"{len(c['seeds'])} paired seeds × {c['episodes_per_seed']} episodes; {c['updates_per_episode']} updates; noise shifts {c['noise_rates'][0]}→{c['noise_rates'][1]}; revision probability {c['revision_probability']} given; per-field key corruption {c.get('key_noise_probability',0.)}",'per_seed':results,'summary':summary,'paired_difference':paired};stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(res,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {start}",f"- Config: `{json.dumps(c)}`",'- Paired comparison of adaptive and sparse relational-memory methods.',f"- Each method receives the same generated streams per seed. Online methods estimate noise; fixed-rate Bayesian methods use the average rate {sum(c['noise_rates'])/2:.3f}; last-write and packed EDRN use event rules.",f"- {len(c['seeds'])} seeds, {c['episodes_per_seed']} episodes each, {c['updates_per_episode']} updates; noise shifts {c['noise_rates'][0]}→{c['noise_rates'][1]} at midpoint; revision rate {c['revision_probability']}; key corruption {c.get('key_noise_probability',0.)} independently per key field on update observations; final queries use clean keys.",'', '## Mean ± sample SD across five seeds','']
    for n,v in summary.items():lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; noise estimate {v.get('estimated_noise_final',{}).get('mean',float('nan')):.3f}; state {v['state_bytes']['mean']:.0f} B; processing {v['processing_seconds_per_episode']['mean']:.5f}s/episode.")
    lines += ['',f"- Paired score-online minus last-write difference: {paired['score_online_minus_last_write_mean']:.4f}±{paired['score_online_minus_last_write_sd']:.4f}.",f"- Paired candidate-online minus last-write difference: {paired['candidate_online_minus_last_write_mean']:.4f}±{paired['candidate_online_minus_last_write_sd']:.4f}.",f"- Raw: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8')
    # Accuracy graph across all five memory variants.
    plot=ROOT/'results/plots'/f"{c['experiment_id']}_{stamp}.svg";names=list(summary);W,H=1240,410;L,T,B=70,55,75;PH=H-T-B;gap=13;bw=(W-L-25-gap*(len(names)-1))/len(names);colors=['#16805e','#167c80','#8a6fb0','#9d5960','#cf7a42','#54799d','#826443','#287f9b'];s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fbfaf7"/><text x="{W/2}" y="28" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Paired model comparison: online noise-rate shift</text>']
    for tick in range(0,101,20):
        y=T+PH*(1-tick/100);s.append(f'<line x1="{L}" y1="{y}" x2="{W-25}" y2="{y}" stroke="#ddd"/><text x="{L-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
    for i,n in enumerate(names):
        x=L+i*(bw+gap);v=summary[n]['accuracy']['mean'];sd=summary[n]['accuracy']['std'];y=T+PH*(1-v);err=PH*sd;s.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{T+PH-y}" rx="4" fill="{colors[i]}"/><line x1="{x+bw/2}" y1="{y-err}" x2="{x+bw/2}" y2="{y+err}" stroke="#222" stroke-width="2"/><text x="{x+bw/2}" y="{y-7}" text-anchor="middle" font-family="Arial" font-size="11">{v:.3f}</text><text x="{x+bw/2}" y="{H-45}" text-anchor="middle" font-family="Arial" font-size="10">{n}</text>')
    s.append('</svg>');plot.write_text('\n'.join(s),encoding='utf-8');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),'summary':summary,'paired_difference':paired},indent=2))
if __name__=='__main__':main()
