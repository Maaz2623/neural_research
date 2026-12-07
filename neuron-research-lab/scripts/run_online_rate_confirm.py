"""Fresh-seed confirmation of online noise-rate estimation."""
import json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import AdaptiveBayesianRelationalNeuronV07,BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from datasets.synthetic.relational_stream import make_episode_switching_noise

def run(name,episodes,c):
    rr=[];elapsed=0.
    for evs in episodes:
        if name=='adaptive':m=AdaptiveBayesianRelationalNeuronV07(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability'],c['noise_candidates'],c['rate_forgetting'])
        elif name=='known_mean':
            pn=sum(c['noise_rates'])/2;pr=c['revision_probability'];m=BayesianRelationalNeuronV06(c['contexts'],c['subjects'],c['relations'],c['values'],1-pr-pn,pr,pn)
        elif name=='packed_edrn':m=EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],c['support_threshold'],c['evidence_window'])
        else:m=LastWriteRelationalMemory()
        good=total=0;t=time.perf_counter()
        for i,e in enumerate(evs):
            if e['kind']=='observe':m.observe(e) if name=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if name=='last_write' else m.step(e,i);good+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;entry={'accuracy':good/total,'state_bytes':m.state_bytes_estimate(),'writes':m.writes}
        if name=='adaptive':entry['estimated_noise_rate_final']=m.estimated_noise_rate()
        rr.append(entry)
    keys=rr[0].keys();return {k:{'mean':float(np.mean([r[k] for r in rr])),'std':float(np.std([r[k] for r in rr],ddof=1))} for k in keys}|{'processing_seconds_per_episode':{'mean':elapsed/len(episodes),'std':float('nan')}}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_online_rate_confirm_v14.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));start=datetime.now(timezone.utc).isoformat();summary={};per_seed={}
    for name in ('adaptive','known_mean','packed_edrn','last_write'):
        results=[]
        for seed in c['seeds']:
            ep=[make_episode_switching_noise(seed*1000000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],c['revision_probability'],tuple(c['noise_rates']),c['switch_fraction']) for i in range(c['episodes_per_seed'])]
            results.append({'seed':seed,**run(name,ep,c)})
        per_seed[name]=results
        keys=results[0].keys()-{'seed'};summary[name]={k:{'mean':float(np.mean([r[k]['mean'] for r in results])),'std':float(np.std([r[k]['mean'] for r in results],ddof=1))} for k in keys}
    diff=[per_seed['adaptive'][i]['accuracy']['mean']-per_seed['last_write'][i]['accuracy']['mean'] for i in range(len(c['seeds']))];paired={'adaptive_minus_last_write_mean':float(np.mean(diff)),'adaptive_minus_last_write_sd':float(np.std(diff,ddof=1))};result={'config':c,'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),'protocol':'fresh seeds; 720 updates/episode; noise 0.05→0.50 halfway; revision rate 0.35 known; adaptive model estimates noise; five seeds × 128 episodes','summary':summary,'per_seed':per_seed,'paired_difference':paired};stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {start}",f"- Config: `{json.dumps(c)}`",'- Fresh-seed confirmation of the validation-selected forgetting factor 0.02.','- The adaptive filter knows revision rate (0.35) but estimates noise online over six hypotheses. It is compared with a Bayesian filter using the average noise rate, packed threshold memory, and last-write.','- Five fresh seeds; 128 episodes per seed; 720 updates; noise changes from 0.05 to 0.50 halfway through each stream; delayed final recall.','', '## Mean ± sample SD across five seeds','']
    for n,v in summary.items():lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; state {v['state_bytes']['mean']:.0f} B; processing {v['processing_seconds_per_episode']['mean']:.5f}s/episode; estimated final noise {v.get('estimated_noise_rate_final',{}).get('mean',float('nan')):.3f}.")
    lines += ['',f"- Paired adaptive-minus-last-write difference across seeds: {paired['adaptive_minus_last_write_mean']:.4f}±{paired['adaptive_minus_last_write_sd']:.4f}.",'- No neural baseline is included because this focused confirmation evaluates rate adaptation; the 20-epoch RNN/GRU/LSTM result on the shorter V12 stream is reported separately and is not pooled with these metrics.',f"- Raw: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8')
    plot=ROOT/'results/plots'/f"{c['experiment_id']}_{stamp}.svg";names=list(summary);W,H=760,400;L,T,B=75,55,75;PH=H-T-B;gap=25;bw=(W-L-25-gap*(len(names)-1))/len(names);colors=['#16805e','#167c80','#cf7a42','#54799d'];s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fbfaf7"/><text x="{W/2}" y="28" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Fresh-seed recall after noise-rate shift</text>']
    for tick in range(0,101,20):
        y=T+PH*(1-tick/100);s.append(f'<line x1="{L}" y1="{y}" x2="{W-25}" y2="{y}" stroke="#ddd"/><text x="{L-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
    for i,n in enumerate(names):
        x=L+i*(bw+gap);v=summary[n]['accuracy']['mean'];sd=summary[n]['accuracy']['std'];y=T+PH*(1-v);err=PH*sd;s.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{T+PH-y}" rx="4" fill="{colors[i]}"/><line x1="{x+bw/2}" y1="{y-err}" x2="{x+bw/2}" y2="{y+err}" stroke="#222" stroke-width="2"/><text x="{x+bw/2}" y="{y-7}" text-anchor="middle" font-family="Arial" font-size="12">{v:.3f}</text><text x="{x+bw/2}" y="{H-45}" text-anchor="middle" font-family="Arial" font-size="11">{n}</text>')
    s.append('</svg>');plot.write_text('\n'.join(s),encoding='utf-8');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
