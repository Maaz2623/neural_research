"""Test online noise-rate model averaging under a mid-stream distribution shift."""
import json,os,platform,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch,psutil
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import AdaptiveBayesianRelationalNeuronV07,BayesianRelationalNeuronV06,EventDrivenRelationalNeuronV04,LastWriteRelationalMemory
from architectures.experimental.temporal_baselines import StreamRNN,count_parameters
from datasets.synthetic.relational_stream import make_episode_switching_noise,encode_episode

def dataset(seed,n,c,length):
    dim=2+c['contexts']+c['subjects']+c['relations']+c['values'];xs=np.zeros((n,length,dim),np.float32);ys=np.full((n,length),-100,np.int64);events=[]
    for i in range(n):
        ev=make_episode_switching_noise(seed+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],c['revision_probability'],tuple(c['noise_rates']),c['switch_fraction'])
        x,y,_=encode_episode(ev,c['contexts'],c['subjects'],c['relations'],c['values'],length);xs[i]=x;ys[i]=y;events.append(ev)
    return xs,ys,events

def mem_eval(name,episodes,c):
    rows=[];elapsed=0.
    for evs in episodes:
        if name=='adaptive_bayes':m=AdaptiveBayesianRelationalNeuronV07(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability'],c['noise_candidates'],c['rate_forgetting'])
        elif name=='known_mean_bayes':
            mid=sum(c['noise_rates'])/2;probs=(1-c['revision_probability']-mid,c['revision_probability'],mid);m=BayesianRelationalNeuronV06(c['contexts'],c['subjects'],c['relations'],c['values'],*probs)
        elif name=='edrn_v04_packed':m=EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],c['support_threshold'],c['evidence_window'])
        else:m=LastWriteRelationalMemory()
        good=total=0;t=time.perf_counter()
        for i,e in enumerate(evs):
            if e['kind']=='observe':m.observe(e) if name=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if name=='last_write' else m.step(e,i);good+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;row={'accuracy':good/total,'state_bytes':m.state_bytes_estimate(),'writes':m.writes}
        if name=='adaptive_bayes':row['estimated_noise_rate_final']=m.estimated_noise_rate()
        rows.append(row)
    keys=rows[0].keys();return {k:{'mean':float(np.mean([r[k] for r in rows])),'std':float(np.std([r[k] for r in rows],ddof=1))} for k in keys}|{'processing_seconds_per_episode':{'mean':elapsed/len(episodes),'std':float('nan')}}

def train_eval(name,xtr,ytr,xte,yte,c,seed,stamp):
    dim=xtr.shape[-1];model=StreamRNN(dim,c['hidden_sizes'][name],c['values'],name);torch.manual_seed(seed);loader=DataLoader(TensorDataset(torch.from_numpy(xtr),torch.from_numpy(ytr)),batch_size=c['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed));opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=.01);proc=psutil.Process();peak=proc.memory_info().rss;t=time.perf_counter()
    for _ in range(c['epochs']):
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True);logits=model(xb);loss=nn.functional.cross_entropy(logits.reshape(-1,c['values']),yb.reshape(-1),ignore_index=-100);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();peak=max(peak,proc.memory_info().rss)
    train_s=time.perf_counter()-t;model.eval();good=total=0;t=time.perf_counter()
    with torch.inference_mode():
        for j in range(0,len(xte),64):
            pred=model(torch.from_numpy(xte[j:j+64])).argmax(-1);target=torch.from_numpy(yte[j:j+64]);mask=target!=-100;good+=int((pred[mask]==target[mask]).sum());total+=int(mask.sum())
    infer=time.perf_counter()-t;d=ROOT/'checkpoints'/c['experiment_id']/stamp;d.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':model.state_dict(),'config':c,'seed':seed,'architecture':name},d/f'{name}_seed_{seed}.pt')
    return {'accuracy':good/total,'parameters':count_parameters(model),'train_seconds':train_s,'inference_seconds':infer,'peak_rss_bytes_sampled':peak}

def svg(path,summary):
    names=list(summary);W,H=990,430;L,R,T,B=70,25,55,83;PW,PH=W-L-R,H-T-B;gap=12;bw=(PW-gap*(len(names)-1))/len(names);colors=['#16805e','#167c80','#cf7a42','#54799d','#8a6fb0','#9d5960','#77766f'];ss=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fbfaf7"/><text x="{W/2}" y="28" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Delayed recall after an online noise-rate shift</text>']
    for tick in range(0,101,20):
        y=T+PH*(1-tick/100);ss.append(f'<line x1="{L}" y1="{y}" x2="{W-R}" y2="{y}" stroke="#ddd"/><text x="{L-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
    for i,n in enumerate(names):
        x=L+i*(bw+gap);v=summary[n]['accuracy']['mean'];sd=summary[n]['accuracy']['std'];y=T+PH*(1-v);err=PH*sd;ss.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{T+PH-y:.1f}" fill="{colors[i]}" rx="4"/><line x1="{x+bw/2:.1f}" y1="{y-err:.1f}" x2="{x+bw/2:.1f}" y2="{y+err:.1f}" stroke="#222" stroke-width="2"/><text x="{x+bw/2:.1f}" y="{y-7:.1f}" text-anchor="middle" font-family="Arial" font-size="11">{v:.3f}</text><text x="{x+bw/2:.1f}" y="{H-51}" text-anchor="middle" font-family="Arial" font-size="10">{n}</text><text x="{x+bw/2:.1f}" y="{H-31}" text-anchor="middle" font-family="Arial" font-size="9">{summary[n]['parameters']['mean']:.0f} params</text>')
    ss.append('</svg>');path.write_text('\n'.join(ss),encoding='utf-8')

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_online_rate_shift_v12.json');c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'));torch.set_num_threads(min(4,os.cpu_count() or 1));started=datetime.now(timezone.utc).isoformat();stamp=datetime.now().strftime('%Y%m%d_%H%M%S');length=2*c['contexts']*c['subjects']*c['relations']+c['updates_per_episode'];input_dim=2+c['contexts']+c['subjects']+c['relations']+c['values'];mem={n:[] for n in ('adaptive_bayes','known_mean_bayes','edrn_v04_packed','last_write')};learn={n:[] for n in ('rnn','gru','lstm')};counts=[]
    for seed in c['seeds']:
        xtr,ytr,_=dataset(seed*1000000,c['train_episodes'],c,length);xte,yte,evs=dataset(seed*1000000+500000,c['test_episodes'],c,length);counts.append({'seed':seed})
        for n in learn:learn[n].append({'seed':seed,**train_eval(n,xtr,ytr,xte,yte,c,seed,stamp)})
        for n in mem:mem[n].append({'seed':seed,**mem_eval(n,evs,c)})
    summary={}
    for n,rr in learn.items():
        keys=('accuracy','parameters','train_seconds','inference_seconds','peak_rss_bytes_sampled');summary[n]={k:{'mean':float(np.mean([r[k] for r in rr])),'std':float(np.std([r[k] for r in rr],ddof=1))} for k in keys}
    for n,rr in mem.items():
        keys=('accuracy','state_bytes','writes','processing_seconds_per_episode')+ (('estimated_noise_rate_final',) if n=='adaptive_bayes' else ());summary[n]={k:{'mean':float(np.mean([r[k]['mean'] if isinstance(r[k],dict) else r[k] for r in rr])),'std':float(np.std([r[k]['mean'] if isinstance(r[k],dict) else r[k] for r in rr],ddof=1))} for k in keys};summary[n]['parameters']={'mean':0.,'std':0.}
    env={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','threads':torch.get_num_threads()};result={'config':c,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':env,'protocol':'noise probability switches from 0.05 to 0.50 halfway through the 108 updates; revision probability is fixed at 0.35; adaptive filter knows revision probability but estimates noise from candidate models; all queries are delayed to end','neural_runs':learn,'memory_runs':mem,'summary':summary}
    raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {started}",f"- Config: `{json.dumps(c)}`",f"- Environment: `{json.dumps(env)}`",'- Question: can online model averaging adapt its noise-rate estimate after a within-stream distribution shift?','- Adaptive model: six packed categorical filters share a candidate noise-rate grid; posterior model weights update from predictive likelihood, with configured forgetting. It is told the revision rate (0.35), but not the changing noise rate.','- Data: 36 initial relation bindings, 108 updates; noise rate switches from 0.05 to 0.50 at the midpoint; revision probability remains 0.35; redundant rate fills the remainder; final queries occur after all updates.','- RNN/GRU/LSTM train for 20 epochs on the same independent training streams, split, and seeds. Memory methods replay identical held-out streams.','', '## Mean ± sample SD across three seeds','']
    for n,v in summary.items():
        if n in learn:lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; params {v['parameters']['mean']:.0f}; train {v['train_seconds']['mean']:.2f}±{v['train_seconds']['std']:.2f}s; inference {v['inference_seconds']['mean']:.3f}s.")
        else:lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; state {v['state_bytes']['mean']:.0f} B; processing {v['processing_seconds_per_episode']['mean']:.6f}s/episode; final estimated noise {v.get('estimated_noise_rate_final',{}).get('mean',float('nan')):.3f}.")
    lines+=['','- Limit of this cycle: revision probability remains supplied; only noise rate is inferred. Evaluate the estimate and accuracy against fixed-rate last-write and known-mean Bayesian references; do not infer general performance from one shift pattern.',f"- Raw record: `{raw.relative_to(ROOT)}`",''];report.write_text('\n'.join(lines),encoding='utf-8');plot=ROOT/'results/plots'/f"{c['experiment_id']}_{stamp}.svg";svg(plot,summary);print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
