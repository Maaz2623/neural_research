"""Compare EDRN v0.3 confidence memory with memory and recurrent baselines."""
import json,os,platform,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch,psutil
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import EventDrivenRelationalNeuronV02,EventDrivenRelationalNeuronV03,LastWriteRelationalMemory
from architectures.experimental.temporal_baselines import StreamRNN,count_parameters
from datasets.synthetic.relational_stream import make_episode_repeated_evidence,encode_episode

def arrays(seed,n,c,length):
    dim=2+c['contexts']+c['subjects']+c['relations']+c['values'];xs=np.zeros((n,length,dim),np.float32);ys=np.full((n,length),-100,np.int64);events=[]
    probs=(c['redundant_probability'],c['revision_probability'],c['noise_probability'])
    for i in range(n):
        ev=make_episode_repeated_evidence(seed+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],probs)
        x,y,_=encode_episode(ev,c['contexts'],c['subjects'],c['relations'],c['values'],length);xs[i]=x;ys[i]=y;events.append(ev)
    return xs,ys,events

def memory_eval(name,episodes,c):
    scores=[];writes=[];sizes=[];elapsed=0
    for events in episodes:
        m=EventDrivenRelationalNeuronV02() if name=='edrn_v02' else EventDrivenRelationalNeuronV03(c['support_threshold'],c['evidence_window']) if name=='edrn_v03' else LastWriteRelationalMemory()
        correct=total=0;t=time.perf_counter()
        for i,e in enumerate(events):
            if e['kind']=='observe':m.observe(e) if name=='last_write' else m.step(e,i)
            else:
                pred=m.query(e) if name=='last_write' else m.step(e,i);correct+=int(pred==e['value']);total+=1
        elapsed+=time.perf_counter()-t;scores.append(correct/total);writes.append(m.writes);sizes.append(m.state_bytes_estimate())
    return {'accuracy':float(np.mean(scores)),'episode_accuracy_std':float(np.std(scores,ddof=1)),'processing_seconds_per_episode':elapsed/len(episodes),'mean_relation_writes':float(np.mean(writes)),'mean_state_bytes_estimate':float(np.mean(sizes)),'parameters':0}

def train(model,x,y,c,seed):
    torch.manual_seed(seed);loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=c['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed));opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=.01);p=psutil.Process();peak=p.memory_info().rss;t=time.perf_counter();last=0.
    for _ in range(c['epochs']):
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True);logits=model(xb);loss=nn.functional.cross_entropy(logits.reshape(-1,c['values']),yb.reshape(-1),ignore_index=-100);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();last=float(loss.detach());peak=max(peak,p.memory_info().rss)
    return time.perf_counter()-t,peak,last

def neural_eval(model,x,y):
    model.eval();correct=total=0;t=time.perf_counter()
    with torch.inference_mode():
        for i in range(0,len(x),64):
            logits=model(torch.from_numpy(x[i:i+64]));target=torch.from_numpy(y[i:i+64]);mask=target!=-100;correct+=int((logits.argmax(-1)[mask]==target[mask]).sum());total+=int(mask.sum())
    return correct/total,time.perf_counter()-t

def write_svg(path,summary):
    names=list(summary);W,H=880,410;left,right,top,bottom=86,28,54,82;pw=W-left-right;ph=H-top-bottom
    vals=[summary[n]['accuracy']['mean'] for n in names];maxv=1.
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#fbfaf7"/><text x="{W/2}" y="27" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Delayed relational recall — mean accuracy ± SD</text>']
    for tick in range(0,101,20):
        y=top+ph*(1-tick/100);s.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W-right}" y2="{y:.1f}" stroke="#d9d7d1"/><text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
    colors=['#167c80','#8a6fb0','#cf7a42','#54799d','#9d5960','#77766f'];gap=14;bw=(pw-gap*(len(names)-1))/len(names)
    for i,n in enumerate(names):
        x=left+i*(bw+gap);v=summary[n]['accuracy']['mean'];sd=summary[n]['accuracy']['std'];bh=ph*v;y=top+ph-bh;err=ph*sd
        s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{colors[i%len(colors)]}"/><line x1="{x+bw/2:.1f}" y1="{y-err:.1f}" x2="{x+bw/2:.1f}" y2="{y+err:.1f}" stroke="#222" stroke-width="2"/><line x1="{x+bw*.35:.1f}" y1="{y-err:.1f}" x2="{x+bw*.65:.1f}" y2="{y-err:.1f}" stroke="#222"/><text x="{x+bw/2:.1f}" y="{max(top-4,y-9):.1f}" text-anchor="middle" font-family="Arial" font-size="12">{v:.3f}</text><text x="{x+bw/2:.1f}" y="{H-49}" text-anchor="middle" font-family="Arial" font-size="12">{n}</text><text x="{x+bw/2:.1f}" y="{H-30}" text-anchor="middle" font-family="Arial" font-size="11">{summary[n]['parameters']['mean']:.0f} params</text>')
    s.append('</svg>');path.write_text('\n'.join(s),encoding='utf-8')

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiment_configs/m03_event_driven_confidence_v05.json');a=p.parse_args();c=json.loads((ROOT/a.config).read_text(encoding='utf-8'));torch.set_num_threads(min(4,os.cpu_count() or 1));started=datetime.now(timezone.utc).isoformat();stamp=datetime.now().strftime('%Y%m%d_%H%M%S');runs=[]
    length=c['contexts']*c['subjects']*c['relations']*2+c['updates_per_episode'];input_dim=2+c['contexts']+c['subjects']+c['relations']+c['values'];test_events_by_seed={}
    for seed in c['seeds']:
        xtr,ytr,_=arrays(seed*1000000,c['train_episodes'],c,length);xte,yte,events=arrays(seed*1000000+500000,c['test_episodes'],c,length);test_events_by_seed[seed]=events
        for name in ('rnn','gru','lstm'):
            model=StreamRNN(input_dim,c['hidden_sizes'][name],c['values'],name);train_s,peak,last=train(model,xtr,ytr,c,seed);acc,inf=neural_eval(model,xte,yte);runs.append({'architecture':name,'seed':seed,'accuracy':acc,'parameters':count_parameters(model),'train_seconds':train_s,'inference_seconds':inf,'peak_rss_bytes_sampled':peak,'final_batch_loss':last})
            d=ROOT/'checkpoints'/c['experiment_id']/stamp;d.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':model.state_dict(),'config':c,'seed':seed,'architecture':name},d/f'{name}_seed_{seed}.pt');del model
        del xtr,ytr,xte,yte
    memory_runs={n:[] for n in ('edrn_v02','edrn_v03','last_write')}
    for seed,episodes in test_events_by_seed.items():
        for name in memory_runs:memory_runs[name].append({'seed':seed,**memory_eval(name,episodes,c)})
    summary={}
    for name in ('edrn_v02','edrn_v03','last_write','rnn','gru','lstm'):
        rr=[r for r in runs if r['architecture']==name] if name in ('rnn','gru','lstm') else memory_runs[name];keys=('accuracy','parameters','train_seconds','inference_seconds','peak_rss_bytes_sampled') if name in ('rnn','gru','lstm') else ('accuracy','processing_seconds_per_episode','mean_relation_writes','mean_state_bytes_estimate','parameters')
        summary[name]={k:{'mean':float(np.mean([r[k] for r in rr])),'std':float(np.std([r[k] for r in rr],ddof=1))} for k in keys}
    env={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','logical_cpus':os.cpu_count(),'threads':torch.get_num_threads()};result={'config':c,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':env,'runs':runs,'memory_runs':memory_runs,'summary':summary}
    raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {started}",f"- Config: `{json.dumps(c)}`",f"- Environment: `{json.dumps(env)}`",'- Research question: does a provisional relationship with accumulating evidence improve continual updating under delayed recall?','- Hypothesis: v0.3 will retain real revisions when later observations corroborate them and reject one-off noise when the stable value recurs.','- Representation change: retain a stable slot→value map plus a provisional candidate per slot with support count and last-evidence step. Matching candidate observations accumulate across unrelated events; an observation of the stable value cancels the candidate; stale evidence expires after the configured horizon; threshold commits the candidate.','- Data: 36 initial bindings, 108 online updates over 36 slots, then delayed queries of every slot. True revisions change persistent truth; noise changes only the observation; later redundant observations can therefore provide independent temporal evidence. Train/test streams are independently generated.','- Neural baselines use identical train episodes, test episodes, splits, seed list, epochs, batches, optimizer and evaluation queries. Memory baselines are algorithmic references, not trained models.','- Metrics: final delayed-recall accuracy, train and inference time, parameter count, sampled peak RSS for learned models; event processing time, writes, and approximate Python state size for memory rules. Timing is CPU-only.', '', '## Mean ± sample SD across seeds','']
    for n,v in summary.items():
        if n in ('rnn','gru','lstm'):lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; params {v['parameters']['mean']:.0f}; train {v['train_seconds']['mean']:.2f}±{v['train_seconds']['std']:.2f}s; inference {v['inference_seconds']['mean']:.3f}±{v['inference_seconds']['std']:.3f}s; sampled RSS {v['peak_rss_bytes_sampled']['mean']:.0f} B.")
        else:lines.append(f"- **{n}**: accuracy {v['accuracy']['mean']:.4f}±{v['accuracy']['std']:.4f}; params 0; writes {v['mean_relation_writes']['mean']:.1f}; state estimate {v['mean_state_bytes_estimate']['mean']:.0f} B; processing {v['processing_seconds_per_episode']['mean']:.6f}±{v['processing_seconds_per_episode']['std']:.6f}s/episode.")
    lines += ['', '- Interpretation: benchmark-specific evidence only; EDRN v0.3 has a hand-coded exact-ID gate, and the generator gives persistent revisions future chances for corroboration. No general language-learning or open-world inference is tested.','- Decision: retain v0.3 only if it improves the accuracy/resource trade-off over v0.2 and last-write; neural comparisons are same-task trained baselines.','- Next: test transfer to unseen relation/value IDs and robustness when genuine revisions do not recur, after reviewing the observed frontier.',f"- Raw record: `{raw.relative_to(ROOT)}`",'']
    report.write_text('\n'.join(lines),encoding='utf-8');plot=ROOT/'results/plots'/f"{c['experiment_id']}_{stamp}.svg";write_svg(plot,summary);print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
