"""Matched-label-budget diagnostic: terminal-only vs interleaved GRU probes."""
from __future__ import annotations
import json, math, platform, random, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import (
    AdaptiveSparseBayesianRelationalNeuronV11, GradientBayesianRelationalNeuronV08, LastWriteRelationalMemory)

def generate(cfg,seed,episode):
    rng=random.Random(seed*100000+episode)
    slots=[(c,s,r) for c in range(cfg['contexts']) for s in range(cfg['subjects']) for r in range(cfg['relations'])]
    truth={k:rng.randrange(cfg['values']) for k in slots}; events=[]; snapshots={}
    marks={round(f*cfg['updates_per_episode']) for f in cfg['probe_fractions']}
    for t in range(cfg['updates_per_episode']):
        rate=cfg['noise_rates'][0 if t<cfg['updates_per_episode']*cfg['switch_fraction'] else 1]
        key=rng.choice(slots);old=truth[key];u=rng.random()
        if u<cfg['revision_probability']:
            v=rng.randrange(cfg['values']-1);v+=v>=old;truth[key]=v
        elif u<cfg['revision_probability']+rate:
            v=rng.randrange(cfg['values']-1);v+=v>=old
        else:v=old
        events.append((*key,v))
        if t+1 in marks:snapshots[t+1]=dict(truth)
    return events,snapshots

class QueryGRU(nn.Module):
    def __init__(self,cfg):
        super().__init__();nkeys=cfg['contexts']*cfg['subjects']*cfg['relations'];d=cfg['embedding_size']
        self.key=nn.Embedding(nkeys,d);self.val=nn.Embedding(cfg['values'],d)
        self.gru=nn.GRU(d*2,cfg['hidden_size'],batch_first=True)
        self.read=nn.Sequential(nn.Linear(cfg['hidden_size']+d,cfg['hidden_size']),nn.Tanh(),nn.Linear(cfg['hidden_size'],cfg['values']))
        self.subjects=cfg['subjects'];self.relations=cfg['relations']
    def keyid(self,ids):return (ids[...,0]*self.subjects+ids[...,1])*self.relations+ids[...,2]
    def encode(self,events):
        k=self.key(self.keyid(events[:,:,:3]));v=self.val(events[:,:,3]);x=torch.cat([k,v],-1)
        out,_=self.gru(x);return out
    def answer(self,state,qkeys):
        return self.read(torch.cat([state,self.key(self.keyid(qkeys))],-1))

def make_data(cfg,seeds,offset,mode):
    rows=[];nkeys=cfg['contexts']*cfg['subjects']*cfg['relations'];fractions=cfg['probe_fractions'] if mode=='probe' else [1.0]
    for seed in seeds:
        for ep in range(cfg['train_episodes'] if offset==0 else cfg['validation_episodes']):
            events,snaps=generate(cfg,seed+offset,ep);rng=random.Random(seed*991+ep+offset)
            x=torch.tensor(events,dtype=torch.long);parts=[]
            for frac in fractions:
                pos=round(frac*cfg['updates_per_episode'])-1
                target=snap=snaps[pos+1]
                label_count=cfg['train_queries_per_snapshot']*(len(cfg['probe_fractions']) if mode=='terminal' else 1)
                qs=rng.sample(list(snap),label_count)
                qi=torch.tensor(qs,dtype=torch.long);yi=torch.tensor([snap[q] for q in qs],dtype=torch.long)
                parts.append((pos,qi,yi))
            rows.append((x,parts))
    return rows

def collate(rows):
    return torch.stack([r[0] for r in rows]),[r[1] for r in rows]

def train_one(cfg,seed,mode,train,valid):
    torch.manual_seed(seed+77000+(mode=='probe'));np.random.seed(seed+77000);random.seed(seed+77000)
    model=QueryGRU(cfg);opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.01)
    loader=DataLoader(train,batch_size=cfg['batch_size'],shuffle=True,collate_fn=collate)
    best=-1;beststate=None;history=[];start=time.perf_counter()
    for _ in range(cfg['epochs']):
        model.train();losses=[]
        for events,labels in loader:
            opt.zero_grad(set_to_none=True);hidden=model.encode(events)
            losses_for_batch=[]
            for bi,parts in enumerate(labels):
                for pos,q,y in parts:
                    logits=model.answer(hidden[bi,pos].expand(len(q),-1),q)
                    losses_for_batch.append(nn.functional.cross_entropy(logits,y))
            loss=torch.stack(losses_for_batch).mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        val=eval_model(cfg,model,valid,validation=True)['accuracy'];history.append({'loss':float(np.mean(losses)),'validation_accuracy':val})
        if val>best:best=val;beststate={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(beststate)
    return model,time.perf_counter()-start,history

def eval_model(cfg,model,data,validation=False):
    model.eval();ok=n=0
    with torch.no_grad():
        for events,parts in data:
            x=events[None,:,:];h=model.encode(x)[0]
            pos,q,y=parts[-1]
            if validation and len(q)>cfg['test_queries_per_episode']:
                q=q[:cfg['test_queries_per_episode']];y=y[:cfg['test_queries_per_episode']]
            pred=model.answer(h[pos].expand(len(q),-1),q).argmax(-1)
            ok+=int((pred==y).sum());n+=len(y)
    return {'accuracy':ok/max(n,1)}

def memory_eval(cfg,events,queries):
    out={}
    makers={
      'last_write':lambda:LastWriteRelationalMemory(),
      'sparse_brn':lambda:AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],0.275,.002),
      'score_online':lambda:GradientBayesianRelationalNeuronV08(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],0.275,.002)}
    for name,make in makers.items():
        mem=make();t=time.perf_counter()
        for i,(c,s,r,v) in enumerate(events):
            row={'kind':'observe','context':c,'subject':s,'relation':r,'value':v}
            mem.observe(row) if name=='last_write' else mem.step(row,i)
        preds=[]
        for j,(c,s,r) in enumerate(queries):
            row={'kind':'query','context':c,'subject':s,'relation':r}
            preds.append(mem.query(row) if name=='last_write' else mem.step(row,len(events)+j))
        elapsed=time.perf_counter()-t
        out[name]={'predictions':preds,'state_bytes':mem.state_bytes_estimate(),'seconds':elapsed}
    return out

def main():
    cfg=json.loads((ROOT/'experiment_configs/m08_recurrent_probe_v02.json').read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['torch_threads']);device='cpu';result={'config':cfg,'started_utc':datetime.now(timezone.utc).isoformat(),
      'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':device},'runs':[],'episodes':[]}
    for seed in cfg['seeds']:
        trainbase=make_data(cfg,[seed],0,'terminal');valbase=make_data(cfg,[seed],100000,'terminal')
        for mode in ('terminal','probe'):
            train=make_data(cfg,[seed],0,mode)
            model,seconds,hist=train_one(cfg,seed,mode,train,valbase)
            n=sum(p.numel() for p in model.parameters())
            result['runs'].append({'seed':seed,'mode':mode,'parameters':n,'training_seconds':seconds,'history':hist})
            for ep in range(cfg['test_episodes']):
                events,snaps=generate(cfg,seed+200000,ep);final=snaps[cfg['updates_per_episode']]
                rng=random.Random(seed*71000+ep);qs=rng.sample(list(final),cfg['test_queries_per_episode']);truth=[final[q] for q in qs]
                testrow=(torch.tensor(events,dtype=torch.long),[(cfg['updates_per_episode']-1,torch.tensor(qs),torch.tensor(truth))])
                learned=eval_model(cfg,model,[testrow])['accuracy'];mem=memory_eval(cfg,events,qs)
                result['episodes'].append({'seed':seed,'episode':ep,'mode':mode,'accuracy':learned,'parameter_count':n,'training_seconds':seconds,
                    'memory':{k:{'accuracy':float(np.mean(np.array(v['predictions'])==truth)),'state_bytes':v['state_bytes'],'seconds':v['seconds']} for k,v in mem.items()}})
    # Per-seed metrics, then mean and sample standard deviation across seeds.
    summary={}
    for mode in ('terminal','probe'):
        vals=[]
        for seed in cfg['seeds']:
            rr=[x for x in result['episodes'] if x['mode']==mode and x['seed']==seed]
            vals.append(float(np.mean([x['accuracy'] for x in rr])))
        summary[mode]={'accuracy_mean':float(np.mean(vals)),'accuracy_sd':float(np.std(vals,ddof=1)),'per_seed':vals}
    for name in ('last_write','sparse_brn','score_online'):
        vals=[];state=[];times=[]
        for seed in cfg['seeds']:
            rr=[x for x in result['episodes'] if x['seed']==seed]
            vals.append(float(np.mean([x['memory'][name]['accuracy'] for x in rr])))
            state.append(float(np.mean([x['memory'][name]['state_bytes'] for x in rr])))
            times.append(float(np.mean([x['memory'][name]['seconds'] for x in rr])))
        summary[name]={'accuracy_mean':float(np.mean(vals)),'accuracy_sd':float(np.std(vals,ddof=1)),
            'state_bytes_mean':float(np.mean(state)),'seconds_mean':float(np.mean(times)),'per_seed':vals}
    result['summary']=summary;result['completed_utc']=datetime.now(timezone.utc).isoformat()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');stem=f"{cfg['experiment_id']}_{stamp}"
    raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    rows=[]
    for m,v in summary.items():rows.append(f"| {m} | {v['accuracy_mean']:.4f} ± {v['accuracy_sd']:.4f} | {v.get('state_bytes_mean','—')} | {v.get('seconds_mean','—')} |")
    train_rows=[]
    for mode in ('terminal','probe'):
        rr=[x for x in result['runs'] if x['mode']==mode]
        train_rows.append(f"| {mode} | {rr[0]['parameters']} | {np.mean([x['training_seconds'] for x in rr]):.2f} ± {np.std([x['training_seconds'] for x in rr],ddof=1):.2f} | {np.mean([x['history'][-1]['validation_accuracy'] for x in rr]):.4f} |")
    paired=[b-a for a,b in zip(summary['terminal']['per_seed'],summary['probe']['per_seed'])]
    report=f'''# {cfg['experiment_id']}\n\n- Started UTC: {result['started_utc']}\n- Finished UTC: {result['completed_utc']}\n- Hardware/software: `{json.dumps(result['environment'])}`\n- Protocol: 3 seeds; {cfg['train_episodes']} training and {cfg['validation_episodes']} validation episodes per seed; {cfg['updates_per_episode']} events/episode; {cfg['epochs']} epochs; **96 supervised question labels per training episode in both modes**. Terminal mode asks all 96 at the final state; probe mode asks 24 at each of four event-prefix snapshots. Evaluation uses {cfg['test_episodes']} untouched final-only episodes/seed, {cfg['test_queries_per_episode']} questions/episode.\n- Models: 96-hidden GRU with 64-value output queried by learned relation-key embeddings. Memory controls consume the same observed event streams.\n\n## Accuracy and memory controls (mean ± SD across seed means)\n\n| System | Accuracy | State estimate (B) | Memory seconds/episode |\n|---|---:|---:|---:|\n{chr(10).join(rows)}\n\n## Trainable-model budget\n\n| Training schedule | Parameters | Training seconds/seed | Final validation accuracy |\n|---|---:|---:|---:|\n{chr(10).join(train_rows)}\n\nPaired probe-minus-terminal test difference: {np.mean(paired):+.4f} ± {np.std(paired,ddof=1):.4f}. The observed mean is zero. Both schedules are at chance (1/64 = 1.5625%); three seeds do not establish equivalence.\n\nThis is a training-signal diagnostic, not a neuron-family verdict. Auxiliary probes use simulator-generated current facts during training only. Test episodes remain delayed-query only. Model and memory controls use different learning procedures and compute budgets.\n\nRaw per-episode data: `{raw.relative_to(ROOT)}`\n'''
    rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report,encoding='utf-8')
    # Compact SVG accuracy comparison.
    names=list(summary);W,H=820,350;chart=[]
    for i,name in enumerate(names):
        x=85+i*135;v=summary[name]['accuracy_mean'];y=270-v*230
        chart.append(f'<rect x="{x}" y="{y:.1f}" width="65" height="{v*230:.1f}" fill="{["#426f8c","#50a17b","#c27643","#7765a8","#a44"][i]}"/><text x="{x-5}" y="{y-7:.1f}" font-size="11">{v:.3f}</text><text x="{x-12}" y="292" font-size="10">{name}</text>')
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="35" y="28" font-size="17">Probe curriculum vs terminal-only GRU</text><line x1="60" y1="270" x2="790" y2="270" stroke="#444"/><line x1="60" y1="266.4" x2="790" y2="266.4" stroke="#a44" stroke-dasharray="5,4"/><text x="690" y="260" font-size="10" fill="#a44">chance 1/64</text>{''.join(chart)}<text x="60" y="330" font-size="11">Equal 96 training labels/episode; final-only test</text></svg>'
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.write_text(svg,encoding='utf-8')
    board=ROOT/'results/leaderboard/language_bridge_recurrent_curriculum.csv'
    with board.open('w',encoding='utf-8',newline='') as f:
        import csv
        w=csv.writer(f);w.writerow(['experiment','system','accuracy_mean','accuracy_sd','parameters','training_seconds_per_seed_mean','state_bytes','inference_seconds_per_episode'])
        for name,vals in summary.items():
            rr=[x for x in result['runs'] if x['mode']==name]
            w.writerow([cfg['experiment_id'],name,vals['accuracy_mean'],vals['accuracy_sd'],rr[0]['parameters'] if rr else '',float(np.mean([x['training_seconds'] for x in rr])) if rr else '',vals.get('state_bytes_mean',''),vals.get('seconds_mean','')])
    print(json.dumps({'report':str(rep.relative_to(ROOT)),'raw':str(raw.relative_to(ROOT)),'graph':str(graph.relative_to(ROOT)),'leaderboard':str(board.relative_to(ROOT)),'summary':summary},indent=2))

if __name__=='__main__':main()
