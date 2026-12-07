"""Compositional-event causal decoder comparison with/without online memory."""
from __future__ import annotations
import csv, importlib.util, json, platform, random, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import AdaptiveSparseBayesianRelationalNeuronV11,LastWriteRelationalMemory
spec=importlib.util.spec_from_file_location('m08_text_v02',ROOT/'scripts/run_m08_synthetic_text_memory_v02.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

PAD,BOS,OBS,MEM,QUERY,SUBJECT,RELATION,ANSWER=range(8)

class TinyCausalDecoder(nn.Module):
    def __init__(self,cfg):
        super().__init__();d=cfg['hidden_size']
        self.kind=nn.Embedding(8,d);self.subject=nn.Embedding(cfg['subjects']+1,d);self.relation=nn.Embedding(cfg['relations']+1,d);self.value=nn.Embedding(cfg['values']+1,d);self.pos=nn.Embedding(cfg['max_sequence_length'],d)
        layer=nn.TransformerEncoderLayer(d,cfg['heads'],d*4,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
        self.blocks=nn.TransformerEncoder(layer,cfg['layers'],enable_nested_tensor=False);self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,cfg['values'])
    def forward(self,x):
        z=self.kind(x[:,:,0])+self.subject(x[:,:,1])+self.relation(x[:,:,2])+self.value(x[:,:,3]);pos=torch.arange(x.shape[1],device=x.device)
        z=z+self.pos(pos)[None];n=x.shape[1];mask=torch.triu(torch.ones(n,n,device=x.device,dtype=torch.bool),diagonal=1)
        return self.head(self.norm(self.blocks(z,mask=mask)))

def pack(kind=PAD,s=0,r=0,v=0):return [kind,s,r,v]
def make_prompt(events,q,memory_value,cfg):
    seq=[pack(BOS)]+[pack(OBS,s,r,v) for _,s,r,v in events]
    seq.append(pack(MEM,v=0 if memory_value is None else int(memory_value)+1))
    seq.extend([pack(QUERY),pack(SUBJECT,s=q[1]+1),pack(RELATION,r=q[2]+1),pack(ANSWER)])
    if len(seq)>cfg['max_sequence_length']:raise ValueError(f"sequence length {len(seq)} exceeds configured maximum")
    return seq

def retrieve(cfg,events,queries,method):
    if method=='direct':return [None]*len(queries),0.,0
    if method=='last_write':mem=LastWriteRelationalMemory()
    elif method=='brn':mem=AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
    else:raise ValueError(method)
    t0=time.perf_counter()
    for i,(c,s,r,v) in enumerate(events):
        row={'kind':'observe','context':c,'subject':s,'relation':r,'value':v};mem.observe(row) if method=='last_write' else mem.step(row,i)
    values=[]
    for j,q in enumerate(queries):
        row={'kind':'query','context':q[0],'subject':q[1],'relation':q[2]};values.append(mem.query(row) if method=='last_write' else mem.step(row,len(events)+j))
    return values,time.perf_counter()-t0,mem.state_bytes_estimate()

def data_split(cfg,seed,offset,episodes,n_queries,method):
    rows=[];mem_times=[];states=[];memory_accuracies=[]
    for ep in range(episodes):
        evd,allq=m.generate_episode(cfg,seed+offset,ep,cfg['noise_rates']);ev=[(int(e['context']),int(e['subject']),int(e['relation']),int(e['value'])) for e in evd]
        rng=random.Random(seed*902117+ep+offset);qs=rng.sample(allq,n_queries);keys=[(q['context'],q['subject'],q['relation']) for q in qs]
        pred,elapsed,state=retrieve(cfg,ev,keys,method);mem_times.append(elapsed);states.append(state)
        if method!='direct':memory_accuracies.extend([int(p==q['target']) for p,q in zip(pred,qs)])
        for q,p in zip(qs,pred):
            rows.append((torch.tensor(make_prompt(ev,(q['context'],q['subject'],q['relation']),p,cfg),dtype=torch.long),torch.tensor(int(q['target']),dtype=torch.long),{'episode':ep,'target':int(q['target']),'memory_prediction':None if p is None else int(p)}))
    return rows,{'memory_seconds_per_episode':float(np.mean(mem_times)),'state_bytes':int(np.mean(states)) if states else 0,'memory_accuracy':float(np.mean(memory_accuracies)) if memory_accuracies else None}

def loader(rows,cfg,shuffle,seed):
    x=torch.stack([z[0] for z in rows]);y=torch.stack([z[1] for z in rows]);g=torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x,y),batch_size=cfg['batch_size'],shuffle=shuffle,generator=g)
def evaluate(model,rows,cfg,seed):
    model.eval();ok=0;losses=[];preds=[];t=time.perf_counter()
    with torch.no_grad():
        for x,y in loader(rows,cfg,False,seed):
            logits=model(x)[:,-1,:];losses.extend(nn.functional.cross_entropy(logits,y,reduction='none').tolist());p=logits.argmax(-1);preds.extend(p.tolist());ok+=int((p==y).sum())
    return {'accuracy':ok/len(rows),'answer_nll':float(np.mean(losses)),'answer_perplexity':float(np.exp(np.mean(losses))),'inference_seconds':time.perf_counter()-t,'predictions':preds}
def fit(cfg,seed,train,valid):
    torch.manual_seed(seed+420000);np.random.seed(seed+420000);random.seed(seed+420000);model=TinyCausalDecoder(cfg);params=sum(p.numel() for p in model.parameters());opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);best=-1;best_state=None;hist=[];t=time.perf_counter()
    for epoch in range(cfg['epochs']):
        model.train();losses=[]
        for x,y in loader(train,cfg,True,seed*100+epoch):
            opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x)[:,-1,:],y);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        val=evaluate(model,valid,cfg,seed+epoch);hist.append({'train_answer_nll':float(np.mean(losses)),**val})
        if val['accuracy']>best:best=val['accuracy'];best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    seconds=time.perf_counter()-t;model.load_state_dict(best_state);return model,{'parameters':params,'training_seconds':seconds,'history':hist}
def stat(vals):return {'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)),'per_seed':list(map(float,vals))}

def main():
    cfg=json.loads((ROOT/'experiment_configs/m08_brn_language_bridge_v02.json').read_text(encoding='utf-8'));torch.set_num_threads(cfg['torch_threads']);systems=('direct','last_write','brn')
    out={'config':cfg,'started_utc':datetime.now(timezone.utc).isoformat(),'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','logical_cpus':8},'runs':[],'episodes':[],'pairs':[]}
    for seed in cfg['seeds']:
        splits={};meta={}
        for system in systems:
            splits[system]={};meta[system]={}
            for split,offset,ne,nq in [('train',0,cfg['train_episodes'],cfg['train_queries_per_episode']),('validation',100000,cfg['validation_episodes'],cfg['train_queries_per_episode']),('test',200000,cfg['test_episodes'],cfg['test_queries_per_episode'])]:
                splits[system][split],meta[system][split]=data_split(cfg,seed,offset,ne,nq,system)
        models={}
        for system in systems:
            model,run=fit(cfg,seed,splits[system]['train'],splits[system]['validation']);cpdir=ROOT/'checkpoints'/cfg['experiment_id'];cpdir.mkdir(parents=True,exist_ok=True);cp=cpdir/f'seed_{seed}_{system}.pt';torch.save(model.state_dict(),cp)
            run.update({'seed':seed,'system':system,'checkpoint':str(cp.relative_to(ROOT)),'memory':meta[system]});run['test']=evaluate(model,splits[system]['test'],cfg,seed+1);out['runs'].append(run);models[system]=run['test']
            for row,p in zip(splits[system]['test'],run['test']['predictions']):out['episodes'].append({'seed':seed,'episode':row[2]['episode'],'system':system,'target':row[2]['target'],'prediction':int(p),'correct':int(p==row[2]['target']),'memory_prediction':row[2]['memory_prediction']})
        acc={s:models[s]['accuracy'] for s in systems};out['pairs'].append({'seed':seed,**acc,'brn_minus_direct':acc['brn']-acc['direct'],'last_write_minus_direct':acc['last_write']-acc['direct']});print(f"completed seed {seed}: direct={acc['direct']:.3f}, last-write={acc['last_write']:.3f}, BRN={acc['brn']:.3f}",flush=True)
    summary={}
    for s in systems:
        rr=[r for r in out['runs'] if r['system']==s];summary[s]={'accuracy':stat([r['test']['accuracy'] for r in rr]),'answer_nll':stat([r['test']['answer_nll'] for r in rr]),'answer_perplexity':stat([r['test']['answer_perplexity'] for r in rr]),'parameters':rr[0]['parameters'],'training_seconds_mean':float(np.mean([r['training_seconds'] for r in rr])),'memory_state_bytes_mean':float(np.mean([r['memory']['test']['state_bytes'] for r in rr])),'memory_seconds_per_episode_mean':float(np.mean([r['memory']['test']['memory_seconds_per_episode'] for r in rr])),'memory_retrieval_accuracy_mean':float(np.mean([r['memory']['test']['memory_accuracy'] for r in rr if r['memory']['test']['memory_accuracy'] is not None])) if s!='direct' else None,'inference_seconds_mean':float(np.mean([r['test']['inference_seconds'] for r in rr]))}
    out['summary']=summary;out['paired']={'brn_minus_direct':stat([p['brn_minus_direct'] for p in out['pairs']]),'last_write_minus_direct':stat([p['last_write_minus_direct'] for p in out['pairs']])};out['primary_criterion_met']=bool(out['paired']['brn_minus_direct']['mean']>=.10 and all(x>0 for x in out['paired']['brn_minus_direct']['per_seed']));out['completed_utc']=datetime.now(timezone.utc).isoformat()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');stem=f"{cfg['experiment_id']}_{stamp}";raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    bars=[];colors={'direct':'#597c98','last_write':'#c77942','brn':'#2d8b67'}
    for i,s in enumerate(systems):
        v=summary[s]['accuracy']['mean'];sd=summary[s]['accuracy']['sd'];x=130+i*180;scale=220/.35;y=280-v*scale
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="80" height="{v*scale:.1f}" fill="{colors[s]}"/><line x1="{x+40}" y1="{y-sd*scale:.1f}" x2="{x+40}" y2="{y+sd*scale:.1f}" stroke="#222"/><line x1="{x+30}" y1="{y-sd*scale:.1f}" x2="{x+50}" y2="{y-sd*scale:.1f}" stroke="#222"/><line x1="{x+30}" y1="{y+sd*scale:.1f}" x2="{x+50}" y2="{y+sd*scale:.1f}" stroke="#222"/><text x="{x+8}" y="{y-8:.1f}" font-size="12">{v*100:.1f}%</text><text x="{x-6}" y="302" font-size="11">{s.replace("_"," ")}</text>')
    ticks=''.join(f'<line x1="75" y1="{280-v*scale:.1f}" x2="700" y2="{280-v*scale:.1f}" stroke="#ddd"/><text x="38" y="{284-v*scale:.1f}" font-size="11">{v}%</text>' for v in (0,10,20,30))
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="360"><rect width="100%" height="100%" fill="white"/><text x="30" y="28" font-size="18">Causal decoder + relational memory: held-out answer accuracy</text><text x="18" y="165" font-size="11" transform="rotate(-90 18 165)">Exact answer accuracy</text>{ticks}<line x1="75" y1="280" x2="700" y2="280" stroke="#444"/><text x="70" y="337" font-size="11">Mean ± SD across 3 seeds; 96 events; 36 keys; 32 values</text>{"".join(bars)}</svg>',encoding='utf-8')
    table='\n'.join(f"| {s} | {x['accuracy']['mean']:.4f} ± {x['accuracy']['sd']:.4f} | {x['memory_retrieval_accuracy_mean'] if x['memory_retrieval_accuracy_mean'] is not None else '—'} | {x['answer_nll']['mean']:.3f} | {x['parameters']} | {x['training_seconds_mean']:.2f} | {x['memory_state_bytes_mean']:.0f} |" for s,x in summary.items())
    report=f'''# {cfg['experiment_id']}\n\n- **Goal:** {cfg['research_goal']}\n- **Predeclared criterion:** {cfg['primary_success_criterion']}\n- **Started/completed UTC:** {out['started_utc']} / {out['completed_utc']}\n- **Environment:** `{json.dumps(out['environment'])}`\n- **Protocol:** One token represents each of 96 generated event tuples by summing learned subject, relation, value, and event-type embeddings. A one-layer, width-32 causal Transformer predicts one of 32 answer values after a query. Direct, last-write, and BRN conditions share the decoder, labels, splits, optimizer, epochs, and checkpoint rule. Three seeds `{cfg['seeds']}`; test queries are sampled from fresh episodes. BRN receives structured event fields, so this is not a learned prose parser.\n\n## Results (mean ± sample SD across seed-level accuracies)\n\n| Condition | Exact answer accuracy | Memory retrieval accuracy | Answer NLL | Parameters | Training seconds/seed | State estimate (B) |\n|---|---:|---:|---:|---:|---:|---:|\n{table}\n\nPaired BRN-minus-direct: {out['paired']['brn_minus_direct']['mean']:+.4f} ± {out['paired']['brn_minus_direct']['sd']:.4f}; per seed `{out['paired']['brn_minus_direct']['per_seed']}`. Criterion met: **{out['primary_criterion_met']}**.\n\n**Scope:** This is a synthetic symbolic relation-recall interface test. It measures one-token answer accuracy, not natural-language generation, corpus perplexity, language quality, or general LLM ability. Memory state bytes are implementation estimates; timings are CPU measurements from this environment.\n\nRaw data: `{raw.relative_to(ROOT)}`\n'''
    rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report,encoding='utf-8');board=ROOT/'results/leaderboard/language_bridge_decoder.csv';existing=[]
    if board.exists():
        with board.open(newline='',encoding='utf-8') as f:existing=list(csv.DictReader(f))
    with board.open('w',newline='',encoding='utf-8') as f:
        fields=['experiment','system','accuracy_mean','accuracy_sd','answer_nll','answer_perplexity','parameters','training_seconds','memory_state_bytes','memory_processing_seconds'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(existing)
        for s,x in summary.items():w.writerow({'experiment':cfg['experiment_id'],'system':s,'accuracy_mean':x['accuracy']['mean'],'accuracy_sd':x['accuracy']['sd'],'answer_nll':x['answer_nll']['mean'],'answer_perplexity':x['answer_perplexity']['mean'],'parameters':x['parameters'],'training_seconds':x['training_seconds_mean'],'memory_state_bytes':x['memory_state_bytes_mean'],'memory_processing_seconds':x['memory_seconds_per_episode_mean']})
    print(json.dumps({'report':str(rep.relative_to(ROOT)),'raw':str(raw.relative_to(ROOT)),'graph':str(graph.relative_to(ROOT)),'leaderboard':str(board.relative_to(ROOT)),'primary_criterion_met':out['primary_criterion_met'],'summary':summary,'paired':out['paired']},indent=2))
if __name__=='__main__':main()
