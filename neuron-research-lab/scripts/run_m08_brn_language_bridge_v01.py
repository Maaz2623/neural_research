"""First decoder + BRN integration test on controlled relational text tokens.

The decoder predicts one answer token after a text-like event history and
question. Three systems share the same decoder and training budget: no memory
hint, a last-write value hint, or a sparse-BRN value hint.
"""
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

PAD,BOS,OBS,SEP,QUERY,ANSWER,MEM,NONE=range(8)
def vocab_ids(cfg):
    s0=8;r0=s0+cfg['subjects'];v0=r0+cfg['relations']
    return {'subjects':s0,'relations':r0,'values':v0,'size':v0+cfg['values']}

class TinyCausalDecoder(nn.Module):
    def __init__(self,cfg,vocab):
        super().__init__();d=cfg['hidden_size'];self.emb=nn.Embedding(vocab['size'],d);self.pos=nn.Embedding(cfg['max_sequence_length'],d)
        layer=nn.TransformerEncoderLayer(d,cfg['heads'],d*4,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
        self.blocks=nn.TransformerEncoder(layer,cfg['layers'],enable_nested_tensor=False);self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,vocab['size'])
    def forward(self,x):
        n=x.shape[1];pos=torch.arange(n,device=x.device)
        z=self.emb(x)+self.pos(pos)[None]
        mask=torch.triu(torch.ones(n,n,device=x.device,dtype=torch.bool),diagonal=1)
        return self.head(self.norm(self.blocks(z,mask=mask)))

def event_tokens(events,cfg,vids):
    out=[]
    for c,s,r,v in events:
        out.extend([OBS,vids['subjects']+s,vids['relations']+r,vids['values']+v,SEP])
    return out

def make_prompt(events,q,memory_value,cfg,vids):
    tokens=[BOS]+event_tokens(events,cfg,vids)
    if memory_value is None:tokens.extend([MEM,NONE])
    else:tokens.extend([MEM,vids['values']+int(memory_value)])
    tokens.extend([QUERY,vids['subjects']+q[1],vids['relations']+q[2],ANSWER])
    if len(tokens)>cfg['max_sequence_length']:
        raise ValueError(f"prompt length {len(tokens)} exceeds limit {cfg['max_sequence_length']}")
    return tokens

def retrieve(cfg,events,queries,method):
    if method=='direct':return [None]*len(queries),0.,0
    if method=='last_write':mem=LastWriteRelationalMemory()
    elif method=='brn':mem=AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
    else:raise ValueError(method)
    t0=time.perf_counter()
    for i,(c,s,r,v) in enumerate(events):
        row={'kind':'observe','context':c,'subject':s,'relation':r,'value':v}
        mem.observe(row) if method=='last_write' else mem.step(row,i)
    values=[]
    for j,q in enumerate(queries):
        row={'kind':'query','context':q[0],'subject':q[1],'relation':q[2]}
        values.append(mem.query(row) if method=='last_write' else mem.step(row,len(events)+j))
    return values,time.perf_counter()-t0,mem.state_bytes_estimate()

def data_split(cfg,seed,offset,episodes,n_queries,method,vids):
    rows=[];mem_times=[];states=[];memory_accuracies=[]
    for ep in range(episodes):
        ev_dicts,allq=m.generate_episode(cfg,seed+offset,ep,cfg['noise_rates'])
        ev=[(int(e['context']),int(e['subject']),int(e['relation']),int(e['value'])) for e in ev_dicts]
        rng=random.Random(seed*902117+ep+offset)
        qs=rng.sample(allq,n_queries)
        keyqs=[(q['context'],q['subject'],q['relation']) for q in qs]
        pred,elapsed,state=retrieve(cfg,ev,keyqs,method)
        mem_times.append(elapsed);states.append(state)
        if method!='direct':memory_accuracies.extend([int(p==q['target']) for p,q in zip(pred,qs)])
        for q,p in zip(qs,pred):
            key=(q['context'],q['subject'],q['relation']);hint=None if p is None else int(p)
            prompt=make_prompt(ev,key,hint,cfg,vids)
            rows.append((torch.tensor(prompt,dtype=torch.long),torch.tensor(vids['values']+int(q['target']),dtype=torch.long),
                         {'episode':ep,'query':key,'target':int(q['target']),'memory_prediction':hint}))
    return rows,{'memory_seconds_per_episode':float(np.mean(mem_times)),'state_bytes':int(np.mean(states)) if states else 0,
                 'memory_accuracy':float(np.mean(memory_accuracies)) if memory_accuracies else None}

def batch_data(rows,batch_size,shuffle,seed):
    x=torch.stack([r[0] for r in rows]);y=torch.stack([r[1] for r in rows]);g=torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x,y),batch_size=batch_size,shuffle=shuffle,generator=g)

def evaluate(model,rows,cfg,seed):
    model.eval();ok=total=0;losses=[];predictions=[];start=time.perf_counter()
    loader=batch_data(rows,cfg['batch_size'],False,seed)
    with torch.no_grad():
        for x,y in loader:
            logits=model(x)[:,-1,:]
            losses.extend(nn.functional.cross_entropy(logits,y,reduction='none').tolist())
            pred=logits.argmax(-1);predictions.extend(pred.tolist());ok+=int((pred==y).sum());total+=len(y)
    return {'accuracy':ok/max(total,1),'answer_nll':float(np.mean(losses)),
            'answer_perplexity':float(np.exp(np.mean(losses))),'inference_seconds':time.perf_counter()-start,
            'predictions':predictions}

def fit(cfg,seed,system,train,valid,vocab):
    torch.manual_seed(seed+420000);np.random.seed(seed+420000);random.seed(seed+420000)
    model=TinyCausalDecoder(cfg,vocab);params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    best=-1;best_state=None;history=[];t0=time.perf_counter()
    for epoch in range(cfg['epochs']):
        model.train();losses=[]
        loader=batch_data(train,cfg['batch_size'],True,seed*100+epoch)
        for x,y in loader:
            opt.zero_grad(set_to_none=True);logits=model(x)[:,-1,:]
            loss=nn.functional.cross_entropy(logits,y);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        val=evaluate(model,valid,cfg,seed+epoch)
        history.append({'train_answer_nll':float(np.mean(losses)),**val})
        if val['accuracy']>best:best=val['accuracy'];best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    train_seconds=time.perf_counter()-t0;model.load_state_dict(best_state)
    return model,{'parameters':params,'training_seconds':train_seconds,'history':history}

def mean_sd(vals):return {'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)),'per_seed':list(map(float,vals))}

def main():
    cfg=json.loads((ROOT/'experiment_configs/m08_brn_language_bridge_v01.json').read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['torch_threads']);vids=vocab_ids(cfg);systems=('direct','last_write','brn')
    result={'config':cfg,'started_utc':datetime.now(timezone.utc).isoformat(),
      'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','logical_cpus':8},
      'vocabulary_size':vids['size'],'runs':[],'episodes':[],'pairs':[]}
    for seed in cfg['seeds']:
        train_by={};valid_by={};test_by={};mem_meta={}
        for system in systems:
            train_by[system],tm=data_split(cfg,seed,0,cfg['train_episodes'],cfg['train_queries_per_episode'],system,vids)
            valid_by[system],vm=data_split(cfg,seed,100000,cfg['validation_episodes'],cfg['train_queries_per_episode'],system,vids)
            test_by[system],xm=data_split(cfg,seed,200000,cfg['test_episodes'],cfg['test_queries_per_episode'],system,vids)
            mem_meta[system]={'train':tm,'validation':vm,'test':xm}
        trained={}
        for system in systems:
            model,meta=fit(cfg,seed,system,train_by[system],valid_by[system],vids)
            checkpoint_dir=ROOT/'checkpoints'/cfg['experiment_id'];checkpoint_dir.mkdir(parents=True,exist_ok=True)
            cp=checkpoint_dir/f'seed_{seed}_{system}.pt';torch.save(model.state_dict(),cp)
            meta.update({'seed':seed,'system':system,'checkpoint':str(cp.relative_to(ROOT)),'memory':mem_meta[system]})
            result['runs'].append(meta);trained[system]=model
        for system in systems:
            model=trained[system];model.eval();rows=test_by[system]
            # Time and score the held-out answer tokens.
            metrics=evaluate(model,rows,cfg,seed+1)
            for row,prediction in zip(rows,metrics['predictions']):
                result['episodes'].append({'seed':seed,'episode':row[2]['episode'],'system':system,
                    'target':row[2]['target'],'prediction':int(prediction-vids['values']),
                    'correct':int(prediction-vids['values']==row[2]['target']),
                    'memory_prediction':row[2]['memory_prediction']})
            result['runs'][-len(systems)+systems.index(system)].update({'test':metrics,
                'memory_test':mem_meta[system]['test']})
        by={s:result['runs'][-len(systems)+i]['test']['accuracy'] for i,s in enumerate(systems)}
        result['pairs'].append({'seed':seed,'brn_minus_direct':by['brn']-by['direct'],'last_write_minus_direct':by['last_write']-by['direct'],**by})
        print(f"completed seed {seed}: direct={by['direct']:.3f}, last-write={by['last_write']:.3f}, BRN={by['brn']:.3f}",flush=True)
    summary={}
    for system in systems:
        rr=[x for x in result['runs'] if x['system']==system]
        summary[system]={'accuracy':mean_sd([x['test']['accuracy'] for x in rr]),
          'answer_nll':mean_sd([x['test']['answer_nll'] for x in rr]),
          'answer_perplexity':mean_sd([x['test']['answer_perplexity'] for x in rr]),
          'parameters':rr[0]['parameters'],'training_seconds_mean':float(np.mean([x['training_seconds'] for x in rr])),
          'memory_state_bytes_mean':float(np.mean([x['memory_test']['state_bytes'] for x in rr])),
          'memory_seconds_per_episode_mean':float(np.mean([x['memory_test']['memory_seconds_per_episode'] for x in rr])),
          'memory_retrieval_accuracy_mean':float(np.mean([x['memory_test']['memory_accuracy'] for x in rr if x['memory_test']['memory_accuracy'] is not None])) if system!='direct' else None,
          'inference_seconds_mean':float(np.mean([x['test']['inference_seconds'] for x in rr]))}
    result['summary']=summary
    result['paired']={'brn_minus_direct':mean_sd([x['brn_minus_direct'] for x in result['pairs']]),
                      'last_write_minus_direct':mean_sd([x['last_write_minus_direct'] for x in result['pairs']])}
    result['primary_criterion_met']=bool(result['paired']['brn_minus_direct']['mean']>=0.10 and all(x>0 for x in result['paired']['brn_minus_direct']['per_seed']))
    result['completed_utc']=datetime.now(timezone.utc).isoformat()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');stem=f"{cfg['experiment_id']}_{stamp}"
    raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    colors={'direct':'#597c98','last_write':'#c77942','brn':'#2d8b67'};bars=[]
    for i,s in enumerate(systems):
        v=summary[s]['accuracy']['mean'];sd=summary[s]['accuracy']['sd'];x=120+i*180;y=280-v*230
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="80" height="{v*230:.1f}" fill="{colors[s]}"/><line x1="{x+40}" y1="{y-sd*230:.1f}" x2="{x+40}" y2="{y+sd*230:.1f}" stroke="#222"/><text x="{x+8}" y="{y-8:.1f}" font-size="12">{v:.3f}</text><text x="{x-6}" y="302" font-size="11">{s.replace("_"," ")}</text>')
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="360"><rect width="100%" height="100%" fill="white"/><text x="30" y="28" font-size="18">BRN-conditioned tiny decoder: held-out answer-token accuracy</text><line x1="75" y1="280" x2="700" y2="280" stroke="#444"/><text x="70" y="337" font-size="11">Three paired seeds; 36 relation keys, 96 events, 32 value tokens</text>{"".join(bars)}</svg>'
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.write_text(svg,encoding='utf-8')
    rows=[]
    for s in systems:
        x=summary[s];retrieval='—' if x['memory_retrieval_accuracy_mean'] is None else f"{x['memory_retrieval_accuracy_mean']:.4f}";rows.append(f"| {s} | {x['accuracy']['mean']:.4f} ± {x['accuracy']['sd']:.4f} | {retrieval} | {x['answer_nll']['mean']:.3f} | {x['answer_perplexity']['mean']:.3f} | {x['parameters']} | {x['training_seconds_mean']:.2f} | {x['memory_state_bytes_mean']:.0f} | {x['memory_seconds_per_episode_mean']:.6f} |")
    report=f'''# {cfg['experiment_id']}\n\n- **Goal:** {cfg['research_goal']}\n- **Predeclared success criterion:** {cfg['primary_success_criterion']}\n- **Started/completed UTC:** {result['started_utc']} / {result['completed_utc']}\n- **Environment:** `{json.dumps(result['environment'])}`\n- **Data:** Controlled symbolic sentence grammar with 36 known relation keys, 32 categorical values, 96 updates per episode, revision rate 0.25, and noise shift 0.15→0.40. Events are serialized as short tokens; no learned text parser or real-prose corpus is used. Training uses {cfg['train_episodes']} episodes × {cfg['train_queries_per_episode']} answer tokens; validation {cfg['validation_episodes']} episodes; test {cfg['test_episodes']} fresh episodes/seed × {cfg['test_queries_per_episode']} queries. Three seeds: {cfg['seeds']}.\n- **Model:** Same {cfg['layers']}-layer, {cfg['hidden_size']}-wide causal Transformer for each condition. It predicts the next answer token after the query. Direct condition receives a no-memory marker; memory conditions receive last-write or sparse-BRN retrieval as a token. Models use identical labels, optimizer, epochs, and validation checkpoint selection.\n\n## Test results (mean ± sample SD across seed means)\n\n| Condition | Exact answer token | Memory retrieval accuracy | Answer NLL | Answer-token perplexity | Parameters | Train seconds/seed | Memory state (B) | Memory processing (s/episode) |\n|---|---:|---:|---:|---:|---:|---:|---:|\n{chr(10).join(rows)}\n\nPaired BRN-minus-direct accuracy: {result['paired']['brn_minus_direct']['mean']:+.4f} ± {result['paired']['brn_minus_direct']['sd']:.4f}; per seed `{result['paired']['brn_minus_direct']['per_seed']}`. Primary criterion met: **{result['primary_criterion_met']}**.\n\nThis is a first language-interface integration test, not a general language model result. Perplexity is measured only on one-token synthetic answers; it is not corpus perplexity. BRN and last-write receive structured event IDs, which are directly available from the controlled token grammar. No natural-language extraction, open-ended entities, language quality, or broad next-token benchmark is evaluated. State sizes are estimates, not process peak memory.\n\nRaw results: `{raw.relative_to(ROOT)}`\n'''
    rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report,encoding='utf-8')
    board=ROOT/'results/leaderboard/language_bridge_decoder.csv'
    with board.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['experiment','system','accuracy_mean','accuracy_sd','answer_nll','answer_perplexity','parameters','training_seconds','memory_state_bytes','memory_processing_seconds'])
        for s,x in summary.items():w.writerow([cfg['experiment_id'],s,x['accuracy']['mean'],x['accuracy']['sd'],x['answer_nll']['mean'],x['answer_perplexity']['mean'],x['parameters'],x['training_seconds_mean'],x['memory_state_bytes_mean'],x['memory_seconds_per_episode_mean']])
    print(json.dumps({'report':str(rep.relative_to(ROOT)),'raw':str(raw.relative_to(ROOT)),'graph':str(graph.relative_to(ROOT)),
      'leaderboard':str(board.relative_to(ROOT)),'primary_criterion_met':result['primary_criterion_met'],'summary':summary,'paired':result['paired']},indent=2))

if __name__=='__main__':main()
