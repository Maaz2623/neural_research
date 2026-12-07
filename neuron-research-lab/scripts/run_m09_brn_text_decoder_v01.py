"""Test confidence-aware BRN hints in a learned text-question decoder."""
from __future__ import annotations
import csv, importlib.util, json, math, platform, random, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import psutil
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
ROOT=Path(__file__).resolve().parents[1]

spec=importlib.util.spec_from_file_location('brn_text_v01',ROOT/'scripts/run_m09_brn_text_relation_memory_v01.py')
txt=importlib.util.module_from_spec(spec);spec.loader.exec_module(txt)

class Rows(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):return self.rows[i]

def collate(items):
    x=pad_sequence([z['tokens'] for z in items],batch_first=True,padding_value=0)
    y=torch.tensor([z['target'] for z in items],dtype=torch.long)
    mem=torch.tensor([z['memory_value'] for z in items],dtype=torch.long)
    conf=torch.tensor([z['confidence'] for z in items],dtype=torch.float32)
    return x,y,mem,conf

class TextAnswerDecoder(nn.Module):
    def __init__(self,vocab_size,hidden_size,nvalues,gate,initial_gate_bias=-.905):
        super().__init__();self.embedding=nn.Embedding(vocab_size+1,hidden_size,padding_idx=0)
        self.encoder=nn.GRU(hidden_size,hidden_size,batch_first=True,bidirectional=True)
        self.head=nn.Linear(2*hidden_size,nvalues);self.gate=gate
        if gate=='global':self.copy_scale=nn.Parameter(torch.tensor(0.0))
        elif gate=='confidence':
            self.w0=nn.Parameter(torch.tensor(float(initial_gate_bias)));self.w1=nn.Parameter(torch.tensor(0.0))
    def forward(self,tokens,memory_value=None,confidence=None):
        lengths=(tokens!=0).sum(1).clamp_min(1).cpu()
        emb=self.embedding(tokens)
        packed=nn.utils.rnn.pack_padded_sequence(emb,lengths,batch_first=True,enforce_sorted=False)
        _,h=self.encoder(packed);state=torch.cat((h[-2],h[-1]),dim=-1);logits=self.head(state)
        if self.gate!='none' and memory_value is not None:
            valid=memory_value>=0
            hot=nn.functional.one_hot(memory_value.clamp_min(0),num_classes=logits.shape[-1]).to(logits.dtype)
            if self.gate=='global':alpha=self.copy_scale.expand(tokens.shape[0])
            else:
                c=confidence.clamp(1e-4,1.-1e-4);lc=torch.log(c)-torch.log1p(-c)
                alpha=nn.functional.softplus(self.w0+self.w1*lc)
            logits=logits+hot*(valid.to(logits.dtype)*alpha).unsqueeze(1)
        return logits

def make_memory(kind,cfg):
    if kind=='last_write':return txt.base.LastWriteRelationalMemory()
    return txt.base.AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],.275,.002)

def query_confidence(mem,pred,key):
    if pred is None:return 0.
    idx=mem._index({'context':key[0],'subject':key[1],'relation':key[2]})
    if pred+1==mem.top1[idx]:return float(mem.p1[idx])
    if pred+1==mem.top2[idx]:return float(mem.p2[idx])
    return float(mem._per_residual(idx))

def prep_split(parser,vocab,cfg,seed,count,offset,heldout,condition):
    rows=[];field_ok=field_n=0;retrieval_ok=retrieval_n=0;states=[];memory_seconds=[];parser_seconds=[]
    for ep in range(count):
        events,queries=txt.generate_episode(cfg,seed+offset,ep,cfg['noise_rates'])
        all_events=events+queries
        texts=[txt.utterance(e,None,random.Random(seed*1009+ep+i),heldout) for i,e in enumerate(all_events)]
        p0=time.perf_counter();preds=txt.base.parse_neural_batch(parser,texts,vocab,torch.device('cpu'));parser_seconds.append(time.perf_counter()-p0)
        labels=[txt.base.labels(e) for e in all_events]
        for p,y,e in zip(preds,labels,all_events):
            nfields=3 if e['kind']=='query' else 4;field_ok+=sum(int(a==b) for a,b in zip(p[:nfields],y[:nfields]));field_n+=nfields
        n=len(events);pe=preds[:n];pq=preds[n:]
        mem=None;mt=time.perf_counter()
        if condition in ('last_write','brn_global','brn_confidence','brn_nogate'):
            mem=make_memory('last_write' if condition=='last_write' else 'brn',cfg)
            for i,(e,p) in enumerate(zip(events,pe)):
                mapped={'kind':'observe','context':int(p[0]),'subject':int(p[1]),'relation':int(p[2]),'value':int(p[3])}
                if condition=='last_write':mem.observe(mapped)
                else:mem.step(mapped,i)
            states.append(mem.state_bytes_estimate())
        for qi,(q,p) in enumerate(zip(queries,pq)):
            key=(int(p[0]),int(p[1]),int(p[2]));mv=None;conf=0.
            if mem is not None:
                qevent={'kind':'query','context':key[0],'subject':key[1],'relation':key[2]}
                mv=mem.query(qevent) if condition=='last_write' else mem.step(qevent,len(events)+retrieval_n)
                if condition!='last_write':conf=query_confidence(mem,mv,key)
                else:conf=1.0 if mv is not None else 0.
                retrieval_ok+=int(mv==q['target']);retrieval_n+=1
            ids=[vocab.get(w,1) for w in txt.clean_tokens(texts[n+qi])]
            rows.append({'tokens':torch.tensor(ids,dtype=torch.long),'target':int(q['target']),'memory_value':-1 if mv is None else int(mv),'confidence':conf})
        memory_seconds.append(time.perf_counter()-mt)
    return rows,{'parser_field_accuracy':field_ok/max(field_n,1),'memory_retrieval_accuracy':retrieval_ok/max(retrieval_n,1) if retrieval_n else None,'state_bytes':float(np.mean(states)) if states else 0.,'parser_seconds_per_episode':float(np.mean(parser_seconds)),'memory_seconds_per_episode':float(np.mean(memory_seconds))}

def batches(rows,batch,shuffle,seed):
    g=torch.Generator().manual_seed(seed)
    return DataLoader(Rows(rows),batch_size=batch,shuffle=shuffle,generator=g,collate_fn=collate)

def evaluate(model,rows,cfg,condition,seed):
    model.eval();ok=0;n=0;loss=[];t0=time.perf_counter()
    with torch.no_grad():
        for x,y,m,c in batches(rows,cfg['decoder_batch_size'],False,seed):
            logits=model(x,m if condition!='direct' else None,c if condition!='direct' else None)
            loss.extend(nn.functional.cross_entropy(logits,y,reduction='none').tolist());ok+=int((logits.argmax(-1)==y).sum());n+=len(y)
    return {'accuracy':ok/n,'nll':float(np.mean(loss)),'perplexity':float(math.exp(float(np.mean(loss)))),'seconds':time.perf_counter()-t0}

def train_decoder(vocab_size,cfg,seed,condition,train,valid):
    gate={'direct':'none','brn_nogate':'none','last_write':'global','brn_global':'global','brn_confidence':'confidence'}[condition]
    # Reset the seed for every treatment so shared decoder layers start identically.
    torch.manual_seed(seed+900000)
    model=TextAnswerDecoder(vocab_size,cfg['decoder_hidden_size'],cfg['values'],gate,cfg['initial_confidence_gate_bias'])
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['decoder_learning_rate'],weight_decay=cfg['weight_decay'])
    start=time.perf_counter();best=-1;best_state=None;history=[]
    for epoch in range(cfg['decoder_epochs']):
        model.train();
        for x,y,m,c in batches(train,cfg['decoder_batch_size'],True,seed*100+epoch):
            opt.zero_grad(set_to_none=True);logits=model(x,m if condition!='direct' else None,c if condition!='direct' else None)
            loss=nn.functional.cross_entropy(logits,y);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        val=evaluate(model,valid,cfg,condition,seed+epoch);history.append(val)
        if val['accuracy']>best:best=val['accuracy'];best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    seconds=time.perf_counter()-start;model.load_state_dict(best_state)
    learned={'copy_scale':float(model.copy_scale.detach()) if gate=='global' else None,'w0':float(model.w0.detach()) if gate=='confidence' else None,'w1':float(model.w1.detach()) if gate=='confidence' else None}
    return model,{'parameters':params,'training_seconds':seconds,'history':history,'gate':learned}

def stat(values):return {'mean':float(np.mean(values)),'sd':float(np.std(values,ddof=1)) if len(values)>1 else 0.,'per_seed':[float(x) for x in values]}

def main():
    cfg=json.loads((ROOT/'experiment_configs/m09_brn_text_decoder_v01.json').read_text(encoding='utf-8-sig'))
    # Configure the naturalized parser, vocabulary and episode generator from V01.
    inherited=json.loads((ROOT/cfg['inherit_text_config']).read_text(encoding='utf-8-sig'))
    txt.SUBJECTS[:]=inherited['subjects_text']
    txt.CONTEXTS[:]=inherited['contexts_text']
    txt.RELATIONS[:]=['favorite drink','home city','weekend hobby']
    txt.VALUES[:]=inherited['values_by_relation']
    txt.configure_base();base=txt.base;torch.set_num_threads(cfg['torch_threads'])
    vocab=txt.make_vocab(cfg);systems=('direct','last_write','brn_nogate','brn_global','brn_confidence')
    run_stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_dir=ROOT/'checkpoints'/cfg['experiment_id']/run_stamp;checkpoint_dir.mkdir(parents=True,exist_ok=True)
    out={'experiment_id':cfg['experiment_id'],'config':cfg,'run_timestamp':run_stamp,'started_utc':datetime.now(timezone.utc).isoformat(),'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':8,'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','threads':cfg['torch_threads']},'parser_runs':[],'runs':[],'pairs':[]}
    for seed in cfg['seeds']:
        parser,parse_train_s,parse_losses,dims=base.train_parser(cfg,vocab,seed,torch.device('cpu'))
        out['parser_runs'].append({'seed':seed,'parameters':sum(p.numel() for p in parser.parameters()),'training_seconds':parse_train_s,'epoch_loss':parse_losses})
        split_rows={};split_stats={}
        for split,count,offset,heldout in [('train',cfg['train_episodes'],0,False),('validation',cfg['validation_episodes'],100000,True),('test',cfg['test_episodes'],200000,True)]:
            split_rows[split]={};split_stats[split]={}
            for condition in systems:
                split_rows[split][condition],split_stats[split][condition]=prep_split(parser,vocab,cfg,seed,count,offset,heldout,condition)
        metrics={}
        for condition in systems:
            model,run=train_decoder(len(vocab),cfg,seed,condition,split_rows['train'][condition],split_rows['validation'][condition])
            cp=checkpoint_dir/f'{condition}_seed_{seed}.pt';torch.save(model.state_dict(),cp)
            test=evaluate(model,split_rows['test'][condition],cfg,condition,seed+7)
            row={'seed':seed,'condition':condition,'parameters':run['parameters'],'decoder_training_seconds':run['training_seconds'],'parser_training_seconds':parse_train_s,'test':test,'gate':run['gate'],'memory_stats':split_stats['test'][condition],'checkpoint':str(cp.relative_to(ROOT))}
            out['runs'].append(row);metrics[condition]=test['accuracy']
        out['pairs'].append({'seed':seed,**metrics,'confidence_minus_global':metrics['brn_confidence']-metrics['brn_global'],'confidence_minus_lastwrite':metrics['brn_confidence']-metrics['last_write'],'brn_global_minus_nogate':metrics['brn_global']-metrics['brn_nogate'],'brn_confidence_minus_direct':metrics['brn_confidence']-metrics['direct']})
        print(f"seed {seed}: direct {metrics['direct']:.3f}; last-write {metrics['last_write']:.3f}; BRN global {metrics['brn_global']:.3f}; BRN confidence {metrics['brn_confidence']:.3f}",flush=True)
    summary={}
    for condition in systems:
        rr=[r for r in out['runs'] if r['condition']==condition]
        summary[condition]={'accuracy':stat([r['test']['accuracy'] for r in rr]),'nll':stat([r['test']['nll'] for r in rr]),'perplexity':stat([r['test']['perplexity'] for r in rr]),'parameters':rr[0]['parameters'],'decoder_training_seconds_mean':float(np.mean([r['decoder_training_seconds'] for r in rr])),'parser_training_seconds_mean':float(np.mean([r['parser_training_seconds'] for r in rr])),'state_bytes_mean':float(np.mean([r['memory_stats']['state_bytes'] for r in rr])),'parser_accuracy_mean':float(np.mean([r['memory_stats']['parser_field_accuracy'] for r in rr])),'memory_retrieval_accuracy_mean':float(np.mean([r['memory_stats']['memory_retrieval_accuracy'] for r in rr if r['memory_stats']['memory_retrieval_accuracy'] is not None])) if condition!='direct' else None,'parser_seconds_per_episode_mean':float(np.mean([r['memory_stats']['parser_seconds_per_episode'] for r in rr])),'memory_seconds_per_episode_mean':float(np.mean([r['memory_stats']['memory_seconds_per_episode'] for r in rr])),'gate_mean':{k:float(np.mean([r['gate'][k] for r in rr if r['gate'][k] is not None])) if any(r['gate'][k] is not None for r in rr) else None for k in ('copy_scale','w0','w1')}}
    out['summary']=summary;out['paired']={k:stat([p[k] for p in out['pairs']]) for k in ('confidence_minus_global','confidence_minus_lastwrite','brn_global_minus_nogate','brn_confidence_minus_direct')}
    c=cfg['criterion_thresholds'];d=out['paired']['confidence_minus_global'];lw=summary['brn_confidence']['accuracy']['mean']-summary['last_write']['accuracy']['mean']
    out['criterion_met']=bool(d['mean']>=c['min_gain_over_brn_global'] and sum(x>0 for x in d['per_seed'])>=c['min_positive_seeds'] and lw>=-c['max_gap_below_last_write'] and summary['brn_confidence']['parser_accuracy_mean']>=c['min_parser_field_accuracy'])
    out['completed_utc']=datetime.now(timezone.utc).isoformat();stamp=run_stamp;stem=f"{cfg['experiment_id']}_{stamp}"
    raw=ROOT/'results/raw'/f'{stem}.json';raw.parent.mkdir(parents=True,exist_ok=True);raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    # Graph: paired held-out accuracy by system with one-SD error bars.
    colors={'direct':'#597c98','last_write':'#c77942','brn_nogate':'#718096','brn_global':'#286c88','brn_confidence':'#6d5c9c'}
    W,H=920,450;x0,y0=90,60;scale=330
    bars=[]
    for i,cond in enumerate(systems):
        x=x0+80+i*145;v=summary[cond]['accuracy']['mean'];sd=summary[cond]['accuracy']['sd'];y=y0+(1-v)*scale;label=cond.replace('_',' ')
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="75" height="{v*scale:.1f}" fill="{colors[cond]}"/><line x1="{x+37}" y1="{y-sd*scale:.1f}" x2="{x+37}" y2="{y+sd*scale:.1f}" stroke="#222" stroke-width="2"/><text x="{x}" y="{y-8:.1f}" font-size="12">{v*100:.1f}% +/- {sd*100:.1f}</text><text x="{x-10}" y="415" font-size="11">{label}</text>')
    ticks=''.join(f'<line x1="76" y1="{y0+(1-v)*scale:.1f}" x2="875" y2="{y0+(1-v)*scale:.1f}" stroke="#ddd"/><text x="40" y="{y0+(1-v)*scale+4:.1f}" font-size="11">{int(v*100)}%</text>' for v in (0,.2,.4,.6,.8,1.))
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.parent.mkdir(parents=True,exist_ok=True);graph.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="450"><rect width="100%" height="100%" fill="white"/><text x="24" y="28" font-size="18">BRN retrieval inside a learned text-answer decoder</text><text x="16" y="230" font-size="11" transform="rotate(-90 16 230)">Held-out exact answer accuracy</text>{ticks}<line x1="76" y1="390" x2="875" y2="390" stroke="#444"/><text x="90" y="445" font-size="11">Five paired seeds; mean ± sample SD. Controlled relational text, held-out templates.</text>{"".join(bars)}</svg>',encoding='utf-8')
    table='\n'.join(f"| {c} | {s['accuracy']['mean']:.4f} ± {s['accuracy']['sd']:.4f} | {s['nll']['mean']:.3f} | {s['parameters']} | {s['decoder_training_seconds_mean']:.2f} | {s['state_bytes_mean']:.0f} | {s['parser_accuracy_mean']:.4f} |" for c,s in summary.items())
    pairlines='\n'.join(f"- {k}: {v['mean']:+.4f} ± {v['sd']:.4f}; positive in {sum(x>0 for x in v['per_seed'])}/{len(v['per_seed'])} seeds; per seed `{v['per_seed']}`" for k,v in out['paired'].items())
    report=f'''# {cfg['experiment_id']}

- **Research question:** Does confidence-aware BRN retrieval help a learned text-question decoder answer relational questions better than the same decoder with global-copy BRN, last-write, or no memory?
- **Hypothesis:** posterior confidence helps the decoder discount uncertain memory reads after noisy or revised facts.
- **Predeclared criterion:** {cfg['primary_success_criterion']}
- **Seeds:** {cfg['seeds']}; train/validation/test episodes per seed: {cfg['train_episodes']}/{cfg['validation_episodes']}/{cfg['test_episodes']}.
- **Data:** controlled English fact/query templates; parser trains on seen wording, validation and test use held-out templates. Memories receive parser predictions, not gold relation tuples. Each episode contains {cfg['updates_per_episode']} events, 144 independent keys, relation revision rate {cfg['revision_probability']}, observation noise {cfg['noise_rates']}.
- **Decoder:** bidirectional GRU question encoder, {cfg['decoder_hidden_size']} hidden units, 48 answer values. Identical architecture, answer labels, optimizer, and training schedule across conditions; only memory hint/gate changes.
- **Memory conditions:** direct/no memory; last-write + global copy; BRN without copy; BRN + global copy; BRN + confidence-aware copy. Confidence route uses `alpha(c)=softplus(w0+w1*logit(c))` and adds `alpha(c)` to the retrieved value's answer logit.
- **Environment:** `{json.dumps(out['environment'])}`.

## Results (mean ± sample SD across five seeds)

| Condition | Held-out answer accuracy | Answer NLL | Parameters | Decoder train s/seed | Memory state B | Parser field accuracy |
|---|---:|---:|---:|---:|---:|---:|
{table}

![Held-out comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)

## Paired effects

{pairlines}

Primary criterion met: **{out['criterion_met']}**. Parser fitting time and parser/memory time per episode are recorded separately in the raw result. State is an architecture estimate. This tests controlled relational text and short categorical answers, not free-form generation or broad language modeling.

## Artifacts

- Config: `experiment_configs/m09_brn_text_decoder_v01.json`
- Runner: `scripts/run_m09_brn_text_decoder_v01.py`
- Raw: `results/raw/{stem}.json`
- Graph: `results/plots/{stem}.svg`
- Checkpoints: `checkpoints/{cfg['experiment_id']}/`
'''
    rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report,encoding='utf-8')
    board=ROOT/'results/leaderboard/brn_text_decoder.csv';board.parent.mkdir(parents=True,exist_ok=True)
    with board.open('w',newline='',encoding='utf-8') as f:
        fields=['experiment','condition','accuracy_mean','accuracy_sd','nll_mean','parameters','decoder_train_seconds','memory_state_bytes','parser_accuracy','parser_seconds_episode','memory_seconds_episode']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for cond,s in summary.items():w.writerow({'experiment':cfg['experiment_id'],'condition':cond,'accuracy_mean':s['accuracy']['mean'],'accuracy_sd':s['accuracy']['sd'],'nll_mean':s['nll']['mean'],'parameters':s['parameters'],'decoder_train_seconds':s['decoder_training_seconds_mean'],'memory_state_bytes':s['state_bytes_mean'],'parser_accuracy':s['parser_accuracy_mean'],'parser_seconds_episode':s['parser_seconds_per_episode_mean'],'memory_seconds_episode':s['memory_seconds_per_episode_mean']})
    print(json.dumps({'raw':str(raw),'report':str(rep),'graph':str(graph),'criterion_met':out['criterion_met'],'summary':summary,'paired':out['paired']},indent=2))
if __name__=='__main__':main()
