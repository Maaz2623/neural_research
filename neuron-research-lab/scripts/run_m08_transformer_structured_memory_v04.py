"""Full-context text Transformer vs Transformer-extracted relational memory.

The sentence Transformer is trained once and frozen. Each 720-event context is
encoded once into event vectors, then reused for many query rows by a small
cross-attention reader. The same parser's discrete predictions feed the
last-write, sparse BRN, and full BRN controls. This removes V01's 96-event
window mismatch while retaining transparent parser/memory separation.
"""
from __future__ import annotations
import csv, importlib.util, json, os, platform, random, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import (
    AdaptiveSparseBayesianRelationalNeuronV11,GradientBayesianRelationalNeuronV08,LastWriteRelationalMemory)
spec=importlib.util.spec_from_file_location('m08v02',ROOT/'scripts/run_m08_synthetic_text_memory_v02.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
spec1=importlib.util.spec_from_file_location('m08_transformer_v01',ROOT/'scripts/run_m08_transformer_memory_v01.py')
base=importlib.util.module_from_spec(spec1);spec1.loader.exec_module(base)

class StructuredEventTransformer(nn.Module):
    """Cross-attend over the full sequence of parser-extracted relational events."""
    def __init__(self,contexts=4,subjects=12,relations=3,values=64,dim=64,heads=4,max_events=720):
        super().__init__();self.subjects=subjects;self.relations=relations
        self.keys=nn.Embedding(contexts*subjects*relations,dim);self.values=nn.Embedding(values,dim)
        self.query_type=nn.Parameter(torch.zeros(1,1,dim));self.positions=nn.Embedding(max_events,dim)
        self.attn=nn.MultiheadAttention(dim,heads,batch_first=True)
        self.norm1=nn.LayerNorm(dim);self.ff=nn.Sequential(nn.Linear(dim,dim*2),nn.GELU(),nn.Linear(dim*2,dim))
        self.norm2=nn.LayerNorm(dim);self.out=nn.Linear(dim,values)
    def _key_id(self,ids):return (ids[...,0]*self.subjects+ids[...,1])*self.relations+ids[...,2]
    def forward(self,event_ids,query_ids):
        if event_ids.dim()==2:event_ids=event_ids.unsqueeze(0)
        if query_ids.dim()==2:query_ids=query_ids.unsqueeze(0)
        pos=torch.arange(event_ids.shape[1],device=event_ids.device)
        key_ids=self._key_id(event_ids);qkey=self._key_id(query_ids)
        kv=self.keys(key_ids)+self.values(event_ids[...,3])+self.positions(pos)[None,:,:]
        q=self.keys(qkey)+self.query_type
        attended,_=self.attn(q,kv,kv,need_weights=False)
        z=self.norm1(q+attended);z=self.norm2(z+self.ff(z));return self.out(z)

def extract(model,texts,vocab,device,batch=128):
    all_h=[];all_ids=[];model.eval();start=time.perf_counter()
    with torch.no_grad():
        for i in range(0,len(texts),batch):
            chunk=texts[i:i+batch];x=base.pad_batch(chunk,vocab,device,32)
            h=model.encode(x)
            logits=[head(h) for head in model.heads]
            pred=torch.stack([z.argmax(-1) for z in logits],dim=1)
            all_h.append(h.cpu());all_ids.append(pred.cpu())
    return torch.cat(all_h),torch.cat(all_ids),time.perf_counter()-start

def encode_episode(cfg,seed,ep,heldout,parser,vocab,device,query_sample=None):
    events,queries=m.generate_episode(cfg,seed,ep,cfg['noise_rates'])
    rng=random.Random(seed*10_000_000+ep+(1 if heldout else 0))
    texts=[m.utterance(e,cfg,rng,heldout) for e in events+queries]
    vectors,ids,elapsed=extract(parser,texts,vocab,device)
    evvec=vectors[:len(events)][None,:,:].to(device);qvec=vectors[len(events):].to(device)
    evpred=ids[:len(events)].numpy();qpred=ids[len(events):].numpy()
    if query_sample is not None:
        evq=queries;idxs=list(query_sample);queries=[evq[i] for i in idxs];qvec=qvec[idxs];qpred=qpred[idxs]
    return events,queries,evvec,qvec,evpred,qpred,elapsed

def memory_eval(cfg,events,queries,event_ids,query_ids):
    results={}
    for name in ('last_write','sparse_brn','score_online'):
        if name=='last_write':mem=LastWriteRelationalMemory()
        elif name=='sparse_brn':mem=AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
        else:mem=GradientBayesianRelationalNeuronV08(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
        t0=time.perf_counter()
        for i,(e,p) in enumerate(zip(events,event_ids)):
            row={'kind':'observe','context':int(p[0]),'subject':int(p[1]),'relation':int(p[2]),'value':int(p[3])}
            if name=='last_write':mem.observe(row)
            else:mem.step(row,i)
        answers=[]
        for j,(q,p) in enumerate(zip(queries,query_ids)):
            row={'kind':'query','context':int(p[0]),'subject':int(p[1]),'relation':int(p[2])}
            ans=mem.query(row) if name=='last_write' else mem.step(row,len(events)+j)
            answers.append(ans)
        elapsed=time.perf_counter()-t0
        results[name]={'answers':answers,'accuracy':float(np.mean([a==q['target'] for a,q in zip(answers,queries)])),
            'state_bytes':mem.state_bytes_estimate(),'processing_seconds':elapsed}
    return results

def cache_split(cfg,seed,n_episodes,offset,parser,vocab,device,queries_per_episode=None):
    cache=[];start=time.perf_counter()
    for ep in range(n_episodes):
        events,queries=m.generate_episode(cfg,seed+offset,ep,cfg['noise_rates'])
        rng=random.Random(seed*713000+ep+offset)
        if queries_per_episode is not None:
            indices=sorted(rng.sample(range(len(queries)),queries_per_episode));queries=[queries[i] for i in indices]
        texts=[m.utterance(e,cfg,rng,False) for e in events+queries]
        _,ids,_=extract(parser,texts,vocab,device)
        cache.append({'events':events,'queries':queries,'event_vectors':ids[:len(events)].to(device),
            'query_vectors':ids[len(events):].to(device),'event_ids':ids[:len(events)].numpy(),'query_ids':ids[len(events):].numpy(),
            'targets':torch.tensor([q['target'] for q in queries],dtype=torch.long,device=device)})
    return cache,time.perf_counter()-start

def train_reader(cfg,train,valid,seed,device):
    torch.manual_seed(seed+250000);np.random.seed(seed+250000);random.seed(seed+250000)
    reader=StructuredEventTransformer(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],max_events=cfg['updates_per_episode']).to(device)
    opt=torch.optim.AdamW(reader.parameters(),lr=cfg['learning_rate'],weight_decay=.01)
    train_hist=[];val_hist=[];best=-1.;best_state=None;start=time.perf_counter()
    for epoch in range(cfg['qa_epochs']):
        reader.train();order=list(range(len(train)));random.shuffle(order);losses=[]
        for idx in order:
            row=train[idx];opt.zero_grad(set_to_none=True)
            logits=reader(row['event_vectors'],row['query_vectors'])[0]
            loss=nn.functional.cross_entropy(logits,row['targets']);loss.backward();torch.nn.utils.clip_grad_norm_(reader.parameters(),1.);opt.step()
            losses.append(float(loss.detach()))
        reader.eval();correct=total=0;vloss=[]
        with torch.no_grad():
            for row in valid:
                logits=reader(row['event_vectors'],row['query_vectors'])[0]
                vloss.append(float(nn.functional.cross_entropy(logits,row['targets'])))
                correct+=int((logits.argmax(-1)==row['targets']).sum());total+=len(row['targets'])
        acc=correct/max(total,1);train_hist.append(float(np.mean(losses)));val_hist.append({'loss':float(np.mean(vloss)),'accuracy':acc})
        if acc>best:best=acc;best_state={k:v.detach().cpu().clone() for k,v in reader.state_dict().items()}
    reader.load_state_dict(best_state);return reader,time.perf_counter()-start,train_hist,val_hist

def evaluate(cfg,parser,reader,vocab,device,seed,wording):
    heldout=wording=='heldout';rows=[];state=0;times={'extractor':[],'reader':[],'memory':[]};
    for ep in range(cfg['episodes_per_seed']):
        events,all_queries=m.generate_episode(cfg,seed+1000,ep,cfg['noise_rates'])
        rng=random.Random(seed*700000+ep);indices=sorted(rng.sample(range(len(all_queries)),cfg['evaluation_queries_per_episode']))
        queries=[all_queries[i] for i in indices]
        trng=random.Random(seed*10_000_000+ep+(1 if heldout else 0))
        all_text=[m.utterance(e,cfg,trng,heldout) for e in events+queries]
        t0=time.perf_counter();vec,ids,_=extract(parser,all_text,vocab,device);extract_s=time.perf_counter()-t0
        ev_ids=ids[:len(events)].numpy();q_ids=ids[len(events):].numpy()
        evvec=torch.tensor(ev_ids,dtype=torch.long,device=device);qvec=torch.tensor(q_ids,dtype=torch.long,device=device)
        pcorrect=sum(a==b for p,e in zip(ev_ids,events) for a,b in zip(p,m.labels(e)))
        ptotal=4*len(events);qcorrect=sum(a==b for p,q in zip(q_ids,queries) for a,b in zip(p[:3],m.labels(q)[:3]));qtotal=3*len(queries)
        parse={'fact':pcorrect/ptotal,'query':qcorrect/qtotal,'relevant':(pcorrect+qcorrect)/(ptotal+qtotal)}
        mem=memory_eval(cfg,events,queries,ev_ids,q_ids)
        for name,x in mem.items():
            rows.append({'seed':seed,'episode':ep,'wording':wording,'system':name,'accuracy':x['accuracy'],'fact_parse_accuracy':parse['fact'],
                'query_key_accuracy':parse['query'],'relevant_parse_accuracy':parse['relevant'],'state_bytes':x['state_bytes'],
            'processing_seconds':x['processing_seconds'],'extractor_seconds':extract_s,
            'end_to_end_seconds':x['processing_seconds']+extract_s})
            times['memory'].append((name,x['processing_seconds']))
        reader.eval();t0=time.perf_counter()
        with torch.no_grad():pred=reader(evvec,qvec)[0].argmax(-1).cpu().numpy()
        read_s=time.perf_counter()-t0;acc=float(np.mean(pred==np.array([q['target'] for q in queries])))
        rows.append({'seed':seed,'episode':ep,'wording':wording,'system':'structured_transformer','accuracy':acc,
            'fact_parse_accuracy':parse['fact'],'query_key_accuracy':parse['query'],'relevant_parse_accuracy':parse['relevant'],
            'state_bytes':None,'processing_seconds':read_s,'extractor_seconds':extract_s,
            'end_to_end_seconds':read_s+extract_s})
        times['reader'].append(read_s);times['extractor'].append(extract_s)
    return rows,times

def summarize(cfg,rows):
    groups={}
    for wording in ('familiar','heldout'):
      for system in ('structured_transformer','last_write','sparse_brn','score_online'):
        rr=[x for x in rows if x['wording']==wording and x['system']==system];byseed=[]
        for seed in cfg['seeds']:
            sr=[x for x in rr if x['seed']==seed]
            byseed.append({k:float(np.mean([x[k] for x in sr if x.get(k) is not None])) for k in ('accuracy','fact_parse_accuracy','query_key_accuracy','relevant_parse_accuracy','state_bytes','processing_seconds','extractor_seconds','end_to_end_seconds') if any(x.get(k) is not None for x in sr)})
        keys=set.intersection(*(set(x) for x in byseed))
        groups[f'{wording}/{system}']={k:{'mean':float(np.mean([x[k] for x in byseed])),'sd':float(np.std([x[k] for x in byseed],ddof=1))} for k in keys}
        groups[f'{wording}/{system}']['per_seed']=byseed
    return groups

def paired(cfg,groups,wording,a,b):
    x=groups[f'{wording}/{a}']['per_seed'];y=groups[f'{wording}/{b}']['per_seed'];d=[u['accuracy']-v['accuracy'] for u,v in zip(x,y)]
    return {'mean':float(np.mean(d)),'sd':float(np.std(d,ddof=1))}

def svg(r):
    systems=('structured_transformer','last_write','sparse_brn','score_online');colors=('#507c9b','#c97837','#286c88','#6d5c9c')
    W,H=920,390;x0,y0=85,50;ph=250;parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/><text x="40" y="25" font-size="18">Full-context Transformer vs relational memory</text>']
    for tick in [0,.2,.4,.6,.8,1]:
        y=y0+(1-tick)*ph;parts.append(f'<line x1="{x0}" y1="{y}" x2="900" y2="{y}" stroke="#ddd"/><text x="40" y="{y+4}" font-size="12">{tick:.1f}</text>')
    parts.append(f'<line x1="{x0}" y1="{y0+(1-1/64)*ph:.1f}" x2="900" y2="{y0+(1-1/64)*ph:.1f}" stroke="#b44" stroke-dasharray="5,4"/><text x="760" y="{y0+ph-8}" font-size="10" fill="#944">chance 1/64</text>')
    for ci,wording in enumerate(('familiar','heldout')):
      for j,s in enumerate(systems):
        v=r['results'][f'{wording}/{s}']['accuracy']['mean'];sd=r['results'][f'{wording}/{s}']['accuracy']['sd'];x=115+ci*405+j*76;h=v*ph;y=y0+ph-h
        parts.append(f'<rect x="{x}" y="{y:.1f}" width="44" height="{h:.1f}" fill="{colors[j]}"/><line x1="{x+22}" y1="{y-sd*ph:.1f}" x2="{x+22}" y2="{y+sd*ph:.1f}" stroke="#222"/><text x="{x-2}" y="{y-6:.1f}" font-size="10">{v:.2f}</text><text x="{x-8}" y="322" font-size="9">{s.replace("_"," ")[:11]}</text>')
      parts.append(f'<text x="{200+ci*405}" y="350" font-size="14">{wording} wording</text>')
    parts.append('</svg>');return ''.join(parts)

def report(r,raw):
    lines=[f"# {r['config']['experiment_id']}",'',f"- Started UTC: {r['started_utc']}",f"- Hardware/software: `{json.dumps(r['environment'])}`",
      f"- Task: 144 relation slots, 64 values, 720 updates, revision 0.25, noise 0.15→0.40 halfway; {len(r['config']['seeds'])} seeds.",
      f"- Structured Transformer receives all 720 events as predicted context/subject/relation/value IDs from the frozen text parser, embeds those fields plus event positions, and cross-attends from each query key over the full episode. The same parser predictions feed the memory controls; no evaluator IDs are supplied. Test uses {r['config']['episodes_per_seed']} episodes/seed/wording, {r['config']['evaluation_queries_per_episode']} paired questions/episode.",
      f"- QA training: {r['config']['qa_train_episodes']} episodes, {r['config']['qa_train_queries_per_episode']} questions/episode, {r['config']['qa_epochs']} epochs, best validation-accuracy checkpoint. Direct reader parameters: {r['reader_parameters']}; event parser: {r['parser_parameters']}.",
      '', '## Exact-answer results (mean ± sample SD across seeds)','',
      '| Wording | System | Accuracy | Fact parse | Query key parse | State estimate | Parser s/episode | Reader/memory s/episode | End-to-end s/episode |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for wording in ('familiar','heldout'):
      for system in ('structured_transformer','last_write','sparse_brn','score_online'):
        x=r['results'][f'{wording}/{system}'];state='—' if 'state_bytes' not in x else f"{x['state_bytes']['mean']:.0f} B"
        parse='—' if 'fact_parse_accuracy' not in x else f"{x['fact_parse_accuracy']['mean']:.4f} ± {x['fact_parse_accuracy']['sd']:.4f}"
        qparse='—' if 'query_key_accuracy' not in x else f"{x['query_key_accuracy']['mean']:.4f} ± {x['query_key_accuracy']['sd']:.4f}"
        parser_time=x['extractor_seconds']['mean'] if 'extractor_seconds' in x else 0.
        e2e=x['end_to_end_seconds']['mean'] if 'end_to_end_seconds' in x else x['processing_seconds']['mean']
        lines.append(f"| {wording} | {system} | {x['accuracy']['mean']:.4f} ± {x['accuracy']['sd']:.4f} | {parse} | {qparse} | {state} | {parser_time:.6f} | {x['processing_seconds']['mean']:.6f} ± {x['processing_seconds']['sd']:.6f} | {e2e:.6f} |")
    lines+=['','## Paired comparisons','']
    for wording in ('familiar','heldout'):
        lines.append(f"### {wording}")
        for a,b in (('sparse_brn','last_write'),('score_online','sparse_brn'),('sparse_brn','structured_transformer'),('structured_transformer','last_write')):
            x=paired(r['config'],r['results'],wording,a,b);lines.append(f"- {a} minus {b}: {x['mean']:+.4f} ± {x['sd']:.4f}.")
    lines+=['','## Per-seed training, validation, and encoding costs','',
        '| Seed | Parser params | Reader params | Parser train s | Feature-cache s | Reader train s | Train loss (first→last) | Val accuracy (first→best) |','|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in r['seed_runs']:
        lines.append(f"| {x['seed']} | {r['parser_parameters']} | {r['reader_parameters']} | {x['parser_train_seconds']:.2f} | {x['feature_cache_seconds']:.2f} | {x['reader_train_seconds']:.2f} | {x['train_loss'][0]:.3f}→{x['train_loss'][-1]:.3f} | {x['val_accuracy'][0]:.3f}→{max(x['val_accuracy']):.3f} |")
    lines+=['','## Limitations and interpretation','',
        'The parser is a small supervised Transformer trained on synthetic templates, not a pretrained language model. The reader gets continuous encoded events and learns cross-attention; memory systems get the same parser’s discrete event predictions. Both have access to all 720 updates, but their representations and learning procedures differ. Three seeds and a modest synthetic training set are an initial controlled comparison. State sizes are implementation estimates, not process RSS. Parser feature-cache time is reported separately from query-time attention or memory processing. Held-out wording tests only the configured synthetic templates. Do not claim language-model improvement from this task.',
        '', '## Next experiment', '', 'If the full-context reader learns, repeat with fresh seeds and a second wording set; test noisy initial facts and query keys. If it remains near chance, increase training data and check optimization before interpreting model-family differences. Then compare on a small text corpus only after the synthetic QA comparison is stable.',
        '',f"Raw per-episode data: `{raw}`",'']
    return '\n'.join(lines)

def main():
    cfg=json.loads((ROOT/'experiment_configs/m08_transformer_memory_v04.json').read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['torch_threads']);device=torch.device('cpu');vocab=m.make_vocab(cfg)
    rows=[];seed_runs=[];started=datetime.now(timezone.utc).isoformat();ckpt=ROOT/'checkpoints'/cfg['experiment_id']/datetime.now().strftime('%Y%m%d_%H%M%S');ckpt.mkdir(parents=True,exist_ok=True)
    for seed in cfg['seeds']:
        parser,ptrain,ploss=base.train_field_transformer(cfg,vocab,seed,device)
        train,tc=cache_split(cfg,seed,cfg['qa_train_episodes'],51000,parser,vocab,device,cfg['qa_train_queries_per_episode'])
        valid,vc=cache_split(cfg,seed,cfg['qa_validation_episodes'],71000,parser,vocab,device,None)
        reader,rtrain,tloss,vhist=train_reader(cfg,train,valid,seed,device)
        ppath=ckpt/f'seed_{seed}_event_parser.pt';rpath=ckpt/f'seed_{seed}_full_context_reader.pt'
        torch.save({'state_dict':parser.state_dict(),'config':cfg,'vocabulary':vocab},ppath)
        torch.save({'state_dict':reader.state_dict(),'config':cfg},rpath)
        seed_runs.append({'seed':seed,'parser_train_seconds':ptrain,'feature_cache_seconds':tc+vc,'reader_train_seconds':rtrain,
            'parser_train_loss':ploss,'train_loss':tloss,'val_history':vhist,'val_accuracy':[x['accuracy'] for x in vhist],
            'parser_checkpoint':str(ppath.relative_to(ROOT)),'reader_checkpoint':str(rpath.relative_to(ROOT))})
        for wording in ('familiar','heldout'):
            ep_rows,_=evaluate(cfg,parser,reader,vocab,device,seed,wording);rows.extend(ep_rows)
    groups=summarize(cfg,rows);result={'config':cfg,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','threads':cfg['torch_threads']},
        'vocabulary_size':len(vocab),'parser_parameters':sum(p.numel() for p in base.TransformerClassifier(len(vocab),[cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values']],dim=48,heads=4,layers=1,max_len=32).parameters()),
        'reader_parameters':sum(p.numel() for p in StructuredEventTransformer(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],max_events=cfg['updates_per_episode']).parameters()),
        'seed_runs':seed_runs,'results':groups,'episode_rows':rows}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');stem=f"{cfg['experiment_id']}_{stamp}"
    raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report(result,raw.relative_to(ROOT)),encoding='utf-8')
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.write_text(svg(result),encoding='utf-8')
    from scripts.update_language_bridge_full_context import rebuild
    board=rebuild(ROOT)
    print(json.dumps({'report':str(rep.relative_to(ROOT)),'raw':str(raw.relative_to(ROOT)),'graph':str(graph.relative_to(ROOT)),
        'leaderboard':str(board.relative_to(ROOT)),'results':{k:{n:v['mean'] for n,v in x.items() if n in ('accuracy','fact_parse_accuracy','query_key_accuracy')} for k,x in groups.items()},
        'training':seed_runs},indent=2))

if __name__=='__main__':main()



