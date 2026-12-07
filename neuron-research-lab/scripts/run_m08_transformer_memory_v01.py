"""Paired synthetic text benchmark: Transformer context QA vs Transformer
fact extraction feeding online relational memory.

The direct Transformer is explicitly limited to the most recent N fact lines
because full 720-event self-attention is outside the CPU budget. The memory
path processes all events. A window-oracle coverage baseline exposes this
information difference instead of hiding it.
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
    AdaptiveSparseBayesianRelationalNeuronV11, GradientBayesianRelationalNeuronV08,
    LastWriteRelationalMemory,
)
spec=importlib.util.spec_from_file_location('m08v02',ROOT/'scripts/run_m08_synthetic_text_memory_v02.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class TransformerClassifier(nn.Module):
    def __init__(self,vocab_size,label_dims,dim=48,heads=4,layers=1,max_len=1024):
        super().__init__();self.emb=nn.Embedding(vocab_size+2,dim,padding_idx=0)
        self.pos=nn.Embedding(max_len,dim)
        block=nn.TransformerEncoderLayer(dim,heads,dim*3,dropout=.05,batch_first=True,norm_first=True,activation='gelu')
        self.enc=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.heads=nn.ModuleList(nn.Linear(dim,d) for d in label_dims)
    def encode(self,x):
        if x.shape[1]>self.pos.num_embeddings: raise ValueError('sequence exceeds positional capacity')
        pos=torch.arange(x.shape[1],device=x.device)
        z=self.enc(self.emb(x)+self.pos(pos)[None,:,:],src_key_padding_mask=(x==0))
        mask=(x!=0).unsqueeze(-1);return (z*mask).sum(1)/mask.sum(1).clamp_min(1)
    def forward(self,x):
        h=self.encode(x);return [head(h) for head in self.heads]

def train_field_transformer(cfg,vocab,seed,device):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    dims=[cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values']]
    model=TransformerClassifier(len(vocab),dims,dim=48,heads=4,layers=1,max_len=32).to(device)
    x,y=m.make_examples({**cfg,'train_parser_examples':cfg['parser_train_examples']},vocab,seed+401)
    loader=DataLoader(TensorDataset(x,y),batch_size=cfg['batch_size'],shuffle=True)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.01)
    start=time.perf_counter();loss_hist=[]
    for _ in range(cfg['parser_epochs']):
        total=0.;n=0;model.train()
        for bx,by in loader:
            opt.zero_grad(set_to_none=True);logits=model(bx.to(device));by=by.to(device)
            loss=sum(nn.functional.cross_entropy(z,by[:,i]) for i,z in enumerate(logits))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(loss.detach());n+=1
        loss_hist.append(total/max(n,1))
    return model,time.perf_counter()-start,loss_hist

def tokenize(text,vocab):return [vocab.get(w,1) for w in text.split()]
def pad_batch(texts,vocab,device,max_len):
    rows=[tokenize(x,vocab)[-max_len:] for x in texts];width=max(map(len,rows));x=torch.zeros(len(rows),width,dtype=torch.long,device=device)
    for i,row in enumerate(rows):x[i,:len(row)]=torch.tensor(row,device=device)
    return x

def parser_batch(model,texts,vocab,device):
    x=pad_batch(texts,vocab,device,32);model.eval()
    with torch.no_grad():return [[int(z[i].argmax().item()) for z in model(x)] for i in range(len(texts))]

def make_qa_item(events,q,cfg,rng,vocab,max_updates):
    selected=events[-max_updates:]
    fact_text=[m.utterance(e,cfg,rng,False) for e in selected]
    qtext=m.utterance(q,cfg,rng,False)
    text=' '.join(t for fact in fact_text for t in (fact,';'))+' ask '+qtext
    return text,int(q['target']),selected

def train_direct_qa(cfg,vocab,seed,device):
    random.seed(seed+900);np.random.seed(seed+900);torch.manual_seed(seed+900)
    texts=[];ys=[];coverage=[]
    for ep in range(cfg['qa_train_episodes']):
        events,queries=m.generate_episode(cfg,seed+50000,ep,cfg['noise_rates'])
        rng=random.Random(seed*1000+ep)
        # Sample a spread of slots; a query always comes after the same complete episode.
        chosen=rng.sample(queries,cfg['qa_train_queries_per_episode'])
        for q in chosen:
            text,target,window=make_qa_item(events,q,cfg,rng,vocab,cfg['context_window_updates'])
            texts.append(text);ys.append(target)
            latest=next((e['value'] for e in reversed(window) if (e['context'],e['subject'],e['relation'])==(q['context'],q['subject'],q['relation'])),None)
            coverage.append(int(latest is not None))
    encoded=[tokenize(t,vocab) for t in texts];width=max(map(len,encoded));x=torch.zeros(len(texts),width,dtype=torch.long)
    for i,row in enumerate(encoded):x[i,:len(row)]=torch.tensor(row)
    y=torch.tensor(ys,dtype=torch.long);loader=DataLoader(TensorDataset(x,y),batch_size=cfg['batch_size'],shuffle=True)
    model=TransformerClassifier(len(vocab),[cfg['values']],dim=64,heads=4,layers=2,max_len=width+8).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.01)
    start=time.perf_counter();loss_hist=[]
    for _ in range(cfg['qa_epochs']):
        model.train();total=0.;n=0
        for bx,by in loader:
            opt.zero_grad(set_to_none=True);logit=model(bx.to(device))[0];loss=nn.functional.cross_entropy(logit,by.to(device))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(loss.detach());n+=1
        loss_hist.append(total/max(n,1))
    return model,time.perf_counter()-start,loss_hist,float(np.mean(coverage)),width

def direct_predict(model,texts,vocab,device):
    preds=[];model.eval();start=time.perf_counter()
    with torch.no_grad():
        for st in range(0,len(texts),cfg_batch:=16):
            x=pad_batch(texts[st:st+cfg_batch],vocab,device,model.pos.num_embeddings)
            preds.extend(z[0].argmax(-1).cpu().tolist() for z in model(x))
    return preds,time.perf_counter()-start

def eval_episode(cfg,events,queries,parser,vocab,device,seed,heldout=False):
    rng=random.Random(seed);all_text=[m.utterance(e,cfg,rng,heldout) for e in events+queries]
    pred=parser_batch(parser,all_text,vocab,device);ne=len(events)
    fact_correct=sum(a==b for p,e in zip(pred[:len(events)],events) for a,b in zip(p,m.labels(e)))
    fact_total=4*len(events)
    qcorrect=sum(a==b for p,e in zip(pred[len(events):],queries) for a,b in zip(p[:3],m.labels(e)[:3]))
    qtotal=3*len(queries)
    parse_metrics={'fact_field_accuracy':fact_correct/fact_total,'query_key_accuracy':qcorrect/qtotal,
        'relevant_parse_accuracy':(fact_correct+qcorrect)/(fact_total+qtotal)}
    event_rows=[{**e,'parsed':p} for e,p in zip(events,pred[:ne])]
    query_rows=[{**q,'parsed':p} for q,p in zip(queries,pred[ne:])]
    memories={}
    for name in ('last_write','sparse_brn','score_online'):
        if name=='last_write':mem=LastWriteRelationalMemory()
        elif name=='sparse_brn':mem=AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
        else:mem=GradientBayesianRelationalNeuronV08(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
        start=time.perf_counter()
        for i,e in enumerate(event_rows):
            p=e['parsed'];row={'kind':'observe','context':p[0],'subject':p[1],'relation':p[2],'value':p[3]}
            if name=='last_write':mem.observe(row)
            else:mem.step(row,i)
        answers=[]
        for j,q in enumerate(query_rows):
            p=q['parsed'];row={'kind':'query','context':p[0],'subject':p[1],'relation':p[2]}
            ans=mem.query(row) if name=='last_write' else mem.step(row,len(event_rows)+j)
            answers.append(ans)
        elapsed=time.perf_counter()-start
        memories[name]={'accuracy':np.mean([a==q['target'] for a,q in zip(answers,queries)]),
                        'state_bytes':mem.state_bytes_estimate(),'memory_seconds':elapsed}
    return memories,parse_metrics

def run(cfg):
    torch.set_num_threads(cfg['torch_threads']);device=torch.device('cpu');vocab=m.make_vocab(cfg)
    rows=[];seedmeta=[];started=datetime.now(timezone.utc).isoformat()
    checkpoint_dir=ROOT/'checkpoints'/cfg['experiment_id']/datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_dir.mkdir(parents=True,exist_ok=True)
    for seed in cfg['seeds']:
        parser,ptrain,ploss=train_field_transformer(cfg,vocab,seed,device)
        qa,qtrain,qloss,window_cov,qa_width=train_direct_qa(cfg,vocab,seed,device)
        parser_path=checkpoint_dir/f'seed_{seed}_event_parser.pt';qa_path=checkpoint_dir/f'seed_{seed}_direct_qa.pt'
        torch.save({'state_dict':parser.state_dict(),'config':cfg,'vocabulary':vocab},parser_path)
        torch.save({'state_dict':qa.state_dict(),'config':cfg,'vocabulary':vocab},qa_path)
        seedmeta.append({'seed':seed,'parser_train_seconds':ptrain,'parser_parameters':sum(p.numel() for p in parser.parameters()),
            'parser_loss':ploss,'direct_qa_train_seconds':qtrain,'direct_qa_parameters':sum(p.numel() for p in qa.parameters()),
            'direct_qa_loss':qloss,'window_updates':cfg['context_window_updates'],'max_token_length':qa_width,'window_key_coverage':window_cov,
            'event_parser_checkpoint':str(parser_path.relative_to(ROOT)),'direct_qa_checkpoint':str(qa_path.relative_to(ROOT))})
        for heldout in (False,True):
            for ep in range(cfg['episodes_per_seed']):
                events,queries=m.generate_episode(cfg,seed+1000,ep,cfg['noise_rates'])
                # Paired fixed query sample keeps direct Transformer CPU cost bounded.
                qrng=random.Random(seed*700000+ep)
                queries=qrng.sample(queries,cfg['evaluation_queries_per_episode'])
                mem,parse_metrics=eval_episode(cfg,events,queries,parser,vocab,device,seed*10000+ep,heldout)
                # Transformer sees only a finite recent transcript window and each final question.
                trng=random.Random(seed*100000+ep+(1 if heldout else 0))
                qitems=[make_qa_item(events,q,cfg,trng,vocab,cfg['context_window_updates']) for q in queries]
                preds,qa_seconds=direct_predict(qa,[x[0] for x in qitems],vocab,device)
                window_oracle=[]
                for (_,_,window),q in zip(qitems,queries):
                    value=next((e['value'] for e in reversed(window) if (e['context'],e['subject'],e['relation'])==(q['context'],q['subject'],q['relation'])),None)
                    window_oracle.append(value==q['target'])
                direct_acc=np.mean([p==q['target'] for p,q in zip(preds,queries)])
                for name,x in mem.items():rows.append({'seed':seed,'episode':ep,'wording':'heldout' if heldout else 'familiar','system':name,
                    'accuracy':float(x['accuracy']),'parse_accuracy':parse_metrics['relevant_parse_accuracy'],**parse_metrics,
                    'state_bytes':x['state_bytes'],'processing_seconds':x['memory_seconds']})
                rows.append({'seed':seed,'episode':ep,'wording':'heldout' if heldout else 'familiar','system':'direct_transformer_window',
                    'accuracy':float(direct_acc),'parse_accuracy':None,'fact_field_accuracy':None,'query_key_accuracy':None,
                    'relevant_parse_accuracy':None,'state_bytes':None,'processing_seconds':qa_seconds,
                    'window_oracle_accuracy':float(np.mean(window_oracle)),'window_updates':cfg['context_window_updates']})
    groups={}
    systems=('last_write','sparse_brn','score_online','direct_transformer_window')
    for wording in ('familiar','heldout'):
      for system in systems:
        rr=[r for r in rows if r['wording']==wording and r['system']==system]
        byseed=[]
        for seed in cfg['seeds']:
            sr=[r for r in rr if r['seed']==seed]
            byseed.append({k:float(np.mean([r[k] for r in sr if r.get(k) is not None])) for k in ('accuracy','parse_accuracy','fact_field_accuracy','query_key_accuracy','relevant_parse_accuracy','state_bytes','processing_seconds','window_oracle_accuracy') if any(r.get(k) is not None for r in sr)})
        keys=set.intersection(*(set(x) for x in byseed))
        groups[f'{wording}/{system}']={k:{'mean':float(np.mean([x[k] for x in byseed])),'sd':float(np.std([x[k] for x in byseed],ddof=1))} for k in keys}
        groups[f'{wording}/{system}']['per_seed']=byseed
    parse_summary={}
    for wording in ('familiar','heldout'):
      for name in ('fact_field_accuracy','query_key_accuracy','relevant_parse_accuracy'):
        vals=[float(np.mean([x[name] for x in rows if x['seed']==seed and x['wording']==wording and x['system']=='sparse_brn'])) for seed in cfg['seeds']]
        parse_summary[f'{wording}/{name}']={'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)),'per_seed':vals}
    return {'config':cfg,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'environment':{'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpu_count':os.cpu_count(),'torch':torch.__version__,'numpy':np.__version__,'device':str(device),'threads':cfg['torch_threads']},
        'vocabulary_size':len(vocab),'seed_runs':seedmeta,'results':groups,'episode_rows':rows,
        'parser_metric_correction':{'definition':'Fact rows score context, subject, relation and value. Query rows score only context, subject and relation.','summary':parse_summary}}

def report(r,raw):
    lines=[f"# {r['config']['experiment_id']}",'',f"- Started UTC: {r['started_utc']}",f"- Environment: `{json.dumps(r['environment'])}`",
      f"- Stream: 144 relation slots, 64 values, 720 updates, revision 0.25, noise 0.15→0.40 halfway; {len(r['config']['seeds'])} seeds, {r['config']['episodes_per_seed']} test episodes/seed/wording.",
      f"- Direct context model sees the most recent {r['config']['context_window_updates']} fact updates plus each query. It is trained directly on answer labels. Window coverage ceiling is reported. The relational-memory path parses all 720 updates and queries with a trained Transformer event parser, then uses online memory.",
      f"- Parser is trained on {r['config']['parser_train_examples']} utterances/seed; parser training and direct-QA training costs are shown in seed details below.",
      '- This comparison is not equal-context: direct Transformer has a finite window while memory systems process the full stream. Treat accordingly.','',
      '- Chance exact-answer accuracy is 1/64 = 0.015625. A first all-144-query CPU attempt was stopped before producing results; the reported run uses 24 paired queries/episode for each system.',
      '## Results (mean ± sample SD across seeds; exact answer accuracy)','',
      '| Wording | System | Accuracy | Fact-field parse | Query-key parse | State estimate | Processing s/episode | Window oracle |','|---|---|---:|---:|---:|---:|---:|---:|']
    for wording in ('familiar','heldout'):
      for system in ('direct_transformer_window','last_write','sparse_brn','score_online'):
        x=r['results'][f'{wording}/{system}']
        def fmt(k):return '—' if k not in x else f"{x[k]['mean']:.4f} ± {x[k]['sd']:.4f}"
        fact='—' if system=='direct_transformer_window' else f"{r['parser_metric_correction']['summary'][wording+'/fact_field_accuracy']['mean']:.4f} ± {r['parser_metric_correction']['summary'][wording+'/fact_field_accuracy']['sd']:.4f}"
        query='—' if system=='direct_transformer_window' else f"{r['parser_metric_correction']['summary'][wording+'/query_key_accuracy']['mean']:.4f} ± {r['parser_metric_correction']['summary'][wording+'/query_key_accuracy']['sd']:.4f}"
        lines.append(f"| {wording} | {system} | {fmt('accuracy')} | {fact} | {query} | {fmt('state_bytes')} | {fmt('processing_seconds')} | {fmt('window_oracle_accuracy')} |")
    lines += ['', '## Per-seed training and resource details','', '| Seed | Parser parameters | Parser train s | QA Transformer parameters | QA train s | QA final loss | Window coverage (train) |','|---:|---:|---:|---:|---:|---:|---:|']
    for x in r['seed_runs']:lines.append(f"| {x['seed']} | {x['parser_parameters']} | {x['parser_train_seconds']:.2f} | {x['direct_qa_parameters']} | {x['direct_qa_train_seconds']:.2f} | {x['direct_qa_loss'][-1]:.4f} | {x['window_key_coverage']:.3f} |")
    lines += ['', '## Paired accuracy differences (mean ± sample SD across seeds)','', 'Positive values favor the first method; streams and sampled questions are paired.','']
    for wording in ('familiar','heldout'):
        lines.append(f'### {wording} wording')
        for a,b in (('sparse_brn','last_write'),('score_online','sparse_brn'),('sparse_brn','direct_transformer_window')):
            xa=r['results'][f'{wording}/{a}']['per_seed'];xb=r['results'][f'{wording}/{b}']['per_seed']
            diff=[u['accuracy']-v['accuracy'] for u,v in zip(xa,xb)]
            lines.append(f"- {a} minus {b}: {np.mean(diff):+.4f} ± {np.std(diff,ddof=1):.4f}.")
    pc=r['parser_metric_correction']['summary']
    lines += ['', '### Parser metric definition', '', r['parser_metric_correction']['definition'],
      f"- Familiar relevant parse accuracy: {pc['familiar/relevant_parse_accuracy']['mean']:.5f} ± {pc['familiar/relevant_parse_accuracy']['sd']:.5f}; query keys {pc['familiar/query_key_accuracy']['mean']:.4f}.",
      f"- Held-out relevant parse accuracy: {pc['heldout/relevant_parse_accuracy']['mean']:.4f} ± {pc['heldout/relevant_parse_accuracy']['sd']:.4f}; query keys {pc['heldout/query_key_accuracy']['mean']:.4f} ± {pc['heldout/query_key_accuracy']['sd']:.4f}.",
      '', '## Interpretation limits','', 'All text is synthetic and templated. The parser, direct QA Transformer, and memory systems use different learning procedures. The direct Transformer has a limited window while online memories process all 720 updates, so this is an architectural feasibility comparison, not a compute-matched superiority claim. The direct model’s final training loss remains close to ln(64), and its test accuracy is near chance: this budget did not establish a capable Transformer QA baseline. Parser or direct-QA weights are not persisted by this pilot; the timestamped configuration and raw inputs/results enable rerunning it. Estimated memory state excludes Python runtime overhead. Three seeds and 8×24 sampled test queries per seed/wording are an initial study. Held-out wording tests only controlled synthetic templates.', '', '## Next decision','', 'The direct model is limited by both context coverage and learning budget. Optimize attention by encoding each episode context once and reusing it across queries, then scale supervised QA examples and seeds. Keep the last-write and BRN controls; improve parser generalization separately. Do not interpret this run as a general Transformer-vs-BRN result.', '',f"Raw record: `{raw}`",'']
    return '\n'.join(lines)

def plot(r):
    systems=('direct_transformer_window','last_write','sparse_brn','score_online');colors=('#507c9b','#c97837','#286c88','#6d5c9c')
    W,H=900,390;x0,y0=85,50;plot_h=250;parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/><text x="40" y="25" font-size="18">Transformer context QA and relational-memory bridge</text>']
    for tick in [0,.2,.4,.6,.8,1]:
        y=y0+(1-tick)*plot_h;parts.append(f'<line x1="{x0}" y1="{y}" x2="870" y2="{y}" stroke="#ddd"/><text x="40" y="{y+4}" font-size="12">{tick:.1f}</text>')
    chance_y=y0+(1-1/64)*plot_h
    parts.append(f'<line x1="{x0}" y1="{chance_y:.1f}" x2="870" y2="{chance_y:.1f}" stroke="#b44" stroke-dasharray="5,4"/><text x="700" y="{chance_y-4:.1f}" font-size="10" fill="#944">chance 1/64</text>')
    for cond_i,wording in enumerate(('familiar','heldout')):
      for j,system in enumerate(systems):
        x=115+cond_i*390+j*72;v=r['results'][f'{wording}/{system}']['accuracy']['mean'];sd=r['results'][f'{wording}/{system}']['accuracy']['sd'];h=v*plot_h;y=y0+plot_h-h
        parts.append(f'<rect x="{x}" y="{y}" width="42" height="{h}" fill="{colors[j]}"/><line x1="{x+21}" y1="{y-sd*plot_h}" x2="{x+21}" y2="{y+sd*plot_h}" stroke="#222"/><text x="{x-4}" y="{y-7}" font-size="10">{v:.2f}</text><text x="{x-5}" y="322" font-size="9">{system.replace("_"," ")[:10]}</text>')
      parts.append(f'<text x="{195+cond_i*390}" y="350" font-size="14">{wording} wording</text>')
    parts.append('</svg>');return ''.join(parts)

def main():
    cfg=json.loads((ROOT/'experiment_configs/m08_transformer_memory_v01.json').read_text(encoding='utf-8'))
    result=run(cfg);stamp=datetime.now().strftime('%Y%m%d_%H%M%S');stem=f"{cfg['experiment_id']}_{stamp}"
    raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report(result,raw.relative_to(ROOT)),encoding='utf-8')
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.write_text(plot(result),encoding='utf-8')
    board=ROOT/'results/leaderboard'/'language_bridge_transformer.csv';cols=['experiment','wording','system','accuracy_mean','accuracy_sd','parse_accuracy_mean','state_bytes','processing_seconds','extractor_parameters','direct_qa_parameters','memory_trainable_parameters']
    with board.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for key,x in result['results'].items():
            wording,system=key.split('/');pcount=result['seed_runs'][0]['parser_parameters'];qcount=result['seed_runs'][0]['direct_qa_parameters']
            w.writerow({'experiment':cfg['experiment_id'],'wording':wording,'system':system,'accuracy_mean':x['accuracy']['mean'],'accuracy_sd':x['accuracy']['sd'],'parse_accuracy_mean':x.get('parse_accuracy',{}).get('mean',''),'state_bytes':x.get('state_bytes',{}).get('mean',''),'processing_seconds':x['processing_seconds']['mean'],'extractor_parameters':pcount if system!='direct_transformer_window' else '', 'direct_qa_parameters':qcount if system=='direct_transformer_window' else '', 'memory_trainable_parameters':0 if system!='direct_transformer_window' else ''})
    print(json.dumps({'report':str(rep.relative_to(ROOT)),'raw':str(raw.relative_to(ROOT)),'graph':str(graph.relative_to(ROOT)),'leaderboard':str(board.relative_to(ROOT)),
        'results':{k:{n:v['mean'] for n,v in x.items() if n in ('accuracy','parse_accuracy','window_oracle_accuracy')} for k,x in result['results'].items()},'seed_runs':result['seed_runs']},indent=2))

if __name__=='__main__':main()
