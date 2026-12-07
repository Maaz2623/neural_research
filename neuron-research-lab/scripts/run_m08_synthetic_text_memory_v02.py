"""First text bridge: learn to parse short fact/query utterances into BRN events.

The language is synthetic and templated. The experiment isolates whether a
learned text front end can feed online relational memory; it is not an LLM
benchmark and does not use a hand-coded parser at test time except for the
explicit exact-parse reference.
"""
from __future__ import annotations
import json, math, os, platform, random, sys, time
import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from architectures.experimental.event_driven_relational_v02 import (
    AdaptiveSparseBayesianRelationalNeuronV11, GradientBayesianRelationalNeuronV08,
    LastWriteRelationalMemory,
)

FACT_TRAIN = [
    lambda c,s,r,v: f"fact {c} {s} {r} {v}",
    lambda c,s,r,v: f"in {c} {s} has {r} {v}",
    lambda c,s,r,v: f"{r} for {s} in {c} equals {v}",
    lambda c,s,r,v: f"record {c} {s} {r} as {v}",
]
FACT_HELDOUT = [
    lambda c,s,r,v: f"{c} says {s} relates {r} to {v}",
    lambda c,s,r,v: f"{r} {c} {s} equals {v}",
]
QUERY_TRAIN = [
    lambda c,s,r: f"query {c} {s} {r}",
    lambda c,s,r: f"what is {r} of {s} in {c}",
    lambda c,s,r: f"ask {c} {s} {r}",
    lambda c,s,r: f"find {r} for {s} at {c}",
]
QUERY_HELDOUT = [
    lambda c,s,r: f"for {s} and {c}, identify {r}",
    lambda c,s,r: f"return {r} attached to {s} in {c}",
]

# V02 gives the parser the previous held-out phrasings as training augmentation.
FACT_PARSER_TRAIN = FACT_TRAIN + [
    lambda c,s,r,v: f"{s} carries {v} under {r} within {c}",
    lambda c,s,r,v: f"the {r} of {s} at {c} is {v}",
]
QUERY_PARSER_TRAIN = QUERY_TRAIN + [
    lambda c,s,r: f"which value belongs to {s} for {r} in {c}",
    lambda c,s,r: f"tell me {c} {s} {r}",
]

def utterance(event, dims, rng, heldout=False):
    c,s,r = event["context"],event["subject"],event["relation"]
    names=(f"c{c}",f"s{s}",f"r{r}")
    if event["kind"] == "query":
        templates=QUERY_HELDOUT if heldout else QUERY_TRAIN
        return templates[rng.randrange(len(templates))](*names)
    v=f"v{event['value']}"
    templates=FACT_HELDOUT if heldout else FACT_TRAIN
    return templates[rng.randrange(len(templates))](*names,v)

def make_vocab(cfg):
    texts=[]
    for c in range(cfg["contexts"]):
      for s in range(cfg["subjects"]):
       for r in range(cfg["relations"]):
        for v in range(cfg["values"]):
         texts.extend(f(*[f"c{c}",f"s{s}",f"r{r}",f"v{v}"]).split() for f in FACT_PARSER_TRAIN)
        e={"kind":"query","context":c,"subject":s,"relation":r}
        texts.extend(f(f"c{c}",f"s{s}",f"r{r}").split() for f in QUERY_PARSER_TRAIN)
    words=sorted({w for row in texts for w in row})
    return {"<unk>":1,**{w:i+2 for i,w in enumerate(words)}}

def labels(event):
    return [event["context"],event["subject"],event["relation"],
            event["value"] if event["kind"]=="observe" else 0]

def make_examples(cfg, vocab, seed):
    rng=random.Random(seed); rows=[]; ys=[]
    for _ in range(cfg["train_parser_examples"]):
        ev={"context":rng.randrange(cfg["contexts"]),"subject":rng.randrange(cfg["subjects"]),
            "relation":rng.randrange(cfg["relations"]),"kind":"observe" if rng.random()<.8 else "query"}
        if ev["kind"]=="observe": ev["value"]=rng.randrange(cfg["values"])
        words=(FACT_PARSER_TRAIN[rng.randrange(len(FACT_PARSER_TRAIN))](f"c{ev['context']}",f"s{ev['subject']}",f"r{ev['relation']}",f"v{ev['value']}")
               if ev['kind']=='observe' else QUERY_PARSER_TRAIN[rng.randrange(len(QUERY_PARSER_TRAIN))](f"c{ev['context']}",f"s{ev['subject']}",f"r{ev['relation']}" )).split()
        rows.append([vocab[w] for w in words]);ys.append(labels(ev))
    width=max(map(len,rows));x=np.zeros((len(rows),width),np.int64)
    for i,row in enumerate(rows): x[i,:len(row)]=row
    return torch.tensor(x),torch.tensor(ys,dtype=torch.long)

class TextEventParser(nn.Module):
    def __init__(self,n_vocab,dim,dims):
        super().__init__(); self.emb=nn.Embedding(n_vocab+1,dim,padding_idx=0)
        self.enc=nn.GRU(dim,dim,batch_first=True,bidirectional=True)
        self.heads=nn.ModuleList(nn.Linear(dim*2,n) for n in dims)
    def forward(self,x):
        mask=(x!=0).unsqueeze(-1); z=self.emb(x); h,_=self.enc(z)
        pooled=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
        return [head(pooled) for head in self.heads]

def train_parser(cfg,vocab,seed,device):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    dims=[cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values']]
    model=TextEventParser(len(vocab),48,dims).to(device)
    x,y=make_examples(cfg,vocab,seed+88001)
    data=DataLoader(TensorDataset(x,y),batch_size=cfg['batch_size'],shuffle=True)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.01)
    start=time.perf_counter(); losses=[]
    for _ in range(cfg['parser_epochs']):
        model.train(); total=0.; n=0
        for bx,by in data:
            bx=bx.to(device);by=by.to(device);opt.zero_grad(set_to_none=True)
            logits=model(bx); loss=sum(nn.functional.cross_entropy(o,by[:,i]) for i,o in enumerate(logits))
            loss.backward();opt.step();total+=float(loss.detach());n+=1
        losses.append(total/max(n,1))
    return model, time.perf_counter()-start, losses, dims

def parse_neural_batch(model,texts,vocab,device):
    rows=[[vocab.get(w,1) for w in text.split()] for text in texts]
    width=max(map(len,rows)); x=torch.zeros((len(rows),width),dtype=torch.long,device=device)
    for i,row in enumerate(rows):x[i,:len(row)]=torch.tensor(row,device=device)
    model.eval()
    with torch.no_grad(): logits=model(x)
    return [[int(logit[i].argmax().item()) for logit in logits] for i in range(len(rows))]

def parse_exact(text,cfg):
    # Canonical token extraction, used only to establish the parser ceiling.
    toks=text.replace(',','').replace('?','').split()
    mapping={}
    for t in toks:
        if len(t)>1 and t[0] in 'csr' and t[1:].isdigit(): mapping[t[0]]=int(t[1:])
        if len(t)>1 and t[0]=='v' and t[1:].isdigit(): mapping['v']=int(t[1:])
    return [mapping.get('c',0),mapping.get('s',0),mapping.get('r',0),mapping.get('v',0)]

def generate_episode(cfg,seed,episode_idx,noise_rate):
    rng=random.Random(seed*100000+episode_idx); dims=[cfg['contexts'],cfg['subjects'],cfg['relations']]
    noise_schedule=noise_rate
    truth={(c,s,r):rng.randrange(cfg['values']) for c in range(dims[0]) for s in range(dims[1]) for r in range(dims[2])}
    events=[]
    slots=list(truth)
    for ui in range(cfg['updates_per_episode']):
        rate_index=0 if ui<cfg['updates_per_episode']*cfg['switch_fraction'] else 1
        current_noise=noise_schedule[rate_index] if isinstance(noise_schedule,(list,tuple)) else noise_schedule
        key=rng.choice(slots); old=truth[key]; z=rng.random()
        if z<cfg['revision_probability']:
            value=rng.randrange(cfg['values']-1); value+=value>=old; truth[key]=value
        elif z<cfg['revision_probability']+current_noise:
            value=rng.randrange(cfg['values']-1); value+=value>=old
        else:value=old
        events.append({"kind":"observe","context":key[0],"subject":key[1],"relation":key[2],"value":value})
    queries=[{"kind":"query","context":c,"subject":s,"relation":r,"target":truth[c,s,r]}
             for c,s,r in slots]
    return events,queries

def corrupt_key(event,cfg,rng):
    e=dict(event)
    for field,maximum in (("context",cfg["contexts"]),("subject",cfg["subjects"]),("relation",cfg["relations"])):
        if rng.random()<cfg.get("key_noise_probability",0):
            x=rng.randrange(maximum-1); e[field]=x+(x>=e[field])
    return e

def run_memory(model_name,parser,events,queries,cfg,seed,parse_accuracy,parser_seconds):
    if model_name=='sparse_brn':
        mem=AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],
            cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
    elif model_name=='score_online':
        mem=GradientBayesianRelationalNeuronV08(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],
            cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
    else: mem=LastWriteRelationalMemory()
    rng=random.Random(seed); t0=time.perf_counter(); step=0
    for ev in events:
        parsed=ev["parsed"]
        mapped=corrupt_key({"kind":"observe","context":parsed[0],"subject":parsed[1],"relation":parsed[2],"value":parsed[3]},cfg,rng)
        if model_name in ('sparse_brn','score_online'):mem.step(mapped,step)
        else:mem.observe(mapped)
        step+=1
    correct=0; total=0
    for qi,q in enumerate(queries):
        parsed=q["parsed"]
        query={"kind":"query","context":parsed[0],"subject":parsed[1],"relation":parsed[2]}
        got=mem.step(query,step+qi) if model_name in ('sparse_brn','score_online') else mem.query(query)
        correct+=int(got==q['target']);total+=1
    elapsed=time.perf_counter()-t0
    return {"accuracy":correct/total,"correct":correct,"total":total,"parse_field_accuracy":parse_accuracy,
            "parser_seconds_per_episode":parser_seconds,"memory_seconds_per_episode":elapsed,
            "end_to_end_seconds_per_episode":elapsed+parser_seconds,"state_bytes_estimate":mem.state_bytes_estimate(),"writes":mem.writes}

def mean_sd(vals): return {"mean":float(np.mean(vals)),"sd":float(np.std(vals,ddof=1)) if len(vals)>1 else 0.}

def run(cfg):
    torch.set_num_threads(cfg['torch_threads']); device=torch.device('cpu')
    vocab=make_vocab(cfg); out=[]; parser_training=[]; started=datetime.now(timezone.utc).isoformat()
    for seed in cfg['seeds']:
        model,train_s,losses,dims=train_parser(cfg,vocab,seed,device)
        parser_training.append({"seed":seed,"train_seconds":train_s,"epoch_loss":losses})
        for phase,heldout in (("seen_templates",False),("heldout_templates",True)):
            episode_rows=[]; parse_times=[]
            for ep in range(cfg['episodes_per_seed']):
                events,queries=generate_episode(cfg,seed+1000,ep,cfg['noise_rates'])
                trng=random.Random(seed*10_000_000+ep+(1 if heldout else 0))
                all_events=events+queries
                texts=[utterance(ev,cfg,trng,heldout) for ev in all_events]
                pstart=time.perf_counter(); neural=parse_neural_batch(model,texts,vocab,device); parse_elapsed=time.perf_counter()-pstart
                exact=[parse_exact(t,cfg) for t in texts]
                n=len(events); gold=[labels(e) for e in all_events]
                for parser,pred in (("exact",exact),("neural",neural)):
                    pacc=float(np.mean([a==b for row,y in zip(pred,gold) for a,b in zip(row,y)]))
                    parsed_events=[{**ev,"parsed":pr} for ev,pr in zip(events,pred[:n])]
                    parsed_queries=[{**q,"parsed":pr} for q,pr in zip(queries,pred[n:])]
                    parser_ep=parse_elapsed if parser=="neural" else 0.
                    parse_times.append(parser_ep)
                    # Paired online memories consume the exact same parser output.
                    for memory in ('last_write','sparse_brn','score_online'):
                        res=run_memory(memory,parser,parsed_events,parsed_queries,cfg,
                            seed*10000+ep,pacc,parser_ep)
                        episode_rows.append({"phase":phase,"memory":memory,"parser":parser,"seed":seed,"episode":ep,**res})
            out.extend(episode_rows)
    groups={}
    for phase in ('seen_templates','heldout_templates'):
      for memory in ('last_write','sparse_brn','score_online'):
       for parser in ('exact','neural'):
        rows=[r for r in out if r['phase']==phase and r['memory']==memory and r['parser']==parser]
        byseed=[]
        for seed in cfg['seeds']:
            sr=[r for r in rows if r['seed']==seed]
            byseed.append({k:float(np.mean([r[k] for r in sr])) for k in
                ('accuracy','parse_field_accuracy','parser_seconds_per_episode','memory_seconds_per_episode',
                 'end_to_end_seconds_per_episode','state_bytes_estimate','writes')})
        groups[f'{phase}/{memory}/{parser}']={k:mean_sd([x[k] for x in byseed]) for k in byseed[0]}
        groups[f'{phase}/{memory}/{parser}']['per_seed']=byseed
    return {"config":cfg,"started_utc":started,"completed_utc":datetime.now(timezone.utc).isoformat(),
        "environment":{"python":sys.version,"platform":platform.platform(),"cpu":platform.processor(),"logical_cpus":os.cpu_count(),
            "torch":torch.__version__,"numpy":np.__version__,"device":str(device),"threads":cfg['torch_threads']},
        "vocabulary_size":len(vocab),"parser_parameters":sum(p.numel() for p in model.parameters()),
        "parser_training":parser_training,"results":groups,"episode_rows":out}

def svg_plot(result):
    keys=[k for k in result['results'] if k.endswith('/neural')]
    colors={'last_write':'#c97837','sparse_brn':'#286c88','score_online':'#6d5c9c'}; W,H=1040,360; x0,y0=90,50; bw=45; gap=22
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>',
        '<text x="40" y="25" font-size="18" font-family="Arial">Text-to-memory accuracy (neural parser)</text>']
    for tick in [0,.2,.4,.6,.8,1]:
        y=y0+(1-tick)*230;parts.append(f'<line x1="{x0}" y1="{y}" x2="920" y2="{y}" stroke="#ddd"/><text x="42" y="{y+4}" font-size="12">{tick:.1f}</text>')
    for i,key in enumerate(keys):
        phase,mem,_=key.split('/'); val=result['results'][key]['accuracy']['mean']; sd=result['results'][key]['accuracy']['sd']; x=x0+35+i*120
        h=230*val;y=y0+230-h
        parts.append(f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{h:.1f}" fill="{colors[mem]}"/><line x1="{x+bw/2}" y1="{y-sd*230:.1f}" x2="{x+bw/2}" y2="{y+sd*230:.1f}" stroke="#222"/>')
        parts.append(f'<text x="{x-8}" y="{y-8:.1f}" font-size="11">{val:.3f}</text>')
        parts.append(f'<text x="{x-10}" y="300" font-size="10">{mem[:5]}</text><text x="{x-8}" y="316" font-size="9">{"seen" if phase=="seen_templates" else "new tmpl"}</text>')
    parts.append('<rect x="110" y="338" width="12" height="12" fill="#c97837"/><text x="128" y="349" font-size="11">Last-write</text><rect x="240" y="338" width="12" height="12" fill="#286c88"/><text x="258" y="349" font-size="11">Sparse BRN v0.11</text><rect x="410" y="338" width="12" height="12" fill="#6d5c9c"/><text x="428" y="349" font-size="11">Full score-gradient BRN v0.8</text></svg>')
    return ''.join(parts)

def report(r,raw):
    lines=[f"# {r['config']['experiment_id']}","",f"- Started: {r['started_utc']}",f"- Hardware/software: `{json.dumps(r['environment'])}`",
      f"- Training utterances per parser seed: {r['config']['train_parser_examples']}; epochs: {r['config']['parser_epochs']}; parser parameters: {r['parser_parameters']}; training time by seed: `{json.dumps(r['parser_training'])}`",
      f"- Vocabulary: {r['vocabulary_size']} tokens. Synthetic short fact/query templates; {len(r['config']['seeds'])} seeds; {r['config']['episodes_per_seed']} test episodes per seed and template condition.",
      "- Question: can a trained text parser route fact/query utterances into relational memory, including on unseen wording templates?",
      "- Hypothesis: the BRN advantage may survive seen templates; unseen paraphrases may expose a text-interface generalization bottleneck.",
      f"- Conditions: exact canonical parser is an upper reference; neural GRU parser trains on {len(FACT_PARSER_TRAIN)} fact and {len(QUERY_PARSER_TRAIN)} query templates; held-out condition uses two paraphrases absent from training. Last-write, sparse BRN, and full score-gradient BRN receive identical parsed streams. Episodes use {r['config']['updates_per_episode']} updates, {r['config']['contexts']*r['config']['subjects']*r['config']['relations']} relation slots, {r['config']['values']} values and delayed final queries.",
      f"- Rates: revision {r['config']['revision_probability']}; observation noise shifts {r['config']['noise_rates']} at fraction {r['config']['switch_fraction']}. Online BRN initial noise estimate {r['config']['initial_noise_rate']} and rate step {r['config']['rate_step']}; key-token corruption {r['config']['key_noise_probability']}.",
      f"- Trainable parameters: parser only, {r['parser_parameters']}; memory-rule parameters: zero. Memory state is reported separately.","", "## Results (mean ± sample SD across seeds)","",
      "| Template condition | Parser | Memory | Query accuracy | Field parse accuracy | State estimate | End-to-end s/episode |", "|---|---|---|---:|---:|---:|---:|"]
    for phase in ('seen_templates','heldout_templates'):
      for parser in ('exact','neural'):
       for memory in ('last_write','sparse_brn','score_online'):
        x=r['results'][f'{phase}/{memory}/{parser}']; label='seen' if phase=='seen_templates' else 'held out'
        def f(k):return f"{x[k]['mean']:.4f} ± {x[k]['sd']:.4f}"
        lines.append(f"| {label} | {parser} | {memory} | {f('accuracy')} | {f('parse_field_accuracy')} | {x['state_bytes_estimate']['mean']:.0f} B | {x['end_to_end_seconds_per_episode']['mean']:.6f} |")
    lines += ["", "## Paired accuracy differences (mean ± sample SD across seeds)", "",
              "Positive values favor the first method in the pair. Seeds and generated streams are paired within each condition.", ""]
    for phase,parser in (("seen_templates","exact"),("heldout_templates","neural")):
        names=("last_write","sparse_brn","score_online")
        lines.append(f"### {phase}, {parser} parser")
        for left,right in (("sparse_brn","last_write"),("score_online","sparse_brn"),("score_online","last_write")):
            a=r['results'][f'{phase}/{left}/{parser}']['per_seed'];b=r['results'][f'{phase}/{right}/{parser}']['per_seed']
            diffs=[x['accuracy']-y['accuracy'] for x,y in zip(a,b)]
            lines.append(f"- {left} minus {right}: {np.mean(diffs):+.5f} ± {np.std(diffs,ddof=1):.5f}.")
    lines += ["", "## Interpretation and limitations", "", "This is a controlled synthetic text interface, not natural-language understanding or a language model. Exact parsing is a ceiling, not a learned system. Seen-template accuracy tests the memory pipeline with a trained parser; held-out-template results test compositional robustness to paraphrases. State sizes are architecture-reported estimates rather than process RSS. Parser training cost is separate from per-episode memory processing. Three seeds are an initial pilot, not a broad superiority claim.",
        "", "## Decision", "", "Compare held-out wording against V01 to assess template augmentation; compare sparse and full BRN against last-write under the denser shifted-noise stream. Next: add a Transformer transcript-answer baseline on exactly the same episodes, then test initial-fact/query key corruption.",
        "", f"Raw record: `{raw}`", ""]
    return '\n'.join(lines)

def main():
    cfg=json.loads((ROOT/'experiment_configs/m08_synthetic_text_memory_v02.json').read_text(encoding='utf-8'))
    result=run(cfg); stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    stem=f"{cfg['experiment_id']}_{stamp}"; raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    report_path=ROOT/'experiments/milestone_08'/f'{stem}.md';report_path.write_text(report(result,raw.relative_to(ROOT)),encoding='utf-8')
    plot=ROOT/'results/plots'/f'{stem}.svg';plot.write_text(svg_plot(result),encoding='utf-8')
    leader=ROOT/'results/leaderboard'/'language_bridge.csv'
    columns=['experiment','condition','parser','memory','accuracy_mean','accuracy_sd','parse_field_mean','parse_field_sd',
             'parser_parameters','parser_train_seconds_mean','state_bytes_estimate','end_to_end_seconds_per_episode']
    previous=[]
    if leader.exists():
        with leader.open(newline='',encoding='utf-8') as f: previous=[row for row in csv.DictReader(f) if row.get('experiment')!=cfg['experiment_id']]
    lines=[','.join(columns)]+[','.join(row.get(col,'') for col in columns) for row in previous]
    train_mean=float(np.mean([x['train_seconds'] for x in result['parser_training']]))
    for key,x in result['results'].items():
        condition,memory,parser=key.split('/')
        lines.append(','.join(map(str,[cfg['experiment_id'],condition,parser,memory,
            x['accuracy']['mean'],x['accuracy']['sd'],x['parse_field_accuracy']['mean'],x['parse_field_accuracy']['sd'],
            result['parser_parameters'],train_mean,x['state_bytes_estimate']['mean'],x['end_to_end_seconds_per_episode']['mean']])))
    leader.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report_path.relative_to(ROOT)),'plot':str(plot.relative_to(ROOT)),
      'leaderboard':str(leader.relative_to(ROOT)),'parser_parameters':result['parser_parameters'],
      'results':{k:{m:v['mean'] for m,v in x.items() if m in ('accuracy','parse_field_accuracy')} for k,x in result['results'].items()}},indent=2))

if __name__=='__main__':main()
