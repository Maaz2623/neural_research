"""Naturalized text parser -> BRN memory interface experiment.

The parser is learned from short English fact/query templates. At evaluation,
only parser predictions are passed to the memory; gold tuples are used solely
for scoring. The language remains controlled and does not represent general
natural-language understanding.
"""
from __future__ import annotations
import csv, importlib.util, json, random, re, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('m08_text_memory',ROOT/'scripts/run_m08_synthetic_text_memory_v02.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
SUBJECTS=[]; CONTEXTS=[]; RELATIONS=[]; VALUES=[]

FACT_TRAIN=[
 lambda c,s,r,v:f"in the {c}, {s}'s {r} is {v}.",
 lambda c,s,r,v:f"{s} chose {v} for {r} in the {c}.",
 lambda c,s,r,v:f"the {r} for {s} at the {c} is {v}.",
 lambda c,s,r,v:f"{v} is the {r} of {s} in the {c}.",
]
FACT_AUGMENT=[
 lambda c,s,r,v:f"at the {c}, the {r} listed for {s} is {v}.",
 lambda c,s,r,v:f"in the {c}, {s} lists {v} as their {r}.",
]
FACT_HELDOUT=[
 lambda c,s,r,v:f"{v} is {s}'s {r} at the {c}.",
 lambda c,s,r,v:f"for {s} in the {c}, the {r} is {v}.",
]
QUERY_TRAIN=[
 lambda c,s,r:f"what is {s}'s {r} in the {c}?",
 lambda c,s,r:f"tell me the {r} for {s} at the {c}.",
 lambda c,s,r:f"which {r} does {s} list in the {c}?",
 lambda c,s,r:f"find {s}'s {r} in the {c}.",
]
QUERY_AUGMENT=[
 lambda c,s,r:f"name the {r} that {s} chose at the {c}.",
 lambda c,s,r:f"return the {r} for {s} at the {c}.",
]
QUERY_HELDOUT=[
 lambda c,s,r:f"at the {c}, which {r} does {s} list?",
 lambda c,s,r:f"for {s} in the {c}, what is the {r}?",
]
FACT_PARSER_TRAIN=FACT_TRAIN+FACT_AUGMENT
QUERY_PARSER_TRAIN=QUERY_TRAIN+QUERY_AUGMENT

def clean_tokens(text):
    return re.sub(r"[^a-z0-9]+"," ",text.lower()).split()

def template_args(event):
    c=CONTEXTS[event['context']];s=SUBJECTS[event['subject']];r=RELATIONS[event['relation']]
    return c,s,r

def utterance(event,dims,rng,heldout=False):
    c,s,r=template_args(event)
    if event['kind']=='query':
        templates=QUERY_HELDOUT if heldout else QUERY_TRAIN
        return templates[rng.randrange(len(templates))](c,s,r)
    v=VALUES[event['relation']][event['value']%16]
    templates=FACT_HELDOUT if heldout else FACT_TRAIN
    return templates[rng.randrange(len(templates))](c,s,r,v)

def make_vocab(cfg):
    texts=[]
    for c in CONTEXTS:
      for s in SUBJECTS:
       for ri,r in enumerate(RELATIONS):
        for v in VALUES[ri]:
         texts.extend(clean_tokens(f(c,s,r,v)) for f in FACT_PARSER_TRAIN)
        texts.extend(clean_tokens(f(c,s,r)) for f in QUERY_PARSER_TRAIN)
    words=sorted({w for row in texts for w in row})
    return {'<unk>':1,**{w:i+2 for i,w in enumerate(words)}}

def make_examples(cfg,vocab,seed):
    rng=random.Random(seed); rows=[];ys=[]
    for _ in range(cfg['train_parser_examples']):
        c=rng.randrange(cfg['contexts']);s=rng.randrange(cfg['subjects']);r=rng.randrange(cfg['relations'])
        is_fact=rng.random()<0.8
        if is_fact:
            v=rng.randrange(16);value=v
            text=FACT_PARSER_TRAIN[rng.randrange(len(FACT_PARSER_TRAIN))](CONTEXTS[c],SUBJECTS[s],RELATIONS[r],VALUES[r][v])
        else:
            value=0
            text=QUERY_PARSER_TRAIN[rng.randrange(len(QUERY_PARSER_TRAIN))](CONTEXTS[c],SUBJECTS[s],RELATIONS[r])
        rows.append([vocab.get(w,1) for w in clean_tokens(text)])
        ys.append([c,s,r,r*16+value if is_fact else 0])
    width=max(map(len,rows));x=np.zeros((len(rows),width),dtype=np.int64)
    for i,row in enumerate(rows):x[i,:len(row)]=row
    import torch
    return torch.tensor(x),torch.tensor(ys,dtype=torch.long)

def parse_exact(text,cfg):
    toks=clean_tokens(text)
    c=next((i for i,x in enumerate(CONTEXTS) if x in toks),0)
    s=next((i for i,x in enumerate(SUBJECTS) if x.lower() in toks),0)
    r=next((i for i,x in enumerate(RELATIONS) if all(w in toks for w in x.split())),0)
    v=0
    for ri,group in enumerate(VALUES):
        found=next((j for j,x in enumerate(group) if x.lower() in toks),None)
        if found is not None:v=ri*16+found;break
    return [c,s,r,v]

def parse_neural_batch(model,texts,vocab,device):
    import torch
    rows=[[vocab.get(w,1) for w in clean_tokens(text)] for text in texts]
    width=max(map(len,rows));x=torch.zeros((len(rows),width),dtype=torch.long,device=device)
    for i,row in enumerate(rows):x[i,:len(row)]=torch.tensor(row,dtype=torch.long,device=device)
    model.eval()
    with torch.no_grad():logits=model(x)
    return [[int(logit[i].argmax().item()) for logit in logits] for i in range(len(rows))]

def generate_episode(cfg,seed,episode_idx,noise_rate):
    rng=random.Random(seed*100000+episode_idx)
    truth={(c,s,r):r*16+rng.randrange(16) for c in range(cfg['contexts']) for s in range(cfg['subjects']) for r in range(cfg['relations'])}
    events=[];slots=list(truth)
    for ui in range(cfg['updates_per_episode']):
        key=rng.choice(slots);old=truth[key]
        rate=noise_rate[0] if ui<cfg['updates_per_episode']*cfg['switch_fraction'] else noise_rate[1]
        z=rng.random()
        if z<cfg['revision_probability']:
            new=key[2]*16+rng.randrange(15);new+=new%16>=old%16;truth[key]=new;value=new
        elif z<cfg['revision_probability']+rate:
            new=key[2]*16+rng.randrange(15);new+=new%16>=old%16;value=new
        else:value=old
        events.append({'kind':'observe','context':key[0],'subject':key[1],'relation':key[2],'value':value})
    queries=[{'kind':'query','context':c,'subject':s,'relation':r,'target':truth[(c,s,r)]} for c,s,r in slots]
    return events,queries

def configure_base():
    base.FACT_TRAIN=FACT_TRAIN;base.FACT_HELDOUT=FACT_HELDOUT
    base.FACT_PARSER_TRAIN=FACT_PARSER_TRAIN;base.QUERY_TRAIN=QUERY_TRAIN
    base.QUERY_HELDOUT=QUERY_HELDOUT;base.QUERY_PARSER_TRAIN=QUERY_PARSER_TRAIN
    base.utterance=utterance;base.make_vocab=make_vocab;base.make_examples=make_examples
    base.parse_exact=parse_exact;base.parse_neural_batch=parse_neural_batch;base.generate_episode=generate_episode

def summarize(out):
    res=out['results']; rows=[]
    for phase in ('seen_templates','heldout_templates'):
      for parser in ('neural','exact'):
       for memory in ('last_write','sparse_brn','score_online'):
        x=res[f'{phase}/{memory}/{parser}']
        rows.append(f"| {phase.replace('_',' ')} | {parser} | {memory} | {x['accuracy']['mean']:.3f} ± {x['accuracy']['sd']:.3f} | {x['parse_field_accuracy']['mean']:.3f} ± {x['parse_field_accuracy']['sd']:.3f} | {x['state_bytes_estimate']['mean']:.0f} | {x['end_to_end_seconds_per_episode']['mean']:.4f} |")
    report=ROOT/'experiments/milestone_08'/f"{out['config']['experiment_id']}_{out['timestamp']}.md"
    seedlist=out['config']['seeds']
    report.write_text(f'''# {out['config']['experiment_id']}

- Research question: does the trained text parser preserve BRN's relation-recall behavior when statements use everyday names and relation phrases?
- Hypothesis: BRN's confidence-weighted online posterior should be more robust than last-write under noisy observations and changing relationships, provided the parser extracts keys and values correctly.
- Date/time: {out['timestamp']}; seeds {seedlist}; CPU environment `{json.dumps(out['environment'])}`.
- Corpus: controlled short English statements about 12 people, 4 contexts, 3 relation types, and 48 relation-compatible values. This is generated controlled text, not open-domain prose.
- Parser: bidirectional GRU with four classification heads; trained on {out['config']['train_parser_examples']} utterances for {out['config']['parser_epochs']} epochs. Held-out evaluation uses unseen sentence templates with familiar vocabulary. Test memory receives parser predictions only; gold tuples are used solely for scoring.
- Each episode: {out['config']['updates_per_episode']} fact observations, 144 independent relation slots, revision probability {out['config']['revision_probability']}, and observation-noise rate shifting {out['config']['noise_rates']}; queries follow all updates.
- Conditions: learned parser + last-write, sparse BRN V0.11, and score-online BRN V0.8; exact parsing is an oracle ceiling, not a learned condition.

## Results (mean ± sample SD across five seeds)

| Templates | Parser | Memory | Query accuracy | Parser field accuracy | State bytes | End-to-end seconds/episode |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(rows)}

![BRN text-interface comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{out['config']['experiment_id']}_{out['timestamp']}.svg)

## Interpretation

This is an interface experiment: facts and questions are text, the parser is learned, and the memory receives predicted fields. It tests memory retrieval under text-mediated input; it does not test free-form text generation or a byte-level LM. Compare neural-parser rows for the actual pipeline; exact-parser rows isolate memory behavior from parser errors. Report held-out template results separately from seen templates.

## Failure and decision record

All five seeds and all rows are retained, including failed conditions. If parser field accuracy is below the predeclared 95% target, treat memory performance as parser-limited and improve the parser before changing the BRN. If parsing passes but BRN trails last-write, investigate rate adaptation and revision/noise mismatch. No result here will be described as an LLM result.

## Reproduction

- Config: `experiment_configs/m09_brn_text_relation_memory_v01.json`
- Runner: `scripts/run_m09_brn_text_relation_memory_v01.py`
- Raw: `results/raw/{out['config']['experiment_id']}_{out['timestamp']}.json`
''',encoding='utf-8')
    return report

def main():
    configure_base()
    cfg=json.loads((ROOT/'experiment_configs/m09_brn_text_relation_memory_v01.json').read_text(encoding='utf-8-sig'))
    SUBJECTS=cfg['subjects_text']
    globals()['SUBJECTS'][:]=SUBJECTS
    globals()['CONTEXTS'][:]=cfg['contexts_text']
    globals()['RELATIONS'][:]=['favorite drink','home city','weekend hobby']
    globals()['VALUES'][:]=cfg['values_by_relation']
    # Scope the inherited runner's config and outputs to this version.
    out=base.run(cfg);stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    out['config']=cfg;out['timestamp']=stamp
    out['environment'].update({'python':sys.version,'framework':'PyTorch','controlled_text':'English relation templates','device':'CPU'})
    stem=f"{cfg['experiment_id']}_{stamp}"
    raw=ROOT/'results/raw'/f'{stem}.json';raw.parent.mkdir(parents=True,exist_ok=True);raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.parent.mkdir(parents=True,exist_ok=True);graph.write_text(base.svg_plot(out),encoding='utf-8')
    report=summarize(out)
    board=ROOT/'results/leaderboard/brn_text_interface.csv';board.parent.mkdir(parents=True,exist_ok=True)
    new=[]
    for key,x in out['results'].items():
        phase,mem,parser=key.split('/')
        new.append({'experiment':cfg['experiment_id'],'phase':phase,'parser':parser,'memory':mem,'accuracy_mean':x['accuracy']['mean'],'accuracy_sd':x['accuracy']['sd'],'parse_field_mean':x['parse_field_accuracy']['mean'],'parse_field_sd':x['parse_field_accuracy']['sd'],'state_bytes':x['state_bytes_estimate']['mean'],'end_to_end_s_episode':x['end_to_end_seconds_per_episode']['mean']})
    existed=[]
    if board.exists():
        with board.open(newline='',encoding='utf-8') as f:existed=list(csv.DictReader(f))
    fields=list(new[0]);
    with board.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([r for r in existed if r['experiment']!=cfg['experiment_id']]);w.writerows(new)
    print(json.dumps({'report':str(report),'raw':str(raw),'graph':str(graph),'leaderboard':str(board),'results':{k:{a:v['mean'] for a,v in x.items() if a in ('accuracy','parse_field_accuracy','state_bytes_estimate','end_to_end_seconds_per_episode')} for k,x in out['results'].items()}},indent=2))
if __name__=='__main__':main()
