"""Learn span boundaries, then copy source bytes without a learned character decoder."""
from __future__ import annotations
import json, random, statistics, time
from datetime import datetime
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

ROOT=Path(__file__).resolve().parents[1];SEEDS=[73501,73507,73513,73519,73529]
LEFT=['amber','brisk','cedar','distant','eager','frosted'];RIGHT=['fox','harbor','orbit','willow','comet','meadow'];ALL=[f'{a}-{b}' for a in LEFT for b in RIGHT];TRAIN=set(ALL[::2]);TEST=set(ALL[1::2]);NKEYS=48
TEMPLATES=['record {key} stores value {value}.','for key {key}, registered item is {value}.','entry {key} :: payload [{value}].','fact {key} -> {value} <end>','key={key}; observation: \'{value}\'','under {key}, the value is <<{value}>>']
def enc(s):return torch.tensor([b+1 for b in s.encode()],dtype=torch.long)
def make(rng,k,v):
 t=TEMPLATES[rng.randrange(len(TEMPLATES))];s=t.format(key=f'unit {k:02d}',value=v);raw=s.encode();a=raw.index(v.encode());return s,a,a+len(v.encode())-1
def pad(xs):
 x=pad_sequence(xs,batch_first=True);return x,x!=0
class BoundaryNet(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(257,32,padding_idx=0);self.enc=nn.GRU(32,48,batch_first=True,bidirectional=True);self.start=nn.Linear(96,1);self.end=nn.Linear(96,1)
 def forward(self,x,mask):
  h,_=self.enc(self.emb(x));return self.start(h).squeeze(-1).masked_fill(~mask,-1e4),self.end(h).squeeze(-1).masked_fill(~mask,-1e4)
def train(seed):
 rng=random.Random(seed);torch.manual_seed(seed);rows=[]
 for _ in range(1200):
  k=rng.randrange(NKEYS);v=rng.choice(sorted(TRAIN));rows.append(make(rng,k,v))
 model=BoundaryNet();opt=torch.optim.AdamW(model.parameters(),lr=.0015);t0=time.perf_counter()
 for epoch in range(16):
  rng.shuffle(rows)
  for off in range(0,len(rows),64):
   bb=rows[off:off+64];x,mask=pad([enc(z[0]) for z in bb]);a=torch.tensor([z[1] for z in bb]);b=torch.tensor([z[2] for z in bb]);sl,el=model(x,mask);loss=nn.functional.cross_entropy(sl,a)+nn.functional.cross_entropy(el,b);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 return model,time.perf_counter()-t0
@torch.no_grad()
def extract(model,text):
 x=enc(text)[None,:];mask=x!=0;sl,el=model(x,mask);a=int(sl.argmax(-1)[0]);b=int(el.argmax(-1)[0]);raw=text.encode();return (a,b,raw[a:b+1]) if b>=a else (a,b,b'')
def eval_group(model,seed,values,n=48):
 rng=random.Random(seed+811);rows=[]
 for k in range(n):
  v=rng.choice(sorted(values));text,a,b=make(rng,k,v);pa,pb,out=extract(model,text);rows.append({'key':k,'target':v,'prediction':out.decode('utf-8','replace'),'start_ok':pa==a,'end_ok':pb==b,'exact':out==v.encode(),'text':text})
 return rows
def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1);runs=[]
 for seed in SEEDS:
  model,sec=train(seed);tr=eval_group(model,seed,TRAIN);te=eval_group(model,seed,TEST);runs.append({'seed':seed,'training_seconds':sec,'parameters':sum(p.numel() for p in model.parameters()),'training':tr,'test':te});print(f'completed seed {seed}',flush=True)
 def stats(group,key):
  vals=[statistics.mean([r[key] for r in run[group]]) for run in runs];return {'mean':statistics.mean(vals),'sd':statistics.stdev(vals),'per_seed':vals}
 summary={g:{k:stats(g,k) for k in ('start_ok','end_ok','exact')} for g in ('training','test')};stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');exp='M13-FACTORIZED-SPAN-COPY-V01R1-FRESH-SEEDS';stem=f'{exp}_{stamp}'
 raw={'experiment_id':exp,'timestamp':stamp,'seeds':SEEDS,'hypothesis':'If the span-boundary detector generalizes across unseen lexical combinations, deterministic contiguous copying will return them exactly without learning character generation.','protocol':{'train_combinations':sorted(TRAIN),'heldout_combinations':sorted(TEST),'templates':TEMPLATES,'training_examples_per_seed':1200,'epochs':16,'model':'byte embedding + bidirectional GRU + independent start/end pointer heads','output':'copy source bytes between predicted boundaries','entity_key':'oracle controlled; component-only screen'},'runs':runs,'summary':summary}
 rp=ROOT/'results/raw'/f'{stem}.json';rp.write_text(json.dumps(raw,indent=2),encoding='utf-8');report=ROOT/'experiments/milestone_08'/f'{stem}.md'
 report.write_text(f'''# {exp}

- Seeds: {SEEDS}; timestamp: {stamp}; CPU PyTorch {torch.__version__}.
- Question: can start/end boundary pointers locate unseen values inside familiar fact templates, allowing deterministic exact source copying?
- Training: 1,200 facts/seed, 16 epochs, 18 seen lexical combinations and six templates. Test: 18 unseen combinations in the same six templates. Entity key is oracle-controlled; this isolates value extraction only.
- The model predicts only start/end indices. The returned bytes are copied verbatim from the input span; no neural character generator is used.

## Results (seed-level means ± SD)

| Split | Start boundary | End boundary | Exact copied span |
|---|---:|---:|---:|
| Training | {summary['training']['start_ok']['mean']*100:.1f} ± {summary['training']['start_ok']['sd']*100:.1f}% | {summary['training']['end_ok']['mean']*100:.1f} ± {summary['training']['end_ok']['sd']*100:.1f}% | {summary['training']['exact']['mean']*100:.1f} ± {summary['training']['exact']['sd']*100:.1f}% |
| Unseen combinations | {summary['test']['start_ok']['mean']*100:.1f} ± {summary['test']['start_ok']['sd']*100:.1f}% | {summary['test']['end_ok']['mean']*100:.1f} ± {summary['test']['end_ok']['sd']*100:.1f}% | {summary['test']['exact']['mean']*100:.1f} ± {summary['test']['exact']['sd']*100:.1f}% |

Per-seed test exact: {[round(v*100,1) for v in summary['test']['exact']['per_seed']]}. The component is only useful if boundary accuracy transfers; exact copying itself cannot repair a wrong span.

## Limits and decision

This is a generated-template component screen with oracle key and no relational update, natural-language parser, or LM objective. Any gain is not an LLM milestone. Decide using the unseen-combination exact-span rate; preserve all examples for error analysis.

## Artifacts

Raw examples: `results/raw/{stem}.json`. Runner: `scripts/run_m13_factorized_span_copy_v01.py`.
''',encoding='utf-8');print(json.dumps({'report':str(report),'raw':str(rp),'summary':summary},indent=2))
if __name__=='__main__':main()

