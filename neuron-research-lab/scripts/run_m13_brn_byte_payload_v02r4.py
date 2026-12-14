"""Learned byte parser + raw-payload relational retrieval, controlled OOD screen."""
from __future__ import annotations
import json, random, statistics, time
from datetime import datetime
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[73201,73207,73213]
NKEYS=48
LEFT=['amber','brisk','cedar','distant','eager','frosted']
RIGHT=['fox','harbor','orbit','willow','comet','meadow']
ALL=[f'{a}-{b}' for a in LEFT for b in RIGHT]
TRAIN=set(ALL[::2]); TEST=set(ALL[1::2])
FACT_TRAIN=['record {key} stores value {value}.','for key {key}, registered item is {value}.','entry {key} :: payload [{value}].','fact {key} -> {value} <end>','key={key}; observation: \'{value}\'','under {key}, the value is <<{value}>>']
FACT_TEST=['item for {key} now reads :: {value} ::']
QUERY_TRAIN=['retrieve the value for key {key}.','what item is stored under key {key}?']
QUERY_TEST=['lookup request: return the registered item linked to {key}.']
MAXLEN=128

def enc(s): return torch.tensor([b+1 for b in s.encode('utf-8')],dtype=torch.long)
def fact(rng,k,v,held=False):
 t=(FACT_TEST if held else FACT_TRAIN)[rng.randrange(len(FACT_TEST if held else FACT_TRAIN))]
 s=t.format(key=f'unit {k:02d}',value=v);a=s.encode().index(v.encode());ka=s.encode().index(f'unit {k:02d}'.encode());return s,k,ka,ka+len(f'unit {k:02d}')-1,a,a+len(v.encode())-1
def query(rng,k,held=False):
 ts=QUERY_TEST if held else QUERY_TRAIN;s=ts[rng.randrange(len(ts))].format(key=f'unit {k:02d}');ka=s.encode().index(f'unit {k:02d}'.encode());return s,k,ka,ka+len(f'unit {k:02d}')-1

class Parser(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(257,32,padding_idx=0);self.rnn=nn.GRU(32,48,batch_first=True,bidirectional=True);self.key_start=nn.Linear(96,1);self.key_end=nn.Linear(96,1);self.value_tags=nn.Linear(96,3)
 def forward(self,x,mask):
  h,_=self.rnn(self.emb(x)); pooled=(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
  vt=self.value_tags(h)
  ks=self.key_start(h).squeeze(-1).masked_fill(~mask,-1e4);ke=self.key_end(h).squeeze(-1).masked_fill(~mask,-1e4)
  return ks,ke,vt

def batch(items):
 xs=pad_sequence([enc(x[0]) for x in items],batch_first=True);mask=xs!=0
 return xs,mask

def train_parser(seed):
 rng=random.Random(seed);torch.manual_seed(seed);items=[]
 combos=list(TRAIN)
 for _ in range(1000):
  k=rng.randrange(NKEYS);text,k,ka,kb,a,b=fact(rng,k,rng.choice(combos));items.append((text,k,ka,kb,a,b,True))
  qk=rng.randrange(NKEYS);text,qk,ka,kb=query(rng,qk);items.append((text,qk,ka,kb,-1,-1,False))
 rng.shuffle(items);model=Parser();opt=torch.optim.AdamW(model.parameters(),lr=.002)
 t0=time.perf_counter()
 for epoch in range(7):
  rng.shuffle(items)
  for off in range(0,len(items),64):
   bb=items[off:off+64];xs,mask=batch(bb);ks,ke,vlog=model(xs,mask)
   loss=nn.functional.cross_entropy(ks,torch.tensor([z[2] for z in bb]))+nn.functional.cross_entropy(ke,torch.tensor([z[3] for z in bb]));fact_ids=[i for i,z in enumerate(bb) if z[6]]
   if fact_ids:
    tags=torch.zeros(xs.shape,dtype=torch.long)
    for i in fact_ids:
     a,b=bb[i][4],bb[i][5];tags[i,a]=1
     if b>a:tags[i,a+1:b+1]=2
    losses=nn.functional.cross_entropy(vlog[fact_ids].transpose(1,2),tags[fact_ids],reduction='none')
    weights=torch.tensor([0.1,2.0,1.0])[tags[fact_ids]]*mask[fact_ids]
    loss=loss+(losses*weights).sum()/weights.sum().clamp_min(1.)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 return model,time.perf_counter()-t0

@torch.no_grad()
def predict(model,text,span=False):
 xs,mask=batch([(text,)]);ks,ke,vt=model(xs,mask);raw=text.encode();a=int(ks.argmax(-1)[0]);b=int(ke.argmax(-1)[0])
 try:key=int(raw[a:b+1].decode().split()[-1])
 except Exception:key=-1
 if not 0<=key<NKEYS:key=-1
 if not span:return key,None
 tags=vt.argmax(-1)[0].tolist();starts=[i for i,t in enumerate(tags) if t==1]
 if not starts:return key,b''
 a=starts[0];b=a
 while b+1<len(tags) and tags[b+1]==2:b+=1
 return key,raw[a:b+1]

def run(seed):
 rng=random.Random(seed+9001);model,train_s=train_parser(seed);memory={};write_ok=[];span_ok=[];key_ok=[]
 # Training documents use only seen combinations. Test facts use unseen recombinations and held-out wording.
 for k in range(NKEYS):
  v=rng.choice(sorted(TRAIN));text,_,ka,kb,a,b=fact(rng,k,v);pk,payload=predict(model,text,True);key_ok.append(pk==k);span_ok.append(payload==v.encode());memory[pk]=payload
 results=[]
 for k in range(NKEYS):
  target=rng.choice(sorted(TEST));text,_,ka,kb,a,b=fact(rng,k,target,True);pk,payload=predict(model,text,True);span_correct=payload==target.encode()
  # Causal order: parse and write the held-out fact before issuing its query.
  if pk>=0 and payload: memory[pk]=payload
  query_text,_,_,_=query(rng,k,True);qk,_=predict(model,query_text);out=memory.get(qk,b'')
  results.append({'seed':seed,'key':k,'target':target,'fact_key_ok':pk==k,'query_key_ok':qk==k,'span_exact':span_correct,'retrieval_exact':out==payload and bool(payload),'retrieved':out.decode('utf-8','replace'),'exact':out==target.encode(),'id_exact':False})
 return {'seed':seed,'parser_train_seconds':train_s,'train_fact_key_accuracy':statistics.mean(key_ok),'train_span_accuracy':statistics.mean(span_ok),'results':results,'parameters':sum(p.numel() for p in model.parameters())}

def ms(vals):return {'mean':statistics.mean(vals),'sd':statistics.stdev(vals) if len(vals)>1 else 0.,'per_seed':vals}
def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1);stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');runs=[run(s) for s in SEEDS]
 summaries={'training_fact_key_accuracy':ms([r['train_fact_key_accuracy'] for r in runs]),'training_span_accuracy':ms([r['train_span_accuracy'] for r in runs])}
 for metric in ('fact_key_ok','query_key_ok','span_exact','retrieval_exact','exact'):
  per=[]
  for r in runs: per.append(statistics.mean(x[metric] for x in r['results']))
  summaries[metric]=ms(per)
 raw={'experiment_id':'M13-BRN-BYTE-PAYLOAD-V02R4-BIO-TAGGER','timestamp':stamp,'seeds':SEEDS,'hypothesis':'A learned byte parser can extract unseen compositional value spans and relation keys so raw-payload memory transfers beyond a fixed ID lexicon.','protocol':{'keys':NKEYS,'seen_value_combinations':len(TRAIN),'heldout_combinations':len(TEST),'fact_templates_train':FACT_TRAIN,'fact_template_test':FACT_TEST,'query_templates_train':QUERY_TRAIN,'query_template_test':QUERY_TEST,'training_examples_per_seed':2000,'epochs':7,'parser':'byte embedding + bidirectional GRU; key classification and value span start/end heads','memory':'one raw UTF-8 payload per predicted key; no lexicon at evaluation','fixed_id_baseline':'0 by construction for unseen spellings; no learned ID-to-byte entry exists'},'runs':runs,'summary':summaries}
 stem=raw['experiment_id']+'_'+stamp;rp=ROOT/'results/raw'/f'{stem}.json';rp.write_text(json.dumps(raw,indent=2),encoding='utf-8')
 report=ROOT/'experiments/milestone_08'/f'{stem}.md'
 report.write_text(f'''# {raw['experiment_id']}\n\n- Date/time: {stamp}; seeds: {SEEDS}; CPU PyTorch {torch.__version__}.\n- Question: can a small learned byte parser recover entity keys and exact unseen value spans, allowing raw-byte relation memory to answer held-out queries without a value lexicon?\n- Training: {len(TRAIN)} seen lexical combinations; {len(TEST)} held-out recombinations; {NKEYS} keys; 2,000 fact/query examples per seed; 7 epochs; byte embedding + bidirectional GRU with key/value span start/end heads. Training uses six fact forms; test uses a distinct form built from familiar boundary markers.\n- Evaluation memory: one parsed UTF-8 payload per predicted key; query keys are predicted by the same parser. No categorical value lookup or target-side lexicon is used.\n- Limitation: generated templatic text only; this is a screening experiment, not general natural-language parsing or prose generation.\n\n## Results (seed-level rates, mean ± SD)\n\n| Measure | Mean ± SD | Per-seed |\n|---|---:|---|\n| Training fact key accuracy | {summaries['training_fact_key_accuracy']['mean']*100:.1f} ± {summaries['training_fact_key_accuracy']['sd']*100:.1f}% | {[round(x*100,1) for x in summaries['training_fact_key_accuracy']['per_seed']]} |\n| Training span accuracy | {summaries['training_span_accuracy']['mean']*100:.1f} ± {summaries['training_span_accuracy']['sd']*100:.1f}% | {[round(x*100,1) for x in summaries['training_span_accuracy']['per_seed']]} |\n| Fact entity-key accuracy | {summaries['fact_key_ok']['mean']*100:.1f} ± {summaries['fact_key_ok']['sd']*100:.1f}% | {[round(x*100,1) for x in summaries['fact_key_ok']['per_seed']]} |\n| Query entity-key accuracy | {summaries['query_key_ok']['mean']*100:.1f} ± {summaries['query_key_ok']['sd']*100:.1f}% | {[round(x*100,1) for x in summaries['query_key_ok']['per_seed']]} |\n| Exact unseen span extraction | {summaries['span_exact']['mean']*100:.1f} ± {summaries['span_exact']['sd']*100:.1f}% | {[round(x*100,1) for x in summaries['span_exact']['per_seed']]} |\n| End-to-end exact answer | {summaries['exact']['mean']*100:.1f} ± {summaries['exact']['sd']*100:.1f}% | {[round(x*100,1) for x in summaries['exact']['per_seed']]} |\n\n## Decision\n\nThis is a targeted test of boundary-form augmentation. If training-span accuracy is low, optimization is insufficient; if train is high but held-out span is low, boundary compositionality failed. A failure does not justify adding a larger decoder. No general LM or BRN superiority claim follows.\n\n## Artifacts\n\nRaw per-seed/query results: `results/raw/{stem}.json`. Runner: `scripts/run_m13_brn_byte_payload_v02r2.py`.\n''',encoding='utf-8')
 print(json.dumps({'report':str(report),'raw':str(rp),'summary':summaries},indent=2))
if __name__=='__main__':main()




