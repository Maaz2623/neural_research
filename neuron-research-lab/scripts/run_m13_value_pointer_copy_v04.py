"""Screen a monotonic neural copy pointer for raw value extraction."""
from __future__ import annotations
import json, random, statistics, time
from datetime import datetime
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

ROOT=Path(__file__).resolve().parents[1];SEEDS=[73301,73307,73313]
LEFT=['amber','brisk','cedar','distant','eager','frosted'];RIGHT=['fox','harbor','orbit','willow','comet','meadow'];ALL=[f'{a}-{b}' for a in LEFT for b in RIGHT];TRAIN=set(ALL[::2]);TEST=set(ALL[1::2])
TRAIN_T=['record {key} stores value {value}.','for key {key}, registered item is {value}.','entry {key} :: payload [{value}].','fact {key} -> {value} <end>','key={key}; observation: \'{value}\'','under {key}, the value is <<{value}>>'];TEST_T=['item for {key} now reads :: {value} ::'];NKEYS=48
def enc(s):return torch.tensor([b+1 for b in s.encode()],dtype=torch.long)
def make(rng,k,v,held=False):
 t=(TEST_T if held else TRAIN_T)[rng.randrange(len(TEST_T if held else TRAIN_T))];s=t.format(key=f'unit {k:02d}',value=v);raw=s.encode();a=raw.index(v.encode());return s,a,a+len(v.encode())
def pad(xs):
 x=pad_sequence(xs,batch_first=True);return x,x!=0
class CopyPointer(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(257,32,padding_idx=0);self.enc=nn.GRU(32,48,batch_first=True,bidirectional=True);self.init=nn.Linear(96,64);self.cell=nn.GRUCell(32,64);self.key=nn.Linear(96,64,bias=False);self.q=nn.Linear(64,64,bias=False);self.stop=nn.Linear(64,1)
 def encode_source(self,x,mask):
  h,_=self.enc(self.emb(x));state=self.init((h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1));return h,state
 def step(self,h,mask,state,prev):
  state=self.cell(self.emb(prev),state);scores=torch.einsum('bh,blh->bl',self.q(state),self.key(h))/8.;scores=scores.masked_fill(~mask,-1e4);return torch.cat([scores,self.stop(state)],dim=1),state
def train(seed):
 rng=random.Random(seed);torch.manual_seed(seed);rows=[]
 for _ in range(1200):
  k=rng.randrange(NKEYS);v=rng.choice(sorted(TRAIN));s,a,b=make(rng,k,v);rows.append((s,v,a,b))
 model=CopyPointer();opt=torch.optim.AdamW(model.parameters(),lr=.0015);t0=time.perf_counter()
 for epoch in range(16):
  rng.shuffle(rows)
  for off in range(0,len(rows),32):
   bb=rows[off:off+32];x,mask=pad([enc(z[0]) for z in bb]);h,state=model.encode_source(x,mask);lengths=torch.tensor([len(z[1].encode()) for z in bb]);starts=torch.tensor([z[2] for z in bb]);encoded=[z[1].encode() for z in bb];prev=torch.zeros(len(bb),dtype=torch.long);losses=[]
   for j in range(int(lengths.max())+1):
    scores,state=model.step(h,mask,state,prev);active=j<=lengths;target=torch.where(j<lengths,starts+j,torch.full_like(starts,x.shape[1]));per=nn.functional.cross_entropy(scores,target,reduction='none');losses.append((per*active).sum()/active.sum().clamp_min(1));prev=torch.tensor([b[j]+1 if j<len(b) else b[-1]+1 for b in encoded])
   loss=torch.stack(losses).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
 return model,time.perf_counter()-t0
@torch.no_grad()
def copy_value(model,text,max_bytes=32):
 x=enc(text)[None,:];mask=x!=0;raw=text.encode();prev=torch.tensor([0]);out=bytearray();last=-1;h,state=model.encode_source(x,mask)
 for _ in range(max_bytes+1):
  scores,state=model.step(h,mask,state,prev)
  scores=scores[0];scores[:max(0,last+1)]=-1e4;idx=int(scores.argmax())
  if idx>=x.shape[1]:break
  out.append(raw[idx]);last=idx;prev=torch.tensor([raw[idx]+1])
 return bytes(out)
def run(seed):
 rng=random.Random(seed+100);model,sec=train(seed);spans=[];train_spans=[];examples=[]
 for k in range(NKEYS):
  v=rng.choice(sorted(TRAIN));text,a,b=make(rng,k,v);train_spans.append(copy_value(model,text)==v.encode())
 for k in range(NKEYS):
  v=rng.choice(sorted(TEST));text,a,b=make(rng,k,v,False);pred=copy_value(model,text);ok=pred==v.encode();spans.append(ok)
  if len(examples)<8:examples.append({'input':text,'target':v,'prediction':pred.decode('utf-8','replace'),'exact':ok})
 return {'seed':seed,'training_seconds':sec,'training_span_accuracy':statistics.mean(train_spans),'span_accuracy':statistics.mean(spans),'examples':examples,'parameter_count':sum(p.numel() for p in model.parameters())}
def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1);runs=[run(s) for s in SEEDS];stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');xs=[r['span_accuracy'] for r in runs];mean=statistics.mean(xs);sd=statistics.stdev(xs);stem=f'M13-VALUE-POINTER-COPY-V04-LONGER-TRAINING_{stamp}';raw={'experiment_id':'M13-VALUE-POINTER-COPY-V04-LONGER-TRAINING','timestamp':stamp,'seeds':SEEDS,'hypothesis':'In-template evaluation separates lexical recombination from template-boundary transfer; training autoregressive exactness distinguishes learning failure from OOD failure.','protocol':{'train_values':sorted(TRAIN),'heldout_values':sorted(TEST),'training_templates':TRAIN_T,'evaluation_templates':'same six templates as training','training_examples':1200,'epochs':16,'evaluation':'exact copied UTF-8 value bytes; entity key is oracle-controlled to isolate the value-copy component'},'runs':runs,'summary':{'heldout_span_exact_mean':mean,'heldout_span_exact_sd':sd,'per_seed':xs,'training_span_exact_mean':statistics.mean(r['training_span_accuracy'] for r in runs),'training_span_exact_sd':statistics.stdev(r['training_span_accuracy'] for r in runs)}}
 rp=ROOT/'results/raw'/f'{stem}.json';rp.write_text(json.dumps(raw,indent=2));report=ROOT/'experiments/milestone_08'/f'{stem}.md';report.write_text(f"# M13 value pointer-copy V01\n\n- Seeds: {SEEDS}; dates: {stamp}; CPU PyTorch {torch.__version__}.\n- Hypothesis: a monotonic byte copy pointer with a learned stop decision can generalize extraction beyond independent span boundaries.\n- Training: 1,200 generated fact examples/seed, six fact forms, 18 seen lexical combinations; test: 18 unseen recombinations and one held-out template.\n- Key is oracle-controlled to isolate value extraction; no entity parser, relational memory, or LM decoder is tested. This is a component screen only.\n\n## Result\n\nHeld-out exact copied-span accuracy: **{mean*100:.1f}% ± {sd*100:.1f}%** across three seeds; per-seed {[round(v*100,1) for v in xs]}. Mean train duration {statistics.mean(r['training_seconds'] for r in runs):.1f}s/seed; {runs[0]['parameter_count']} parameters.\n\n## Decision\n\n{('The component passes the exploratory 50% screen; it still needs integration with learned key parsing and memory.' if mean>=.5 else 'The component fails the exploratory 50% screen; do not integrate into the full memory pipeline yet.') } This synthetic grammar does not establish open-domain parsing or language generation. The test key is supplied so results isolate span copying.\n\n## Examples\n\n"+'\n'.join(f"- `{e['input']}` → target `{e['target']}`, output `{e['prediction']}`, exact={e['exact']}" for e in runs[0]['examples'])+f"\n\nRaw results: `results/raw/{stem}.json`; runner: `scripts/run_m13_value_pointer_copy_v01.py`.\n",encoding='utf-8');print(json.dumps({'report':str(report),'raw':str(rp),'mean':mean,'sd':sd,'per_seed':xs}))
if __name__=='__main__':main()




