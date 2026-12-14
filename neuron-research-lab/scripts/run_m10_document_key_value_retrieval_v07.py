"""M10 learned source candidate selection and copy V06. Three-seed screen."""
from __future__ import annotations
import csv,importlib.util,json,platform,random,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(n,f):
 s=importlib.util.spec_from_file_location(n,ROOT/'scripts'/f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
base=load('membase_v06','run_m10_document_speaker_memory_v01.py');ptr=load('ptrbase_v06','run_m10_document_pointer_generation_v02.py')
EXP='M10-DOCUMENT-KEY-VALUE-RETRIEVAL-V07'
class Selector(nn.Module):
 def __init__(self,h):
  super().__init__();self.emb=nn.Embedding(257,h,padding_idx=0);self.q=nn.Linear(h,h,bias=False);self.k=nn.Linear(h,h,bias=False);self.rnn=nn.GRU(h,h,batch_first=True);self.head=nn.Linear(h,256);self.gate=nn.Linear(h,1)
 def retrieve(self,prompt,cand):
  q=self.q(self.emb(prompt).mean(1));ct=torch.where(cand>=0,cand+1,torch.zeros_like(cand));mask=(cand>=0).unsqueeze(-1);kraw=self.emb(ct);k=(kraw*mask).sum(1)/mask.sum(1).clamp_min(1);k=self.k(k);return q@k.T/(q.shape[-1]**.5)
 def forward(self,x,prompt,keybytes,candbytes,candids=None):
  h,_=self.rnn(self.emb(x));vocab=F.softmax(self.head(h),-1)
  scores=self.retrieve(prompt,keybytes);weights=F.softmax(scores,-1)
  # candidate payload bytes are raw 0..255; pad=-1
  B,T=x.shape;copy=torch.zeros((B,T,256),device=x.device)
  for ci in range(candbytes.shape[0]):
   row=candbytes[ci]
   if row.numel()<T:row=F.pad(row,(0,T-row.numel()),value=-1)
   row=row[:T];ids=row.clamp_min(0).view(1,T,1).expand(B,T,1)
   valid=(row>=0).view(1,T,1)
   src=(weights[:,ci].view(B,1,1)*valid).expand(B,T,1)
   copy.scatter_add_(2,ids,src)
  gate=torch.sigmoid(self.gate(h));mix=(1-gate)*vocab+gate*copy
  return mix.clamp_min(1e-12),scores

def payload_tensor(memory):
 keys=sorted(memory);vals=[list(memory[k]) for k in keys];w=max(map(len,vals));a=torch.full((len(vals),w),-1,dtype=torch.long)
 for i,v in enumerate(vals):a[i,:len(v)]=torch.tensor(v)
 return keys,a

def train(route,cfg,seed,rows,train_bytes,valid_bytes,evalrows,candkeys,keybytes,candbytes):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=Selector(cfg['hidden_size']);opt=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);rng=torch.Generator().manual_seed(seed+9000);corpus=torch.tensor(list(train_bytes),dtype=torch.long);t0=time.perf_counter();peak=psutil.Process().memory_info().rss
 keyidx={k:i for i,k in enumerate(candkeys)}
 for step in range(cfg['steps']):
  ix=torch.randint(0,len(rows),(cfg['batch_size'],),generator=rng);chosen=[rows[int(i)] for i in ix];x,y,_,mask,_=base.pack(rows,ix,use_hint=False);prompts=torch.zeros((len(chosen),max(len(r['prompt']) for r in chosen)),dtype=torch.long)
  for j,r in enumerate(chosen):prompts[j,:len(r['prompt'])]=torch.tensor(list(r['prompt']),dtype=torch.long)+1
  yy=y.masked_fill(~mask,-100);opt.zero_grad(set_to_none=True)
  if route=='learned_selector':
   mix,scores=m(x,prompts,keybytes,candbytes);ans=F.nll_loss(torch.log(mix.reshape(-1,256)),yy.reshape(-1),ignore_index=-100);labels=torch.tensor([keyidx[r['speaker']] for r in chosen]);retr=F.cross_entropy(scores,labels);loss=ans+cfg['retrieval_auxiliary_weight']*retr
  else:
   h,_=m.rnn(m.emb(x));log=F.log_softmax(m.head(h),-1);loss=F.nll_loss(log.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
  loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
  xb,yb=base.text_batch(corpus,cfg,rng);opt.zero_grad(set_to_none=True);h,_=m.rnn(m.emb(xb));lt=F.cross_entropy(m.head(h).reshape(-1,256),yb.reshape(-1));lt.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
  if step%30==0:peak=max(peak,psutil.Process().memory_info().rss)
 trainsec=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);m.eval();g=torch.Generator().manual_seed(seed+900000);vd=torch.tensor(list(valid_bytes),dtype=torch.long);tl=[];correct=total=0
 with torch.no_grad():
  for _ in range(cfg['text_eval_batches']):
   xb,yb=base.text_batch(vd,cfg,g);hh,_=m.rnn(m.emb(xb));lg=m.head(hh);tl.append(float(F.cross_entropy(lg.reshape(-1,256),yb.reshape(-1))));pr=lg.argmax(-1);correct+=int((pr==yb).sum());total+=yb.numel()
 tn=float(np.mean(tl));ta=correct/max(1,total);exact=[];retracc=[];ansnll=[]
 with torch.no_grad():
  for row in evalrows:
   prompt=torch.tensor([list(row['prompt'])],dtype=torch.long)+1;x,y,_,mask,_=base.pack([row],[0],False)
   mix,scores=m(x,prompt,keybytes,candbytes);truth=keyidx[row['speaker']];sel=int(scores.argmax(-1));retracc.append(float(sel==truth));payload=bytes(candbytes[sel][candbytes[sel]>=0].tolist());exact.append(float(payload==row['target']));yy=y[mask];selected=mix[0][mask[0]].gather(1,yy.unsqueeze(1)).squeeze(1);ansnll.append(float(-torch.log(selected.clamp_min(1e-12)).mean()))
  # Wrong-memory diagnostic: cyclically permute candidate payloads while keeping query/candidate representations fixed is not appropriate;
  # instead shuffle encoded candidate rows before ranking and apply same permutation to payload table.
  perm=torch.roll(torch.arange(len(candkeys)),1);wrongbytes=candbytes[perm];wrong=[]
  for row in evalrows:
   prompt=torch.tensor([list(row['prompt'])],dtype=torch.long)+1;scores=m.retrieve(prompt,keybytes);sel=int(scores.argmax(-1));payload=bytes(wrongbytes[sel][wrongbytes[sel]>=0].tolist());wrong.append(float(payload==row['target']))
 return {'route':route,'seed':seed,'parameters':sum(p.numel() for p in m.parameters()),'training_seconds':trainsec,'peak_rss_bytes':peak,'heldout_byte_nll':tn,'heldout_byte_accuracy':ta,'qa_exact':float(np.mean(exact)) if route=='learned_selector' else 0.,'retrieval_accuracy':float(np.mean(retracc)) if route=='learned_selector' else 0.,'wrong_memory_exact':float(np.mean(wrong)) if route=='learned_selector' else 0.,'answer_nll':float(np.mean(ansnll)) if route=='learned_selector' else None}

def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_document_key_value_retrieval_v07.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);path,raw,cut,_,_,memory,counts,known,cold=base.read_data();keys,cands=payload_tensor(memory);keyraw=[list(k.encode("utf-8")) for k in keys];kw=max(map(len,keyraw));keybytes=torch.zeros((len(keys),kw),dtype=torch.long)
 for ki,kv in enumerate(keyraw):keybytes[ki,:len(kv)]=torch.tensor(kv)
 trainrows=base.make_rows(memory,sorted(memory),base.TRAIN_Q);testrows=base.make_rows(memory,known,base.TEST_Q);records=[]
 for seed in cfg['seeds']:
  for route in ('no_memory','learned_selector'):
   r=train(route,cfg,seed,trainrows,raw[:cut],raw[cut:],testrows,keys,keybytes,cands);records.append(r);print(json.dumps(r),flush=True)
 stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':EXP,'timestamp':stamp,'config':cfg,'dataset':{'path':str(path.relative_to(ROOT)),'bytes':len(raw),'train_bytes':cut,'test_bytes':len(raw)-cut,'split':'chronological 90/10'},'memory':{'candidates':len(keys),'known_test_speakers':len(known),'cold_start_test_speakers':len(cold),'payload_bytes':sum(map(len,memory.values()))},'qa_rows':len(testrows),'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f'{EXP}_{stamp}.json';rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8');
 # report paired summary
 report=ROOT/'experiments/milestone_08'/f'{EXP}_{stamp}.md';
 routes={n:[r for r in records if r['route']==n] for n in ('no_memory','learned_selector')};lines=[f'# {EXP}','',f"Three-seed screen; candidates are 13 training-only speaker-key / last-utterance value pairs. Query speaker labels are embedded as keys; test wording is held out. Chronological Tiny Shakespeare 90/10. Identical 64-unit architecture ({records[0]['parameters']:,} parameters), optimizer, 180 QA+text steps. Key/value selector trained by token mixture NLL plus 0.2 retrieval cross-entropy.",'','## Results (mean ± sample SD)','', '| Route | heldout byte NLL | byte accuracy | exact answer | training sec | peak RSS |','|---|---:|---:|---:|---:|---:|']
 for n,rr in routes.items():
  def ms(k):a=[r[k] for r in rr];return f'{np.mean(a):.5f} ± {np.std(a,ddof=1):.5f}'
  lines.append(f"| {n} | {ms('heldout_byte_nll')} | {ms('heldout_byte_accuracy')} | {ms('qa_exact')} | {ms('training_seconds')} | {ms('peak_rss_bytes')} |")
 sel=routes['learned_selector'];
 for k in ('retrieval_accuracy','wrong_memory_exact','answer_nll'):a=[r[k] for r in sel];lines.append(f"\n- {k}: {np.mean(a):.5f} ± {np.std(a,ddof=1):.5f}")
 delta=[a['heldout_byte_nll']-b['heldout_byte_nll'] for a,b in zip(routes['learned_selector'],routes['no_memory'])];lines+=['',f'- Paired NLL change (selector minus no memory): {np.mean(delta):+.5f} ± {np.std(delta,ddof=1):.5f} nats/byte.','- Wrong-memory control cyclically rotates candidate payload association; no extra training.','- Limitation: only 13 supplied speaker keys; candidate pool consists of their single stored utterances. This is a retrieval/copy diagnostic, not open-ended language generation.','- Decision/next: if retrieval fails, test a stronger query/candidate encoder or stop this interface; if it succeeds, replicate on held-out documents and assess NLL/generalization before credit.','',f'Raw: `{rp.relative_to(ROOT)}`','Runner/config: `scripts/run_m10_document_key_value_retrieval_v07.py`, `experiment_configs/m10_document_key_value_retrieval_v07.json`'];report.write_text('\n'.join(lines)+'\n',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
