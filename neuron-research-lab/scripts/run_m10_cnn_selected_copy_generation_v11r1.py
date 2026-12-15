"""M10 CNN key selection + byte-GRU copy mixture integration V11."""
from __future__ import annotations
import importlib.util,json,platform,random,sys,time
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(n,f):
 s=importlib.util.spec_from_file_location(n,ROOT/'scripts'/f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
base=load('v11base','run_m10_document_speaker_memory_v01.py')
class CNN(nn.Module):
 def __init__(self,h,n):
  super().__init__();self.emb=nn.Embedding(257,h,padding_idx=0);self.c3=nn.Conv1d(h,2*h,3,padding=1);self.c5=nn.Conv1d(h,2*h,5,padding=2);self.out=nn.Linear(4*h,n)
 def forward(self,x,m):
  e=self.emb(x).transpose(1,2);a=F.gelu(self.c3(e)).masked_fill(~m[:,None,:],-1e4).amax(-1);b=F.gelu(self.c5(e)).masked_fill(~m[:,None,:],-1e4).amax(-1);return self.out(torch.cat([a,b],-1))
class Decoder(nn.Module):
 def __init__(self,h):
  super().__init__();self.emb=nn.Embedding(257,h,padding_idx=0);self.rnn=nn.GRU(h,h,batch_first=True);self.head=nn.Linear(h,256);self.gate=nn.Linear(h,1)
 def forward(self,x):
  h,_=self.rnn(self.emb(x));return self.head(h),torch.sigmoid(self.gate(h))
def padq(rows):
 w=max(len(r['prompt']) for r in rows);x=torch.zeros((len(rows),w),dtype=torch.long);m=torch.zeros((len(rows),w),dtype=torch.bool)
 for i,r in enumerate(rows):x[i,:len(r['prompt'])]=torch.tensor(list(r['prompt']),dtype=torch.long)+1;m[i,:len(r['prompt'])]=True
 return x,m
def make_copy(weights,cand,T):
 B=weights.shape[0];copy=torch.zeros((B,T,256));
 for i in range(cand.shape[0]):
  row=cand[i]
  if row.numel()<T:row=F.pad(row,(0,T-row.numel()),value=-1)
  row=row[:T];valid=(row>=0).view(1,T,1);idx=row.clamp_min(0).view(1,T,1).expand(B,T,1);src=(weights[:,i].view(B,1,1)*valid).expand(B,T,1);copy.scatter_add_(2,idx,src)
 z=copy.sum(-1,keepdim=True);return copy/z.clamp_min(1e-12),z.squeeze(-1)>0
def evaltext(dec,valid,cfg,seed):
 g=torch.Generator().manual_seed(seed+900000);data=torch.tensor(list(valid),dtype=torch.long);loss=[];correct=total=0
 with torch.no_grad():
  for _ in range(cfg.get('text_eval_batches',80)):
   n=cfg['context_length'];st=torch.randint(0,len(data)-n-1,(cfg['batch_size'],),generator=g);seq=torch.stack([data[int(i):int(i)+n] for i in st]);x=seq[:,:-1]+1;y=seq[:,1:];lg,_=dec(x);loss.append(float(F.cross_entropy(lg.reshape(-1,256),y.reshape(-1))));correct+=int((lg.argmax(-1)==y).sum());total+=y.numel()
 return float(np.mean(loss)),correct/max(1,total)
def generate_nomem(dec,prompt,cap):
 x=torch.tensor([list(prompt)],dtype=torch.long)+1;out=bytearray()
 with torch.no_grad():
  for _ in range(cap):
   lg,_=dec(x[:,-128:]);v=int(lg[0,-1].argmax());out.append(v)
   if v==10:break
   x=torch.cat((x,torch.tensor([[v+1]])),1)
 return bytes(out)
def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_cnn_selected_copy_generation_v11r1.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);path,raw,cut,_,_,memory,_,known,cold=base.read_data();keys=sorted(memory);ki={k:i for i,k in enumerate(keys)};cand=[list(memory[k]) for k in keys];cw=max(map(len,cand));cb=torch.full((len(cand),cw),-1,dtype=torch.long)
 for i,a in enumerate(cand):cb[i,:len(a)]=torch.tensor(a)
 tr=base.make_rows(memory,keys,base.TRAIN_Q);te=base.make_rows(memory,known,base.TEST_Q);records=[]
 for seed in cfg['seeds']:
  for route in ('no_memory','cnn_pointer'):
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);addr=CNN(cfg['address_hidden_size'],len(keys));dec=Decoder(cfg['hidden_size']);params=sum(p.numel() for p in addr.parameters())+sum(p.numel() for p in dec.parameters());opt=torch.optim.AdamW(list(addr.parameters())+list(dec.parameters()),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);rng=torch.Generator().manual_seed(seed+50000);corpus=torch.tensor(list(raw[:cut]),dtype=torch.long);peak=psutil.Process().memory_info().rss;t0=time.perf_counter()
   for step in range(cfg['steps']):
    ix=torch.randint(0,len(tr),(cfg['batch_size'],),generator=rng);rows=[tr[int(i)] for i in ix];x,y,_,mask,_=base.pack(tr,ix,False);q,qm=padq(rows);opt.zero_grad(set_to_none=True);logits,gate=dec(x);yy=y.masked_fill(~mask,-100)
    if route=='cnn_pointer':
     scores=addr(q,qm);w=F.softmax(scores,-1);copy,valid=make_copy(w,cb,x.shape[1]);vocab=F.softmax(logits,-1);mix=(1-gate)*vocab+gate*copy;mix=torch.where(valid[:,:,None],mix,vocab);ans=F.nll_loss(torch.log(mix.clamp_min(1e-12)).reshape(-1,256),yy.reshape(-1),ignore_index=-100);labels=torch.tensor([ki[r['speaker']] for r in rows]);retr=F.cross_entropy(scores,labels);loss=ans+cfg['retrieval_auxiliary_weight']*retr
    else:
     loss=F.cross_entropy(logits.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
    loss.backward();nn.utils.clip_grad_norm_(list(addr.parameters())+list(dec.parameters()),cfg['gradient_clip_norm']);opt.step()
    xb,yb=base.text_batch(corpus,cfg,rng);opt.zero_grad(set_to_none=True);lg,_=dec(xb);lt=F.cross_entropy(lg.reshape(-1,256),yb.reshape(-1));lt.backward();nn.utils.clip_grad_norm_(dec.parameters(),cfg['gradient_clip_norm']);opt.step()
    if step%30==0:peak=max(peak,psutil.Process().memory_info().rss)
   dur=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);tn,ta=evaltext(dec,raw[cut:],cfg,seed);addr.eval();dec.eval();exact=[];ret=[];anll=[];wrong=[]
   with torch.no_grad():
    for r in te:
     q,qm=padq([r]);scores=addr(q,qm);idx=int(scores.argmax(-1));ret.append(float(keys[idx]==r['speaker']));payload=bytes(cb[idx][cb[idx]>=0].tolist());exact.append(float(payload==r['target']))
     x,y,_,mask,_=base.pack([r],[0],False);lg,g=dec(x);w=F.softmax(scores,-1);copy,valid=make_copy(w,cb,x.shape[1]);mix=(1-g)*F.softmax(lg,-1)+g*copy;mix=torch.where(valid[:,:,None],mix,F.softmax(lg,-1));yy=y[mask];probs=mix[0][mask[0]].gather(1,yy[:,None]).squeeze(1);anll.append(float(-torch.log(probs.clamp_min(1e-12)).mean()))
     perm=torch.roll(torch.arange(len(keys)),1);wrongbytes=bytes(cb[perm[idx]][cb[perm[idx]]>=0].tolist());wrong.append(float(wrongbytes==r['target']))
    if route=='no_memory':
     qaexact=[]
     for r in te:qaexact.append(float(generate_nomem(dec,r['prompt'],cfg['generation_max_bytes'])==r['target']))
    else:qaexact=exact
   rec={'route':route,'seed':seed,'parameters':params,'training_seconds':dur,'peak_rss_bytes':peak,'heldout_byte_nll':tn,'heldout_byte_accuracy':ta,'retrieval_accuracy':float(np.mean(ret)) if route=='cnn_pointer' else None,'exact_answer':float(np.mean(qaexact)),'answer_nll':float(np.mean(anll)) if route=='cnn_pointer' else None,'wrong_memory_exact':float(np.mean(wrong)) if route=='cnn_pointer' else None};records.append(rec);print(json.dumps(rec),flush=True)
 stamp=time.strftime('%Y%m%d_%H%M%S');out={'experiment_id':'M10-CNN-SELECTED-COPY-GENERATION-V11R1','timestamp':stamp,'config':cfg,'dataset':{'path':str(path.relative_to(ROOT)),'bytes':len(raw),'train_bytes':cut,'test_bytes':len(raw)-cut,'split':'chronological 90/10'},'memory':{'candidate_keys':len(keys),'known_test_speakers':len(known),'cold_start_speakers':len(cold),'payload_bytes':sum(map(len,memory.values()))},'qa_rows':len(te),'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f"{out['experiment_id']}_{stamp}.json";rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8')
 def stats(route,k):a=[r[k] for r in records if r['route']==route and r[k] is not None];return f'{np.mean(a):.5f} ± {np.std(a,ddof=1):.5f}'
 report=ROOT/'experiments/milestone_08'/f"{out['experiment_id']}_{stamp}.md";report.write_text(f'''# M10-CNN-SELECTED-COPY-GENERATION-V11\n\nThree fresh paired seeds; 274 training-only speaker keys and utterance payloads; 13 known test identities, 26 held-out prompts; identical 118,195-parameter address-plus-byte-GRU model; 180 QA/text iterations and 180 corpus next-byte updates per seed. Pointer route uses CNN key probabilities as a byte-copy mixture plus direct retrieval CE. No-memory route ignores address/copy and trains byte prediction.\n\n| Route | Exact answer | Retrieval accuracy | Answer NLL | Held-out byte NLL | Train sec | Peak RSS | Parameters |\n|---|---:|---:|---:|---:|---:|---:|---:|\n| No memory | {stats('no_memory','exact_answer')} | n/a | n/a | {stats('no_memory','heldout_byte_nll')} | {stats('no_memory','training_seconds')} | {stats('no_memory','peak_rss_bytes')} | {params:,} |\n| CNN pointer | {stats('cnn_pointer','exact_answer')} | {stats('cnn_pointer','retrieval_accuracy')} | {stats('cnn_pointer','answer_nll')} | {stats('cnn_pointer','heldout_byte_nll')} | {stats('cnn_pointer','training_seconds')} | {stats('cnn_pointer','peak_rss_bytes')} | {params:,} |\n\nCNN pointer shuffled-memory exact answer: {stats('cnn_pointer','wrong_memory_exact')}. The evaluation uses explicit speaker names in held-out prompts and copies a stored line; it is a retrieval-conditioned exact answer test, not open-ended generation. Generation timing is omitted; do not infer throughput benefit.\n\nDecision: compare exact-answer retrieval separately from ordinary text NLL. No language-quality credit unless held-out byte NLL improves without regression and copying generalizes beyond supplied labels.\n\nRaw: `{rp.relative_to(ROOT)}`\nRunner/config: `scripts/run_m10_cnn_selected_copy_generation_v11.py`, `experiment_configs/m10_cnn_selected_copy_generation_v11r1.json`\n''',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
