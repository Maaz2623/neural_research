"""Full-budget, five-seed CNN-key pointer vs active-parameter-matched GRU."""
from __future__ import annotations
import importlib.util,json,platform,random,sys,time
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(n,f):
 s=importlib.util.spec_from_file_location(n,ROOT/'scripts'/f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
base=load('v14base','run_m10_document_speaker_memory_v01.py');EXP='M10-FULL-BUDGET-COPY-V14'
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
def eval_full_tail(model,kind,valid,cfg):
 data=torch.tensor(list(valid),dtype=torch.long);context=cfg['context_length'];stride=cfg['text_eval_stride'];examples=[]
 for start in range(0,len(data)-1,stride):
  end=min(len(data),start+stride);left=max(0,start-context);seq=data[left:end];x=seq[:-1]+1;y=seq[1:];positions=torch.arange(left+1,end);mask=(positions>=start)&(positions<end);examples.append((x,y,mask))
 losses=[];correct=total=0;batch=cfg['batch_size']
 with torch.no_grad():
  for i in range(0,len(examples),batch):
   group=examples[i:i+batch];w=max(len(z[0]) for z in group);x=torch.zeros((len(group),w),dtype=torch.long);y=torch.full((len(group),w),-100,dtype=torch.long)
   for j,(a,b,m) in enumerate(group):x[j,:len(a)]=a;y[j,:len(b)]=b;y[j,:len(m)][~m]=-100
   if kind=='active_gru':logits=model(x)
   else:logits,_=model(x)
   flat=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1),ignore_index=-100,reduction='sum');n=int((y!=-100).sum());losses.append(float(flat));correct+=int(((logits.argmax(-1)==y)&(y!=-100)).sum());total+=n
 return float(sum(losses)/max(total,1)),correct/max(total,1)
def gen_gru(model,prompt,cap):
 x=torch.tensor([list(prompt)],dtype=torch.long)+1;out=bytearray()
 with torch.no_grad():
  for _ in range(cap):
   logits=model(x[:,-128:]);v=int(logits[0,-1].argmax());out.append(v)
   if v==10:break
   x=torch.cat((x,torch.tensor([[v+1]],dtype=torch.long)),1)
 return bytes(out)
def evaluate_pointer(addr,dec,rows,keys,cand,cfg):
 idxmap={k:i for i,k in enumerate(keys)};exact=[];retr=[];nll=[];wrong=[];batch=cfg['batch_size'];addr.eval();dec.eval()
 with torch.no_grad():
  for i in range(0,len(rows),batch):
   group=rows[i:i+batch];q,qm=padq(group);scores=addr(q,qm);pred=scores.argmax(-1);weights=F.softmax(scores,-1);x,y,_,mask,_=base.pack(group,list(range(len(group))),False);lg,g=dec(x);cp,valid=make_copy(weights,cand,x.shape[1]);v=F.softmax(lg,-1);mix=(1-g)*v+g*cp;mix=torch.where(valid[:,:,None],mix,v);yy=y.masked_fill(~mask,-100);loss=F.nll_loss(torch.log(mix.clamp_min(1e-12)).reshape(-1,256),yy.reshape(-1),ignore_index=-100,reduction='none').reshape_as(y)
   for j,r in enumerate(group):
    pi=int(pred[j]);ret=float(keys[pi]==r['speaker']);retr.append(ret);payload=bytes(cand[pi][cand[pi]>=0].tolist());exact.append(float(payload==r['target']));wrongpi=(pi+1)%len(keys);wrongpayload=bytes(cand[wrongpi][cand[wrongpi]>=0].tolist());wrong.append(float(wrongpayload==r['target']));nll.append(float(loss[j][mask[j]].mean()))
 return {'retrieval_accuracy':float(np.mean(retr)),'exact_answer':float(np.mean(exact)),'answer_nll':float(np.mean(nll)),'wrong_memory_exact':float(np.mean(wrong)),'n':len(rows)}
def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_full_budget_copy_v14.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);path,raw,cut,_,_,memory,_,known,cold=base.read_data();keys=sorted(memory);ki={k:i for i,k in enumerate(keys)};payloads=[list(memory[k]) for k in keys];pw=max(map(len,payloads));cand=torch.full((len(keys),pw),-1,dtype=torch.long)
 for i,v in enumerate(payloads):cand[i,:len(v)]=torch.tensor(v)
 trainrows=base.make_rows(memory,keys,base.TRAIN_Q);testrows=base.make_rows(memory,known,cfg['test_question_templates']);records=[]
 for seed in cfg['seeds']:
  for route in ('active_gru','cnn_pointer'):
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed+60000);peak=psutil.Process().memory_info().rss;t0=time.perf_counter();corpus=torch.tensor(list(raw[:cut]),dtype=torch.long)
   if route=='active_gru':model=base.ByteGRU(cfg['baseline_hidden_size']);addr=None;opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);params=sum(p.numel() for p in model.parameters())
   else:addr=CNN(cfg['address_hidden_size'],len(keys));model=Decoder(cfg['hidden_size']);opt=torch.optim.AdamW(list(addr.parameters())+list(model.parameters()),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);params=sum(p.numel() for p in addr.parameters())+sum(p.numel() for p in model.parameters())
   for step in range(cfg['steps']):
    ix=torch.randint(0,len(trainrows),(cfg['batch_size'],),generator=rng);rows=[trainrows[int(z)] for z in ix];x,y,_,mask,_=base.pack(trainrows,ix,False);opt.zero_grad(set_to_none=True);yy=y.masked_fill(~mask,-100)
    if route=='cnn_pointer':
     q,qm=padq(rows);scores=addr(q,qm);w=F.softmax(scores,-1);lg,g=model(x);cp,valid=make_copy(w,cand,x.shape[1]);v=F.softmax(lg,-1);mix=(1-g)*v+g*cp;mix=torch.where(valid[:,:,None],mix,v);ans=F.nll_loss(torch.log(mix.clamp_min(1e-12)).reshape(-1,256),yy.reshape(-1),ignore_index=-100);labels=torch.tensor([ki[r['speaker']] for r in rows]);retr=F.cross_entropy(scores,labels);loss=ans+retr
    else:
     lg=model(x);loss=F.cross_entropy(lg.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
    loss.backward();pars=list(model.parameters())+(list(addr.parameters()) if addr is not None else []);nn.utils.clip_grad_norm_(pars,cfg['gradient_clip_norm']);opt.step();xb,yb=base.text_batch(corpus,cfg,rng);opt.zero_grad(set_to_none=True)
    if route=='active_gru':lg=model(xb)
    else:lg,_=model(xb)
    textloss=F.cross_entropy(lg.reshape(-1,256),yb.reshape(-1));textloss.backward();nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip_norm']);opt.step()
    if step%50==0:peak=max(peak,psutil.Process().memory_info().rss)
   trainsec=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);tn,ta=eval_full_tail(model,route,raw[cut:],cfg)
   if route=='cnn_pointer':qa=evaluate_pointer(addr,model,testrows,keys,cand,cfg);exact_time=None
   else:
    # Evaluate every held-out prompt; autoregressive byte generation uses the unchanged 240-byte cap.
    tqa=time.perf_counter();ok=[]
    for row in testrows:ok.append(float(gen_gru(model,row['prompt'],cfg['generation_max_bytes'])==row['target']))
    exact_time=time.perf_counter()-tqa;qa={'retrieval_accuracy':None,'exact_answer':float(np.mean(ok)),'answer_nll':None,'wrong_memory_exact':None,'n':len(testrows)}
   rec={'route':route,'seed':seed,'parameters':params,'training_seconds':trainsec,'peak_rss_bytes':peak,'heldout_byte_nll_full_tail':tn,'heldout_byte_accuracy_full_tail':ta,'qa':qa,'qa_generation_eval_seconds':exact_time};records.append(rec);print(json.dumps(rec),flush=True)
 stamp=time.strftime('%Y%m%d_%H%M%S');out={'experiment_id':EXP,'timestamp':stamp,'config':cfg,'dataset':{'path':str(path.relative_to(ROOT)),'bytes':len(raw),'train_bytes':cut,'test_bytes':len(raw)-cut,'split':'chronological 90/10'},'memory':{'candidate_keys':len(keys),'known_test_speakers':len(known),'cold_start_speakers':len(cold),'payload_bytes':sum(map(len,memory.values()))},'qa_rows':len(testrows),'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f'{EXP}_{stamp}.json';rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8')
 groups={k:[r for r in records if r['route']==k] for k in ('active_gru','cnn_pointer')};
 def ms(rr,k=None):
  a=[r[k] for r in rr] if k is not None else rr
  return f'{np.mean(a):.5f} ± {np.std(a,ddof=1):.5f}'
 deltas=[next(r['heldout_byte_nll_full_tail'] for r in groups['cnn_pointer'] if r['seed']==s)-next(r['heldout_byte_nll_full_tail'] for r in groups['active_gru'] if r['seed']==s) for s in cfg['seeds']]
 report=ROOT/'experiments/milestone_08'/f'{EXP}_{stamp}.md';report.write_text(f'''# {EXP}\n\nFive fresh paired seeds `{cfg['seeds']}`. Both routes receive 600 QA and 600 corpus next-byte optimizer updates, batch size 16. Candidate memory contains {len(keys)} training-only speaker keys; evaluation includes {len(known)} known speakers × 10 held-out query templates = {len(testrows)} prompts. Full chronological test-tail NLL scores each byte once using 128-byte context with stride 64. Byte-GRU baseline has {groups['active_gru'][0]['parameters']:,} parameters; CNN-pointer has {groups['cnn_pointer'][0]['parameters']:,}.\n\n| Route | Full-tail byte NLL | Full-tail byte accuracy | Exact source answer | Retrieval accuracy | Training sec | Peak RSS | Params |\n|---|---:|---:|---:|---:|---:|---:|---:|\n| Active 104-unit GRU | {ms(groups['active_gru'],'heldout_byte_nll_full_tail')} | {ms(groups['active_gru'],'heldout_byte_accuracy_full_tail')} | {ms([r['qa']['exact_answer'] for r in groups['active_gru']])} | n/a | {ms(groups['active_gru'],'training_seconds')} | {ms(groups['active_gru'],'peak_rss_bytes')} | {groups['active_gru'][0]['parameters']:,} |\n| CNN-selected copy | {ms(groups['cnn_pointer'],'heldout_byte_nll_full_tail')} | {ms(groups['cnn_pointer'],'heldout_byte_accuracy_full_tail')} | {ms([r['qa']['exact_answer'] for r in groups['cnn_pointer']])} | {ms([r['qa']['retrieval_accuracy'] for r in groups['cnn_pointer']])} | {ms(groups['cnn_pointer'],'training_seconds')} | {ms(groups['cnn_pointer'],'peak_rss_bytes')} | {groups['cnn_pointer'][0]['parameters']:,} |\n\nPaired full-tail NLL delta (pointer minus active GRU): **{np.mean(deltas):+.5f} ± {np.std(deltas,ddof=1):.5f}**; pointer lower on {sum(x<0 for x in deltas)}/5 seeds. Pointer wrong-memory exact rate: {ms([r['qa']['wrong_memory_exact'] for r in groups['cnn_pointer']])}. No-memory QA exact is autoregressive at the 240-byte cap; pointer QA uses top-1 candidate then copies its stored bytes. Report these as distinct mechanisms.\n\nThis remains a known-speaker retrieval task on one corpus; keys appear in question text and answers are verbatim memory payloads. It tests training-dose robustness and the language-loss/copy tradeoff, not open-ended prose quality or unseen-entity generalization.\n\nRaw: `{rp.relative_to(ROOT)}`\nRunner/config: `scripts/run_m10_full_budget_copy_v14.py`, `experiment_configs/m10_full_budget_copy_v14.json`\n''',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
