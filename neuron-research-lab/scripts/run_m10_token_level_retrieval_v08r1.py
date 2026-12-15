"""Token-level cross-attention candidate retrieval screen; no byte generator."""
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
base=load('v08base','run_m10_document_speaker_memory_v01.py');EXP='M10-TOKEN-LEVEL-RETRIEVAL-V08R1'
class CrossRetriever(nn.Module):
 def __init__(self,h):
  super().__init__();self.emb=nn.Embedding(257,h,padding_idx=0);self.enc=nn.GRU(h,h,batch_first=True,bidirectional=True);d=2*h;self.proj=nn.Linear(d,d,bias=False);self.scorer=nn.Sequential(nn.Linear(d*4,h),nn.Tanh(),nn.Linear(h,1))
 def forward(self,q,qmask,keys,keymask):
  qe,_=self.enc(self.emb(q));ke,_=self.enc(self.emb(keys));qe=self.proj(qe);# B,Q,D ; C,K,D
  sim=torch.einsum('bqd,ckd->bcqk',qe,ke)/(qe.shape[-1]**.5);sim=sim.masked_fill(~qmask[:,None,:,None],-1e4);att=F.softmax(sim,dim=2)
  aq=torch.einsum('bcqk,bqd->bckd',att,qe);kk=ke[None,:,:,:].expand(q.shape[0],-1,-1,-1);feat=torch.cat([aq,kk,(aq-kk).abs(),aq*kk],-1);tok=self.scorer(feat).squeeze(-1);tok=tok.masked_fill(~keymask[None,:,:],-1e4)
  return tok.max(-1).values

def pad_prompts(rows):
 w=max(len(r['prompt']) for r in rows);x=torch.zeros((len(rows),w),dtype=torch.long);mask=torch.zeros((len(rows),w),dtype=torch.bool)
 for i,r in enumerate(rows):x[i,:len(r['prompt'])]=torch.tensor(list(r['prompt']),dtype=torch.long)+1;mask[i,:len(r['prompt'])]=True
 return x,mask

def pad_keys(keys):
 seq=[list(k.encode('utf8')) for k in keys];w=max(map(len,seq));x=torch.zeros((len(seq),w),dtype=torch.long);mask=torch.zeros((len(seq),w),dtype=torch.bool)
 for i,a in enumerate(seq):x[i,:len(a)]=torch.tensor(a)+1;mask[i,:len(a)]=True
 return x,mask

def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_token_level_retrieval_v08r1.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);_,_,_,_,_,memory,_,known,cold=base.read_data();keys=sorted(memory);keyx,keymask=pad_keys(keys);keyidx={k:i for i,k in enumerate(keys)};trainrows=base.make_rows(memory,keys,base.TRAIN_Q);testrows=base.make_rows(memory,known,base.TEST_Q);records=[]
 for seed in cfg['seeds']:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=CrossRetriever(cfg['hidden_size']);opt=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);rng=torch.Generator().manual_seed(seed+20000);peak=psutil.Process().memory_info().rss;t0=time.perf_counter()
  for step in range(cfg['steps']):
   ix=torch.randint(0,len(trainrows),(cfg['batch_size'],),generator=rng);rows=[trainrows[int(i)] for i in ix];qx,qm=pad_prompts(rows);labels=torch.tensor([keyidx[r['speaker']] for r in rows]);opt.zero_grad(set_to_none=True);scores=m(qx,qm,keyx,keymask);loss=F.cross_entropy(scores,labels);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),cfg['gradient_clip_norm']);opt.step()
   if step%100==0:peak=max(peak,psutil.Process().memory_info().rss)
  trainsec=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);m.eval()
  def accuracy(rows,keysx,km):
   vals=[]
   with torch.no_grad():
    for row in rows:
     q,qm=pad_prompts([row]);pr=int(m(q,qm,keysx,km).argmax(-1));vals.append(float(keys[pr]==row['speaker']))
   return float(np.mean(vals))
  tr=accuracy(trainrows,keyx,keymask);te=accuracy(testrows,keyx,keymask)
  # Shuffled-key negative control: key content is permuted, while row target labels remain fixed.
  perm=torch.roll(torch.arange(len(keys)),1);shuf=accuracy(testrows,keyx[perm],keymask[perm])
  rec={'seed':seed,'train_retrieval_accuracy':tr,'heldout_retrieval_accuracy':te,'shuffled_key_accuracy':shuf,'chance_accuracy':1/len(keys),'training_seconds':trainsec,'peak_rss_bytes':peak,'parameters':sum(p.numel() for p in m.parameters())};records.append(rec);print(json.dumps(rec),flush=True)
 stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':EXP,'timestamp':stamp,'config':cfg,'memory':{'candidate_keys':len(keys),'known_test_speakers':len(known),'cold_start_test_speakers':len(cold),'payload_bytes':sum(map(len,memory.values()))},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f'{EXP}_{stamp}.json';rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8');report=ROOT/'experiments/milestone_08'/f'{EXP}_{stamp}.md';report.parent.mkdir(parents=True,exist_ok=True)
 def ms(k):a=[r[k] for r in records];return f'{np.mean(a):.4f} ± {np.std(a,ddof=1):.4f}'
 lines=[f'# {EXP}','',f"Question: Does token-level cross-attention replicate V08 retrieval performance on new seeds? Fresh-seed replication with three new seeds; {len(keys)} training-only speaker keys and paired last-utterance payloads; four train and two held-out query templates; {cfg['steps']} optimizer steps per seed. Retrieval is evaluated before copying.",'','## Results (mean ± sample SD)','', '| Train retrieval | Held-out retrieval | Shuffled-key control | Chance | Train seconds | Parameters |','|---:|---:|---:|---:|---:|---:|',f"| {ms('train_retrieval_accuracy')} | {ms('heldout_retrieval_accuracy')} | {ms('shuffled_key_accuracy')} | {1/len(keys):.4f} | {ms('training_seconds')} | {records[0]['parameters']:,} |",'',f"Held-out exact-key oracle: 1.0000. Cold-start speakers: {len(cold)}; no memory payload exists for them, so they are reported as coverage exclusions.",'- Evaluation uses supplied speaker labels in text questions and does not evaluate learned text extraction.','- Gate: held-out retrieval must exceed chance on all three seeds before reconnecting the pointer decoder.','- Decision: '+('gate passed; replicate retrieval before pointer integration and text-NLL controls.' if all(r['heldout_retrieval_accuracy']>1/len(keys) for r in records) else 'gate failed; do not reconnect pointer yet. Diagnose train-vs-held-out retrieval and address encoder.'),'',f'Raw: `{rp.relative_to(ROOT)}`',f'Runner/config: `scripts/run_m10_token_level_retrieval_v08.py`, `experiment_configs/m10_token_level_retrieval_v08r1.json`'];report.write_text('\n'.join(lines)+'\n',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
