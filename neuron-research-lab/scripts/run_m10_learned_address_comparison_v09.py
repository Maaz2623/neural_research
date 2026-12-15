"""Paired comparison of closed-set key classifier and cross-attention scorer."""
from __future__ import annotations
import importlib.util,json,platform,random,sys,time
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(n,f):
 s=importlib.util.spec_from_file_location(n,ROOT/'scripts'/f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
base=load('v09base','run_m10_document_speaker_memory_v01.py');v08=load('v09attn','run_m10_token_level_retrieval_v08.py');EXP='M10-LEARNED-ADDRESS-COMPARISON-V09'
class MeanClassifier(nn.Module):
 def __init__(self,h,n):
  super().__init__();self.emb=nn.Embedding(257,h,padding_idx=0);self.out=nn.Linear(h,n)
 def forward(self,x,mask):
  e=self.emb(x);pooled=(e*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1);return self.out(pooled)
def pad_prompts(rows):
 w=max(len(r['prompt']) for r in rows);x=torch.zeros((len(rows),w),dtype=torch.long);m=torch.zeros((len(rows),w),dtype=torch.bool)
 for i,r in enumerate(rows):x[i,:len(r['prompt'])]=torch.tensor(list(r['prompt']),dtype=torch.long)+1;m[i,:len(r['prompt'])]=True
 return x,m
def pad_keys(keys):
 seq=[list(k.encode()) for k in keys];w=max(map(len,seq));x=torch.zeros((len(seq),w),dtype=torch.long);m=torch.zeros((len(seq),w),dtype=torch.bool)
 for i,a in enumerate(seq):x[i,:len(a)]=torch.tensor(a)+1;m[i,:len(a)]=True
 return x,m
def evalrows(model,kind,rows,keys,keyx,keymask):
 vals=[]
 with torch.no_grad():
  for row in rows:
   q,qm=pad_prompts([row])
   if kind=='classifier':idx=int(model(q,qm).argmax(-1))
   else:idx=int(model(q,qm,keyx,keymask).argmax(-1))
   vals.append(float(keys[idx]==row['speaker']))
 return float(np.mean(vals))
def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_learned_address_comparison_v09.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);_,_,_,_,_,memory,_,known,cold=base.read_data();keys=sorted(memory);keyidx={k:i for i,k in enumerate(keys)};keyx,keymask=pad_keys(keys);tr=base.make_rows(memory,keys,base.TRAIN_Q);te=base.make_rows(memory,known,base.TEST_Q);records=[]
 for seed in cfg['seeds']:
  for kind in ('classifier','cross_attention'):
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=MeanClassifier(cfg['hidden_size'],len(keys)) if kind=='classifier' else v08.CrossRetriever(cfg['hidden_size']);opt=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);rng=torch.Generator().manual_seed(seed+30000);peak=psutil.Process().memory_info().rss;t0=time.perf_counter()
   for step in range(cfg['steps']):
    ix=torch.randint(0,len(tr),(cfg['batch_size'],),generator=rng);rows=[tr[int(i)] for i in ix];q,qm=pad_prompts(rows);labels=torch.tensor([keyidx[r['speaker']] for r in rows]);opt.zero_grad(set_to_none=True);scores=m(q,qm) if kind=='classifier' else m(q,qm,keyx,keymask);loss=F.cross_entropy(scores,labels);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),cfg['gradient_clip_norm']);opt.step()
    if step%100==0:peak=max(peak,psutil.Process().memory_info().rss)
   trainsec=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);m.eval();rec={'architecture':kind,'seed':seed,'parameters':sum(p.numel() for p in m.parameters()),'train_accuracy':evalrows(m,kind,tr,keys,keyx,keymask),'heldout_accuracy':evalrows(m,kind,te,keys,keyx,keymask),'training_seconds':trainsec,'peak_rss_bytes':peak,'chance_accuracy':1/len(keys)}
   if kind=='cross_attention':
    perm=torch.roll(torch.arange(len(keys)),1);rec['shuffled_key_accuracy']=evalrows(m,kind,te,keys,keyx[perm],keymask[perm])
   records.append(rec);print(json.dumps(rec),flush=True)
 stamp=time.strftime('%Y%m%d_%H%M%S');out={'experiment_id':EXP,'timestamp':stamp,'config':cfg,'memory':{'candidate_keys':len(keys),'known_test_speakers':len(known),'cold_start_speakers':len(cold),'test_rows':len(te)},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f'{EXP}_{stamp}.json';rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8');report=ROOT/'experiments/milestone_08'/f'{EXP}_{stamp}.md'
 groups={k:[r for r in records if r['architecture']==k] for k in ('classifier','cross_attention')}
 def ms(rr,k):a=[r[k] for r in rr];return f'{np.mean(a):.4f} ± {np.std(a,ddof=1):.4f}'
 lines=[f'# {EXP}','',f"Three paired fresh seeds; {len(keys)} closed-set memory keys; {len(te)} held-out prompts from {len(known)} identities; 600 matched optimizer updates and batch size 16. Chance is 1/{len(keys)} = {1/len(keys):.4f}. The classifier predicts one of the fixed keys; cross-attention scores each prompt against candidate key strings.",'','| Architecture | Train accuracy | Held-out accuracy | Train seconds | Peak RSS | Parameters |','|---|---:|---:|---:|---:|---:|']
 for k,rr in groups.items():lines.append(f"| {k} | {ms(rr,'train_accuracy')} | {ms(rr,'heldout_accuracy')} | {ms(rr,'training_seconds')} | {ms(rr,'peak_rss_bytes')} | {rr[0]['parameters']:,} |")
 lines.append(f"\nCross-attention shuffled-key control: {ms(groups['cross_attention'],'shuffled_key_accuracy')}. Lexical oracle ceiling: 26/26 (100%); deterministic, not learned. Classifier has no meaningful shuffled-key control because it directly predicts closed-set IDs, so it is not a dynamically extensible memory retriever.")
 lines+=['','Decision/next: '+('classifier is more stable; test key expansion and pointer integration after fresh replication.' if np.mean([r['heldout_accuracy'] for r in groups['classifier']])>np.mean([r['heldout_accuracy'] for r in groups['cross_attention']]) else 'no reliable lightweight advantage; inspect seed-level scores and query encoding before another language integration attempt.'),'',f'Raw: `{rp.relative_to(ROOT)}`','Runner/config: `scripts/run_m10_learned_address_comparison_v09.py`, `experiment_configs/m10_learned_address_comparison_v09.json`'];report.write_text('\n'.join(lines)+'\n',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
