"""Character CNN key classifier for variable natural-language query templates."""
from __future__ import annotations
import importlib.util,json,platform,random,sys,time
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(n,f):
 s=importlib.util.spec_from_file_location(n,ROOT/'scripts'/f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
base=load('v10base','run_m10_document_speaker_memory_v01.py')
class CharCNN(nn.Module):
 def __init__(self,h,n):
  super().__init__();self.emb=nn.Embedding(257,h,padding_idx=0);self.c3=nn.Conv1d(h,h*2,3,padding=1);self.c5=nn.Conv1d(h,h*2,5,padding=2);self.out=nn.Linear(h*4,n)
 def forward(self,x,mask):
  e=self.emb(x).transpose(1,2);a=F.gelu(self.c3(e));b=F.gelu(self.c5(e));m=mask[:,None,:];a=a.masked_fill(~m,-1e4).amax(-1);b=b.masked_fill(~m,-1e4).amax(-1);return self.out(torch.cat([a,b],-1))
def batch(rows):
 w=max(len(r['prompt']) for r in rows);x=torch.zeros((len(rows),w),dtype=torch.long);m=torch.zeros((len(rows),w),dtype=torch.bool)
 for i,r in enumerate(rows):x[i,:len(r['prompt'])]=torch.tensor(list(r['prompt']),dtype=torch.long)+1;m[i,:len(r['prompt'])]=True
 return x,m
def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_character_cnn_key_classifier_v10.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);_,_,_,_,_,memory,_,known,cold=base.read_data();keys=sorted(memory);ki={k:i for i,k in enumerate(keys)};tr=base.make_rows(memory,keys,base.TRAIN_Q);te=base.make_rows(memory,known,base.TEST_Q);records=[]
 for seed in cfg['seeds']:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=CharCNN(cfg['hidden_size'],len(keys));opt=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);rng=torch.Generator().manual_seed(seed+40000);peak=psutil.Process().memory_info().rss;t0=time.perf_counter()
  for step in range(cfg['steps']):
   ix=torch.randint(0,len(tr),(cfg['batch_size'],),generator=rng);rows=[tr[int(i)] for i in ix];x,mask=batch(rows);y=torch.tensor([ki[r['speaker']] for r in rows]);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x,mask),y);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),cfg['gradient_clip_norm']);opt.step()
   if step%100==0:peak=max(peak,psutil.Process().memory_info().rss)
  dur=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);m.eval()
  def acc(rows):
   vals=[]
   with torch.no_grad():
    for r in rows:
     x,mask=batch([r]);vals.append(float(keys[int(m(x,mask).argmax(-1))]==r['speaker']))
   return float(np.mean(vals))
  rec={'seed':seed,'train_accuracy':acc(tr),'heldout_accuracy':acc(te),'training_seconds':dur,'peak_rss_bytes':peak,'parameters':sum(p.numel() for p in m.parameters()),'chance_accuracy':1/len(keys)};records.append(rec);print(json.dumps(rec),flush=True)
 stamp=time.strftime('%Y%m%d_%H%M%S');out={'experiment_id':'M10-CHARACTER-CNN-KEY-CLASSIFIER-V10','timestamp':stamp,'config':cfg,'memory':{'candidate_keys':len(keys),'known_test_speakers':len(known),'cold_start_speakers':len(cold),'test_rows':len(te)},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f"{out['experiment_id']}_{stamp}.json";rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8');
 def stat(k):a=[r[k] for r in records];return f'{np.mean(a):.4f} ± {np.std(a,ddof=1):.4f}'
 report=ROOT/'experiments/milestone_08'/f"{out['experiment_id']}_{stamp}.md";report.write_text(f'''# M10-CHARACTER-CNN-KEY-CLASSIFIER-V10\n\nThree seeds; {len(keys)} closed-set speaker keys, 26 held-out prompts from {len(known)} known identities, 600 optimizer updates, four train and two held-out templates. Chance is 1/{len(keys)}={1/len(keys):.4f}; lexical exact-match oracle is 100% and not learned.\n\n| Train retrieval | Held-out retrieval | Seconds | Peak RSS | Parameters |\n|---:|---:|---:|---:|---:|\n| {stat('train_accuracy')} | {stat('heldout_accuracy')} | {stat('training_seconds')} | {stat('peak_rss_bytes')} | {records[0]['parameters']:,} |\n\nCompare to V09: mean-pool classifier 0% held-out at 1.74s/seed; cross-attention 21.8% ± 31.1% at 218.8s/seed and 33,249 parameters. This is a closed-set key classifier, not dynamic retrieval or language generation.\n\nDecision: {'promising; fresh replicate before copy integration.' if all(r['heldout_accuracy']>1/len(keys) for r in records) else 'fails stability gate; do not integrate copy decoder.'}\n\nRaw: `{rp.relative_to(ROOT)}`\n''',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
