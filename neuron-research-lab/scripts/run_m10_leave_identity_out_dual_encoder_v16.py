"""V16: shared character-level dual encoder under V15 leave-identity-out protocol."""
from __future__ import annotations
import importlib.util,json,platform,random,re,sys,time
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def load(n,f):
 s=importlib.util.spec_from_file_location(n,ROOT/'scripts'/f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
base=load('v16base','run_m10_document_speaker_memory_v01.py');EXP='M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16'
class DualEncoder(nn.Module):
 def __init__(self,h):
  super().__init__();self.emb=nn.Embedding(257,h,padding_idx=0);self.enc=nn.GRU(h,h,batch_first=True,bidirectional=True);d=4*h;self.qproj=nn.Sequential(nn.Linear(d,2*h),nn.Tanh());self.kproj=nn.Sequential(nn.Linear(d,2*h),nn.Tanh());self.log_scale=nn.Parameter(torch.tensor(2.3025851))
 def encode(self,x,mask,proj):
  z,_=self.enc(self.emb(x));m=mask.unsqueeze(-1);mean=(z*m).sum(1)/m.sum(1).clamp_min(1);mx=z.masked_fill(~m,-1e4).amax(1);return F.normalize(proj(torch.cat([mean,mx],-1)),dim=-1)
 def forward(self,q,qm,k,km):
  qv=self.encode(q,qm,self.qproj);kv=self.encode(k,km,self.kproj);return qv@kv.T*self.log_scale.exp().clamp(1,50)
def batch(rows):
 w=max(len(r['prompt']) for r in rows);x=torch.zeros((len(rows),w),dtype=torch.long);m=torch.zeros((len(rows),w),dtype=torch.bool)
 for i,r in enumerate(rows):x[i,:len(r['prompt'])]=torch.tensor(list(r['prompt']),dtype=torch.long)+1;m[i,:len(r['prompt'])]=True
 return x,m
def keytensor(keys):
 seq=[list(k.encode('utf8')) for k in keys];w=max(map(len,seq));x=torch.zeros((len(seq),w),dtype=torch.long);m=torch.zeros((len(seq),w),dtype=torch.bool)
 for i,a in enumerate(seq):x[i,:len(a)]=torch.tensor(a)+1;m[i,:len(a)]=True
 return x,m
def lexical(rows,keys):
 pats=[(k,re.compile(r'(?<![\w])'+re.escape(k.casefold())+r'(?![\w])')) for k in keys];scores=[];amb=0
 for r in rows:
  q=r['prompt'].decode('utf8').casefold();hits=[(k,m.start(),m.end()) for k,p in pats for m in p.finditer(q)]
  if not hits:scores.append(0.);continue
  maxlen=max(len(k) for k,_,_ in hits);best=[h for h in hits if len(h[0])==maxlen]
  if len({k for k,_,_ in best})>1:amb+=1
  chosen=sorted(best,key=lambda h:(h[1],h[0]))[0][0];scores.append(float(chosen==r['speaker']))
 return float(np.mean(scores)),amb
def accuracy(model,rows,keys,kx,km,bs,shuffle=False):
 model.eval();ok=[]
 if shuffle:
  p=torch.roll(torch.arange(len(keys)),1);kx=kx[p];km=km[p]
 with torch.no_grad():
  for j in range(0,len(rows),bs):
   rr=rows[j:j+bs];q,qm=batch(rr);pr=model(q,qm,kx,km).argmax(-1).tolist();ok.extend(float(keys[i]==r['speaker']) for i,r in zip(pr,rr))
 return float(np.mean(ok))
def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_leave_identity_out_dual_encoder_v16.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);_,_,_,_,_,memory,_,_,_=base.read_data();keys=sorted(memory);rngs=np.random.RandomState(cfg['identity_split_seed']);p=np.arange(len(keys));rngs.shuffle(p);nh=round(len(keys)*cfg['heldout_identity_fraction']);hi=set(p[:nh].tolist());held=sorted(keys[i] for i in hi);train=sorted(set(keys)-set(held));ki={k:i for i,k in enumerate(keys)};kx,km=keytensor(keys);trainrows=base.make_rows(memory,train,base.TRAIN_Q);seen=base.make_rows(memory,train,cfg['test_question_templates']);unseen=base.make_rows(memory,held,cfg['test_question_templates']);alltest=seen+unseen;lex,amb=lexical(alltest,keys);records=[]
 for seed in cfg['seeds']:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=DualEncoder(cfg['hidden_size']);opt=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);gen=torch.Generator().manual_seed(seed+90000);peak=psutil.Process().memory_info().rss;t0=time.perf_counter()
  for step in range(cfg['steps']):
   ix=torch.randint(0,len(trainrows),(cfg['batch_size'],),generator=gen);rr=[trainrows[int(i)] for i in ix];q,qm=batch(rr);labels=torch.tensor([ki[r['speaker']] for r in rr]);opt.zero_grad(set_to_none=True);scores=m(q,qm,kx,km);loss=F.cross_entropy(scores,labels);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),cfg['gradient_clip_norm']);opt.step()
   if step%100==0:peak=max(peak,psutil.Process().memory_info().rss)
  sec=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);seenacc=accuracy(m,seen,keys,kx,km,cfg['batch_size']);unseenacc=accuracy(m,unseen,keys,kx,km,cfg['batch_size']);shuf=accuracy(m,unseen,keys,kx,km,cfg['batch_size'],True);tr=accuracy(m,trainrows,keys,kx,km,cfg['batch_size']);bytemplate=[]
  for ti in range(len(cfg['test_question_templates'])):
   sr=[r for r in seen if r['template']==ti];ur=[r for r in unseen if r['template']==ti];bytemplate.append({'template':ti,'seen_accuracy':accuracy(m,sr,keys,kx,km,cfg['batch_size']),'unseen_accuracy':accuracy(m,ur,keys,kx,km,cfg['batch_size'])})
  rec={'seed':seed,'dynamic_train_retrieval':tr,'dynamic_seen_heldout_templates':seenacc,'dynamic_unseen_identity_accuracy':unseenacc,'dynamic_unseen_shuffled_keys':shuf,'lexical_oracle_accuracy':lex,'lexical_ambiguous':amb,'by_template':bytemplate,'training_seconds':sec,'peak_rss_bytes':peak,'parameters':sum(x.numel() for x in m.parameters()),'n_train_identities':len(train),'n_heldout_identities':len(held),'n_seen_test_queries':len(seen),'n_heldout_test_queries':len(unseen),'candidate_keys':len(keys)};records.append(rec);print(json.dumps(rec),flush=True)
 stamp=time.strftime('%Y%m%d_%H%M%S');out={'experiment_id':EXP,'timestamp':stamp,'config':cfg,'data':{'candidate_keys':len(keys),'train_identities':len(train),'heldout_identities':len(held),'seen_query_rows':len(seen),'heldout_identity_query_rows':len(unseen),'lexical_oracle_accuracy':lex,'lexical_oracle_ambiguous':amb},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f'{EXP}_{stamp}.json';rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8')
 def ms(key):a=[r[key] for r in records];return f'{np.mean(a):.4f} ± {np.std(a,ddof=1):.4f}'
 lines=[f'# {EXP}','','V15 protocol retained exactly: 274 training-text candidate keys; fixed 219/55 identity split; five seeds; 600 updates; four train templates; ten held-out templates; all queries scored. CPU only.','', '| Measure | Mean ± sample SD |','|---|---:|',f"| Dual encoder, seen identities/new prompts | {ms('dynamic_seen_heldout_templates')} |",f"| Dual encoder, unseen identities | {ms('dynamic_unseen_identity_accuracy')} |",f"| Shuffled key, unseen identities | {ms('dynamic_unseen_shuffled_keys')} |",f"| Training retrieval | {ms('dynamic_train_retrieval')} |",f"| Training seconds | {ms('training_seconds')} |",f"| Exact lexical key oracle | {lex:.4%} |",f"| Lexical ambiguous queries | {amb} |",f"| Parameters | {records[0]['parameters']:,} |",'',f"Uniform candidate chance: {1/len(keys):.4%}. Per-seed records include per-template seen/unseen results. This tests key addressing only; it does not test copying or language loss.",'',f"Decision: {'weak unseen identity transfer above chance in all seeds; compare against V15 and consider a copy integration gate.' if all(r['dynamic_unseen_identity_accuracy']>1/len(keys) for r in records) else 'unseen identity generalization is not reliable; do not integrate copying.'}",'',f'Raw: `{rp.as_posix()}`','Runner/config: `scripts/run_m10_leave_identity_out_dual_encoder_v16.py`, `experiment_configs/m10_leave_identity_out_dual_encoder_v16.json`'];report=ROOT/'experiments/milestone_08'/f'{EXP}_{stamp}.md';report.write_text('\n'.join(lines)+'\n',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
