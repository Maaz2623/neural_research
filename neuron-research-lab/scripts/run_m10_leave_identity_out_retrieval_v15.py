"""Leave-identity-out test of dynamic key retrieval vs closed-set classifier."""
from __future__ import annotations
import importlib.util,json,platform,random,re,sys,time
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(n,f):
 s=importlib.util.spec_from_file_location(n,ROOT/'scripts'/f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
base=load('v15base','run_m10_document_speaker_memory_v01.py');v08=load('v15attn','run_m10_token_level_retrieval_v08.py');EXP='M10-LEAVE-IDENTITY-OUT-RETRIEVAL-V15'
class ClosedCNN(nn.Module):
 def __init__(self,h,n):
  super().__init__();self.emb=nn.Embedding(257,h,padding_idx=0);self.c3=nn.Conv1d(h,2*h,3,padding=1);self.c5=nn.Conv1d(h,2*h,5,padding=2);self.out=nn.Linear(4*h,n)
 def forward(self,x,m):
  e=self.emb(x).transpose(1,2);a=F.gelu(self.c3(e)).masked_fill(~m[:,None,:],-1e4).amax(-1);b=F.gelu(self.c5(e)).masked_fill(~m[:,None,:],-1e4).amax(-1);return self.out(torch.cat([a,b],-1))
def batch(rows):
 w=max(len(r['prompt']) for r in rows);x=torch.zeros((len(rows),w),dtype=torch.long);m=torch.zeros((len(rows),w),dtype=torch.bool)
 for i,r in enumerate(rows):x[i,:len(r['prompt'])]=torch.tensor(list(r['prompt']),dtype=torch.long)+1;m[i,:len(r['prompt'])]=True
 return x,m
def keytensor(keys):
 seq=[list(k.encode()) for k in keys];w=max(map(len,seq));x=torch.zeros((len(seq),w),dtype=torch.long);m=torch.zeros((len(seq),w),dtype=torch.bool)
 for i,a in enumerate(seq):x[i,:len(a)]=torch.tensor(a)+1;m[i,:len(a)]=True
 return x,m
def acc_dynamic(model,rows,keys,kx,km,batchsize,shuffle_perm=None):
 vals=[];model.eval()
 if shuffle_perm is not None:kx=kx[shuffle_perm];km=km[shuffle_perm]
 with torch.no_grad():
  for j in range(0,len(rows),batchsize):
   group=rows[j:j+batchsize];q,qm=batch(group);scores=model(q,qm,kx,km);idx=scores.argmax(-1).tolist();vals.extend(float(keys[z]==r['speaker']) for z,r in zip(idx,group))
 return float(np.mean(vals))
def acc_closed(model,rows,classkeys,batchsize):
 vals=[];model.eval()
 with torch.no_grad():
  for j in range(0,len(rows),batchsize):
   group=rows[j:j+batchsize];q,qm=batch(group);pred=model(q,qm).argmax(-1).tolist();vals.extend(float(classkeys[z]==r['speaker']) for z,r in zip(pred,group))
 return float(np.mean(vals))
def lexical_oracle(rows,keys):
 pat=[(k,re.compile(r'(?<![\w])'+re.escape(k.casefold())+r'(?![\w])')) for k in sorted(keys,key=len,reverse=True)];ok=[];amb=0;miss=0
 for r in rows:
  q=r['prompt'].decode('utf8').casefold();m=[k for k,p in pat if p.search(q)]
  if not m:ok.append(0.);miss+=1;continue
  n=max(map(len,m));best=[k for k in m if len(k)==n]
  if len(best)>1:amb+=1
  ok.append(float(best[0]==r['speaker']))
 return float(np.mean(ok)),amb,miss
def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_leave_identity_out_retrieval_v15.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);_,raw,cut,_,_,memory,_,known,cold=base.read_data();keys=sorted(memory);rngsplit=np.random.RandomState(cfg['identity_split_seed']);permkeys=np.arange(len(keys));rngsplit.shuffle(permkeys);nheld=round(len(keys)*cfg['heldout_identity_fraction']);heldidx=set(permkeys[:nheld].tolist());heldkeys=sorted(keys[i] for i in heldidx);trainkeys=sorted(set(keys)-set(heldkeys));keyidx={k:i for i,k in enumerate(keys)};kx,km=keytensor(keys);seen_train=base.make_rows(memory,trainkeys,base.TRAIN_Q);templates=cfg['test_question_templates'];seen_test=base.make_rows(memory,trainkeys,templates);held_test=base.make_rows(memory,heldkeys,templates);all_test=seen_test+held_test;oracle=lexical_oracle(all_test,keys);records=[]
 for seed in cfg['seeds']:
  # Dynamic shared-token candidate matcher
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=v08.CrossRetriever(cfg['hidden_size']);opt=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);rg=torch.Generator().manual_seed(seed+70000);t0=time.perf_counter();peak=psutil.Process().memory_info().rss
  for step in range(cfg['steps']):
   ix=torch.randint(0,len(seen_train),(cfg['batch_size'],),generator=rg);rows=[seen_train[int(i)] for i in ix];q,qm=batch(rows);labels=torch.tensor([keyidx[r['speaker']] for r in rows]);opt.zero_grad(set_to_none=True);scores=m(q,qm,kx,km);loss=F.cross_entropy(scores,labels);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),cfg['gradient_clip_norm']);opt.step()
   if step%100==0:peak=max(peak,psutil.Process().memory_info().rss)
  dyntrain=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);dseen=acc_dynamic(m,seen_test,keys,kx,km,cfg['batch_size']);dheld=acc_dynamic(m,held_test,keys,kx,km,cfg['batch_size']);dshuf=acc_dynamic(m,held_test,keys,kx,km,cfg['batch_size'],torch.roll(torch.arange(len(keys)),1));dynparams=sum(p.numel() for p in m.parameters())
  # Closed-set CNN receives only train identities; unseen classes cannot be emitted by construction.
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);c=ClosedCNN(cfg['hidden_size'],len(trainkeys));optc=torch.optim.AdamW(c.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);rgc=torch.Generator().manual_seed(seed+80000);tridx={k:i for i,k in enumerate(trainkeys)};ct0=time.perf_counter();cpeak=psutil.Process().memory_info().rss
  for step in range(cfg['steps']):
   ix=torch.randint(0,len(seen_train),(cfg['batch_size'],),generator=rgc);rows=[seen_train[int(i)] for i in ix];q,qm=batch(rows);labels=torch.tensor([tridx[r['speaker']] for r in rows]);optc.zero_grad(set_to_none=True);loss=F.cross_entropy(c(q,qm),labels);loss.backward();nn.utils.clip_grad_norm_(c.parameters(),cfg['gradient_clip_norm']);optc.step()
   if step%100==0:cpeak=max(cpeak,psutil.Process().memory_info().rss)
  ctime=time.perf_counter()-ct0;cpeak=max(cpeak,psutil.Process().memory_info().rss);cseen=acc_closed(c,seen_test,trainkeys,cfg['batch_size']);cheld=acc_closed(c,held_test,trainkeys,cfg['batch_size']);rec={'seed':seed,'dynamic_train_retrieval':acc_dynamic(m,seen_train,keys,kx,km,cfg['batch_size']),'dynamic_seen_heldout_templates':dseen,'dynamic_unseen_identity_accuracy':dheld,'dynamic_unseen_shuffled_keys':dshuf,'closed_seen_heldout_templates':cseen,'closed_unseen_identity_accuracy':cheld,'lexical_oracle_accuracy':oracle[0],'lexical_oracle_ambiguous':oracle[1],'lexical_oracle_unmatched':oracle[2],'dynamic_training_seconds':dyntrain,'dynamic_peak_rss_bytes':peak,'dynamic_parameters':dynparams,'closed_training_seconds':ctime,'closed_peak_rss_bytes':cpeak,'closed_parameters':sum(p.numel() for p in c.parameters()),'n_train_identities':len(trainkeys),'n_heldout_identities':len(heldkeys),'n_seen_test_queries':len(seen_test),'n_heldout_test_queries':len(held_test),'candidate_keys':len(keys)};records.append(rec);print(json.dumps(rec),flush=True)
 stamp=time.strftime('%Y%m%d_%H%M%S');out={'experiment_id':EXP,'timestamp':stamp,'config':cfg,'data':{'candidate_keys':len(keys),'train_identities':len(trainkeys),'heldout_identities':len(heldkeys),'known_test_speakers_from_time_split':len(known),'cold_start_time_split':len(cold),'seen_query_rows':len(seen_test),'heldout_identity_query_rows':len(held_test),'oracle_accuracy':oracle[0],'oracle_ambiguous':oracle[1],'oracle_unmatched':oracle[2]},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f'{EXP}_{stamp}.json';rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8');report=ROOT/'experiments/milestone_08'/f'{EXP}_{stamp}.md'
 def ms(key):a=[r[key] for r in records];return f'{np.mean(a):.4f} ± {np.std(a,ddof=1):.4f}'
 lines=[f'# {EXP}','',f'Five seeds; fixed identity split: {len(trainkeys)} identities used for QA training; {len(heldkeys)} held out entirely from QA training but retained as training-text memory keys. Candidate pool={len(keys)}, chance=1/{len(keys)}={1/len(keys):.4%}. Each identity evaluated on 10 held-out query forms.','', '| Method | Seen identities, held-out prompts | Unseen identities, held-out prompts | Shuffled-key on unseen | Train sec | Params |','|---|---:|---:|---:|---:|---:|',f"| Dynamic token-level candidate matcher | {ms('dynamic_seen_heldout_templates')} | {ms('dynamic_unseen_identity_accuracy')} | {ms('dynamic_unseen_shuffled_keys')} | {ms('dynamic_training_seconds')} | {records[0]['dynamic_parameters']:,} |",f"| Closed-set CNN classifier | {ms('closed_seen_heldout_templates')} | {ms('closed_unseen_identity_accuracy')} | n/a | {ms('closed_training_seconds')} | {records[0]['closed_parameters']:,} |",'',f"Lexical exact-key oracle on all queries: {oracle[0]:.4%}; ambiguous {oracle[1]}, unmatched {oracle[2]}. This uses exact speaker-name matching and is a diagnostic ceiling, not a learned result.",f"Training-set dynamic retrieval: {ms('dynamic_train_retrieval')}.",'','This isolates identity generalization: the held-out key and its stored value exist in memory, but no QA training row names that identity. It does not test free-running byte generation or LM NLL.','',f"Decision: {'dynamic retrieval generalizes above chance across all seeds; next connect pointer to held-out identities.' if all(r['dynamic_unseen_identity_accuracy']>1/len(keys) for r in records) else 'no reliable held-out-identity retrieval; do not claim extensible memory.'}",'',f'Raw: `{rp.relative_to(ROOT)}`','Runner/config: `scripts/run_m10_leave_identity_out_retrieval_v15.py`, `experiment_configs/m10_leave_identity_out_retrieval_v15.json`'];report.write_text('\n'.join(lines)+'\n',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
