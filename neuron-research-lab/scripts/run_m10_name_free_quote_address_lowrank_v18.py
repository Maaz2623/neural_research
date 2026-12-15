"""V18 low-rank learned query-to-profile metric for name-free quote retrieval."""
from __future__ import annotations
import importlib.util,json,platform,random,sys,time
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load():
 s=importlib.util.spec_from_file_location('v18base',ROOT/'scripts/run_m10_document_speaker_memory_v01.py');m=importlib.util.module_from_spec(s);sys.modules['v18base']=m;s.loader.exec_module(m);return m
def extract(text,tag_re):
 lines=text.splitlines();rows=[]
 for i,line in enumerate(lines):
  m=tag_re.match(line)
  if not m or not all(t[:1].isupper() for t in m.group(1).split()):continue
  j=i+1
  while j<len(lines) and not lines[j].strip():j+=1
  if j<len(lines) and not tag_re.match(lines[j]) and lines[j].strip():rows.append((m.group(1),lines[j].strip().encode('utf8')))
 return rows
class LowRankMetric(nn.Module):
 def __init__(self,d,r):
  super().__init__();self.qproj=nn.Linear(d,r,bias=False);self.kproj=nn.Linear(d,r,bias=False);self.log_scale=nn.Parameter(torch.tensor(2.3025851))
 def forward(self,q,profiles):
  q=F.normalize(self.qproj(q),dim=-1);p=F.normalize(self.kproj(profiles),dim=-1);return torch.einsum('bd,bcd->bc',q,p)*self.log_scale.exp().clamp(1,50)
def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_name_free_quote_address_lowrank_v18.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);base=load();path,raw,cut,train_text,_,last_memory,_,_,_=base.read_data();items=extract(train_text,base.TAG);speakers=sorted(last_memory);sid={s:i for i,s in enumerate(speakers)};by=defaultdict(list)
 for idx,(sp,u) in enumerate(items):by[sp].append((idx,u))
 for sp in speakers:
  if not by[sp] or by[sp][-1][1]!=last_memory[sp].strip():raise RuntimeError(f'last utterance extraction mismatch for {sp}')
 queries=[]
 for sp in speakers:
  us=by[sp]
  for idx,u in us[:-1]:queries.append({'qid':len(queries),'source_idx':idx,'speaker':sp,'label':sid[sp],'quote':u,'payload':last_memory[sp]})
 qid_by_source={r['source_idx']:r['qid'] for r in queries};nq=len(queries);rngsplit=np.random.RandomState(cfg['identity_split_seed']);perm=np.arange(len(speakers));rngsplit.shuffle(perm);nh=round(len(speakers)*cfg['heldout_identity_fraction']);heldidx=set(perm[:nh].tolist());isheld=np.array([sid[r['speaker']] in heldidx for r in queries]);train_ids=[i for i in range(len(speakers)) if i not in heldidx];held_ids=sorted(heldidx)
 texts=[u.decode('utf8','ignore') for _,u in items];v=TfidfVectorizer(analyzer='char',ngram_range=tuple(cfg['char_tfidf_ngram_range']),min_df=1,max_features=cfg['char_tfidf_max_features'],dtype=np.float32,sublinear_tf=True,norm='l2');X=v.fit_transform(texts);qtext=[r['quote'].decode('utf8','ignore') for r in queries];Qline=v.transform(qtext);svd=TruncatedSVD(n_components=cfg['svd_dimensions'],n_iter=cfg['svd_iterations'],random_state=cfg['svd_seed']);Z=svd.fit_transform(X).astype(np.float32);Zqline=svd.transform(Qline).astype(np.float32);P0=np.zeros((len(speakers),Z.shape[1]),dtype=np.float32)
 for i,(sp,_) in enumerate(items):P0[sid[sp]]+=Z[i]
 exact=defaultdict(Counter)
 for sp,u in items:exact[u][sid[sp]]+=1
 counts=np.zeros((nq,len(speakers)),dtype=np.float32)
 for qi,r in enumerate(queries):
  for s,n in exact.get(r['quote'],{}).items():counts[qi,s]=n
 # Independent fixed LSA/Tf-IDF controls over exact quote strings.
 def make_profile(ids):
  p=P0[ids][None,:,:]-counts[ids,:,None]*Zqline[ids,None,:];norm=np.linalg.norm(p,axis=-1,keepdims=True);return p/np.maximum(norm,1e-8)
 pbase=np.vstack([P0[i] for i in range(len(speakers))]);pbase_norm=np.linalg.norm(pbase,axis=-1,keepdims=True);pn=pbase/np.maximum(pbase_norm,1e-8);qnorm=Zqline/np.maximum(np.linalg.norm(Zqline,axis=1,keepdims=True),1e-8);lsa_scores=qnorm@pn.T
 for qi in range(nq):
  # Remove the query line from every profile before scoring the frozen control too.
  p=P0-counts[qi,:,None]*Zqline[qi];p=p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-8);lsa_scores[qi]=qnorm[qi]@p.T
 lsa_pred=lsa_scores.argmax(1);char_pred=lsa_pred
 # Fixed deterministic identity split and per-query training-template vectors.
 train_qtexts=[];train_qid=[];train_t=[]
 for qi,r in enumerate(queries):
  if not isheld[qi]:
   for ti,t in enumerate(cfg['train_question_templates']):train_qtexts.append(t.format(quote=r['quote'].decode('utf8','ignore')));train_qid.append(qi);train_t.append(ti)
 Qtrain=v.transform(train_qtexts);Ztrain=svd.transform(Qtrain).astype(np.float32);train_qid=np.asarray(train_qid,dtype=np.int64);test_qtexts=[];test_qid=[];test_t=[]
 for qi,r in enumerate(queries):
  for ti,t in enumerate(cfg['test_question_templates']):test_qtexts.append(t.format(quote=r['quote'].decode('utf8','ignore')));test_qid.append(qi);test_t.append(ti)
 Qtest=v.transform(test_qtexts);Ztest=svd.transform(Qtest).astype(np.float32);test_qid=np.asarray(test_qid,dtype=np.int64);test_t=np.asarray(test_t,dtype=np.int64);labels=np.asarray([r['label'] for r in queries],dtype=np.int64);device='cpu';records=[];peak=psutil.Process().memory_info().rss
 # Frozen prompt-aware LSA cosine control; same full test prompts as the learned ranker.
 lsaparts=[]
 for j in range(0,len(test_qid),128):
  qids=test_qid[j:j+128];q=Ztest[j:j+128];p=P0[None,:,:]-counts[qids,:,None]*Zqline[qids,None,:];p=p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-8);qn=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-8);lsaparts.append(np.einsum('bd,bcd->bc',qn,p))
 lsa_prompt_scores=np.concatenate(lsaparts);lsa_prompt_pred=lsa_prompt_scores.argmax(1);lsa_prompt_ok=lsa_prompt_pred==labels[test_qid];lsa_prompt={'all_accuracy':float(lsa_prompt_ok.mean()),'seen_accuracy':float(lsa_prompt_ok[~isheld[test_qid]].mean()),'heldout_accuracy':float(lsa_prompt_ok[isheld[test_qid]].mean()),'by_template':[float(lsa_prompt_ok[test_t==ti].mean()) for ti in range(len(cfg['test_question_templates']))]}
 # Cache row indices by training speaker to draw identities uniformly, then examples/templates uniformly.
 train_rows_by_id={i:np.flatnonzero(np.array([queries[q]['label']==i for q in train_qid])) for i in train_ids};active_train_ids=[i for i in train_ids if len(train_rows_by_id[i])>0]
 for seed in cfg['seeds']:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);m=LowRankMetric(cfg['svd_dimensions'],cfg['metric_rank']);opt=torch.optim.AdamW(m.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);rg=np.random.RandomState(seed+93000);t0=time.perf_counter()
  for step in range(cfg['steps']):
   bq=[];bprofile=[];by=[]
   for _ in range(cfg['batch_size']):
    ident=int(rg.choice(active_train_ids));ridx=int(rg.choice(train_rows_by_id[ident]));qi=int(train_qid[ridx]);bq.append(Ztrain[ridx]);p=P0-counts[qi,:,None]*Zqline[qi];p=p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-8);bprofile.append(p);by.append(ident)
   tq=torch.from_numpy(np.asarray(bq));tp=torch.from_numpy(np.asarray(bprofile));ty=torch.tensor(by,dtype=torch.long);opt.zero_grad(set_to_none=True);scores=m(tq,tp);loss=F.cross_entropy(scores,ty);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),cfg['gradient_clip_norm']);opt.step()
   if step%100==0:peak=max(peak,psutil.Process().memory_info().rss)
  trainsec=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss);m.eval();parts=[]
  with torch.no_grad():
   for j in range(0,len(test_qid),128):
    qids=test_qid[j:j+128];q=torch.from_numpy(Ztest[j:j+128]);p=P0[None,:,:]-counts[qids,:,None]*Zqline[qids,None,:];p=p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-8);parts.append(m(q,torch.from_numpy(p)).numpy())
  scores=np.concatenate(parts);pred=scores.argmax(1);true=labels[test_qid];ok=pred==true
  def acc(mask):return float(ok[mask].mean())
  heldmask=isheld[test_qid];seenmask=~heldmask;bytempl=[]
  for ti in range(len(cfg['test_question_templates'])):
   mt=test_t==ti;bytempl.append({'template':ti,'all_accuracy':acc(mt),'seen_accuracy':acc(mt&seenmask),'heldout_accuracy':acc(mt&heldmask)})
  shuffle=[]
  for shseed in cfg['shuffle_seeds']:
   p=np.random.RandomState(shseed).permutation(len(speakers));inv=np.argsort(p);shuffle.append(float((inv[pred][heldmask]==true[heldmask]).mean()))
  # Train-query retrieval using the same template-enriched train examples, on held-in identities only.
  with torch.no_grad():
   trainpred=[]
   for j in range(0,len(train_qid),128):
    qids=train_qid[j:j+128];q=torch.from_numpy(Ztrain[j:j+128]);p=P0[None,:,:]-counts[qids,:,None]*Zqline[qids,None,:];p=p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-8);trainpred.extend(m(q,torch.from_numpy(p)).argmax(-1).tolist())
  trainacc=float(np.mean(np.asarray(trainpred)==labels[train_qid]));rec={'seed':seed,'train_accuracy':trainacc,'test_all_accuracy':float(ok.mean()),'test_seen_accuracy':float(ok[seenmask].mean()),'test_heldout_accuracy':float(ok[heldmask].mean()),'test_heldout_identity_macro':float(np.mean([ok[heldmask & (labels[test_qid]==i)].mean() for i in held_ids if np.any(heldmask & (labels[test_qid]==i))])),'shuffled_heldout_accuracy':shuffle,'by_template':bytempl,'training_seconds':trainsec,'parameters':sum(p.numel() for p in m.parameters()),'peak_rss_bytes':peak};records.append(rec);print(json.dumps(rec),flush=True)
 # Aggregate frozen LSA quote-only baseline, exact query line excluded.
 lsa_ok=lsa_pred==labels;lsa={'all_accuracy':float(lsa_ok.mean()),'seen_accuracy':float(lsa_ok[~isheld].mean()),'heldout_accuracy':float(lsa_ok[isheld].mean()),'identity_macro':float(np.mean([lsa_ok[[i for i,r in enumerate(queries) if r['speaker']==sp]].mean() for sp in speakers if any(r['speaker']==sp for r in queries)]))}
 out={'experiment_id':cfg['experiment_id'],'timestamp':time.strftime('%Y%m%d_%H%M%S'),'config':cfg,'data':{'candidate_speakers':len(speakers),'usable_tagged_utterances':len(items),'query_speakers':len(set(r['speaker'] for r in queries)),'query_rows':nq,'query_rows_seen_identities':int((~isheld).sum()),'query_rows_heldout_identities':int(isheld.sum()),'identity_split_seed':cfg['identity_split_seed'],'identity_train_count':len(train_ids),'identity_heldout_count':len(held_ids),'train_query_template_rows':len(train_qid),'test_query_template_rows':len(test_qid),'uniform_chance':1/len(speakers),'exact_query_removed_from_profiles':True,'svd_explained_variance_ratio_sum':float(svd.explained_variance_ratio_.sum()),'frozen_lsa_quote_only_baseline':lsa,'frozen_lsa_prompt_baseline':lsa_prompt},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'sklearn':__import__('sklearn').__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':cfg['cpu_threads'],'device':device},'records':records};rp=ROOT/'results/raw'/f"{cfg['experiment_id']}_{out['timestamp']}.json";rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8')
 def ms(k):a=[r[k] for r in records];return f'{np.mean(a):.4f} ± {np.std(a,ddof=1):.4f}'
 lines=[f"# {cfg['experiment_id']}",'',f"Five seeds {cfg['seeds']}; full {nq}-query coverage; 274 candidate profiles; exact query quotes removed from each profile. 219/55 identity holdout; train prompts use four templates and evaluation uses ten held-out templates. CPU, {cfg['steps']} updates/seed.",'','| Method | Seen identities | Held-out identities | Shuffled held-out profiles | Train seconds | Params |','|---|---:|---:|---:|---:|---:|',f"| Learned low-rank metric | {ms('test_seen_accuracy')} | {ms('test_heldout_accuracy')} | {np.mean([np.mean(r['shuffled_heldout_accuracy']) for r in records]):.4f} ± {np.std([np.mean(r['shuffled_heldout_accuracy']) for r in records],ddof=1):.4f} | {ms('training_seconds')} | {records[0]['parameters']:,} |",f"| Frozen LSA cosine, full prompt | {lsa_prompt['seen_accuracy']:.4f} | {lsa_prompt['heldout_accuracy']:.4f} | n/a | 0 train | 0 learned |",f"| Frozen LSA cosine, quote only | {lsa['seen_accuracy']:.4f} | {lsa['heldout_accuracy']:.4f} | n/a | 0 train | 0 learned |",'','Per-template mean held-out accuracy (mean ± sample SD across seeds):','', '| Template | All | Seen | Held out |','|---:|---:|---:|---:|']
 for ti in range(len(cfg['test_question_templates'])):lines.append(f"| {ti} | {ms_template(ti,'all_accuracy',records)} | {ms_template(ti,'seen_accuracy',records)} | {ms_template(ti,'heldout_accuracy',records)} |")
 lines += ['',f"V17 fixed character and word TF-IDF held-out controls were {0.066731:.4f} and {0.052224:.4f}; shuffled-profile controls were 0.0041 and 0.0039. Uniform candidate chance is {1/len(speakers):.4%}. Copying the selected identity's stored latest line is a deterministic consequence of retrieval, not independent generation evidence.",'',f"Decision: {'learned metric beats the fixed quote-only LSA control across the held-out split; inspect per-template stability before advancing to copy integration.' if all(r['test_heldout_accuracy']>lsa['heldout_accuracy'] for r in records) else 'the learned metric does not beat its fixed LSA control on every seed; retain the simpler retrieval baseline and diagnose.'}",'',f'Raw: `{rp.as_posix()}`','Runner/config: `scripts/run_m10_name_free_quote_address_lowrank_v18.py`, `experiment_configs/m10_name_free_quote_address_lowrank_v18.json`'];report=ROOT/'experiments/milestone_08'/f"{cfg['experiment_id']}_{out['timestamp']}.md";report.write_text('\n'.join(lines)+'\n',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)

def ms_template(ti,key,records):
 a=[r['by_template'][ti][key] for r in records];return f'{np.mean(a):.4f} ± {np.std(a,ddof=1):.4f}'
if __name__=='__main__':main()
