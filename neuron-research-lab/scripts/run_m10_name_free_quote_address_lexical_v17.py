"""V17 deterministic lexical baseline for name-free quote-to-speaker retrieval."""
from __future__ import annotations
import importlib.util,json,platform,sys,time,random
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,psutil
from scipy.sparse import csr_matrix,vstack
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load():
 s=importlib.util.spec_from_file_location('v17base',ROOT/'scripts/run_m10_document_speaker_memory_v01.py');m=importlib.util.module_from_spec(s);sys.modules['v17base']=m;s.loader.exec_module(m);return m
def extract(text,tag_re):
 lines=text.splitlines();rows=[]
 for i,line in enumerate(lines):
  m=tag_re.match(line)
  if not m or not all(t[:1].isupper() for t in m.group(1).split()):continue
  j=i+1
  while j<len(lines) and not lines[j].strip():j+=1
  if j<len(lines) and not tag_re.match(lines[j]) and lines[j].strip():rows.append((m.group(1),lines[j].strip().encode('utf8')))
 return rows
def calc(qmat,profiles,profile_norms,exact_counts):
 dots=(qmat@profiles.T).toarray();c=exact_counts.astype(np.float64);num=dots-c;norm2=profile_norms[None,:]**2-2*c*dots+c*c;den=np.sqrt(np.maximum(norm2,1e-12));scores=num/den;pred=scores.argmax(1);return pred,scores

def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_name_free_quote_address_lexical_v17.json').read_text());base=load();path,raw,cut,train_text,_,last_memory,_,_,_=base.read_data();items=extract(train_text,base.TAG);speakers=sorted(last_memory);si={s:i for i,s in enumerate(speakers)};by=defaultdict(list)
 for sp,u in items:by[sp].append(u)
 # One row for every non-final utterance; profiles exclude every exact occurrence of the current query from every speaker.
 queries=[]
 for sp in speakers:
  us=by.get(sp,[])
  if len(us)<2:continue
  for u in us[:-1]:queries.append({'speaker':sp,'quote':u,'payload':last_memory[sp]})
 alltexts=[u.decode('utf8','ignore') for _,u in items];qtexts=[r['quote'].decode('utf8','ignore') for r in queries];peak=psutil.Process().memory_info().rss;start=time.perf_counter()
 # Each utterance is a document; profile vectors sum normalized line vectors. Remove exact query text from all speaker profiles at scoring time.
 def build(analyzer,ngram):
  vec=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=cfg['min_df'],max_features=cfg['max_features'],dtype=np.float32,sublinear_tf=True,norm='l2')
  X=vec.fit_transform(alltexts);q=vec.transform(qtexts);per=[[] for _ in speakers]
  for i,(sp,u) in enumerate(items):per[si[sp]].append(i)
  P=vstack([csr_matrix(X[idx].sum(axis=0)) for idx in per]).tocsr();pn=np.sqrt(np.asarray(P.multiply(P).sum(axis=1)).ravel()).astype(np.float64)
  # Exact quote counts per speaker let the scorer subtract every occurrence of the query from its own and other profiles.
  exact=defaultdict(Counter)
  for sp,u in items:exact[u][si[sp]]+=1
  counts=np.zeros((len(queries),len(speakers)),dtype=np.float32)
  for qi,r in enumerate(queries):
   for sj,n in exact.get(r['quote'],{}).items():counts[qi,sj]=n
  pred,scores=calc(q,P,pn,counts);return {'name':f'{analyzer}_{ngram[0]}_{ngram[1]}','vectorizer':vec,'X':X,'q':q,'profiles':P,'profile_norms':pn,'counts':counts,'pred':pred,'scores':scores}
 char=build('char',tuple(cfg['char_tfidf_ngrams']));word=build('word',tuple(cfg['word_tfidf_ngrams']));peak=max(peak,psutil.Process().memory_info().rss);n=len(queries);chance=1/len(speakers);perm=rng=np.random.RandomState(cfg['identity_split_seed']);held_order=np.arange(len(speakers));rng.shuffle(held_order);nh=round(len(speakers)*cfg['heldout_identity_fraction']);heldset=set(held_order[:nh].tolist());seenmask=np.array([si[r['speaker']] not in heldset for r in queries]);heldmask=~seenmask
 def rates(b,pred=None):
  pr=b['pred'] if pred is None else pred;y=np.array([si[r['speaker']] for r in queries]);ok=pr==y
  # Macro average over query-bearing identities, plus row micro rate.
  per=[]
  for sp in speakers:
   idx=np.array([i for i,r in enumerate(queries) if r['speaker']==sp],dtype=np.int64)
   if len(idx):per.append(float(ok[idx].mean()))
  return {'micro':float(ok.mean()),'macro_identity':float(np.mean(per)),'seen_micro':float(ok[seenmask].mean()),'heldout_micro':float(ok[heldmask].mean()),'seen_macro':float(np.mean([float(ok[[i for i,r in enumerate(queries) if r['speaker']==sp]].mean()) for sp in speakers if si[sp] not in heldset and any(r['speaker']==sp for r in queries)])),'heldout_macro':float(np.mean([float(ok[[i for i,r in enumerate(queries) if r['speaker']==sp]].mean()) for sp in speakers if si[sp] in heldset and any(r['speaker']==sp for r in queries)]))}
 # Count profile leakage after exact-quote exclusion; exact matching must not retrieve the query's speaker from a duplicate quote.
 recs=[]
 for b in (char,word):
  acc=rates(b);wrong=[]
  # Shuffle profile-to-speaker association with five fixed controls.
  for shseed in cfg['shuffle_seeds']:
   p=np.random.RandomState(shseed).permutation(len(speakers));inv=np.argsort(p);wrong.append(rates(b,inv[b['pred']])['micro'])
  recs.append({'method':b['name'],'accuracy':acc,'shuffled_profile_accuracy':wrong,'shuffled_mean':float(np.mean(wrong)),'shuffled_sd':float(np.std(wrong,ddof=1)),'vocabulary_features':int(b['X'].shape[1]),'query_rows_with_exact_utterance_removed':int(np.count_nonzero(b['counts'].sum(1)>0))})
 elapsed=time.perf_counter()-start;out={'experiment_id':cfg['experiment_id'],'timestamp':time.strftime('%Y%m%d_%H%M%S'),'config':cfg,'data':{'candidate_speakers':len(speakers),'usable_tagged_utterances':len(items),'query_speakers':len({r['speaker'] for r in queries}),'single_utterance_speakers':sum(len(by[s])==1 for s in speakers),'query_rows':n,'query_rows_seen_identities':int(seenmask.sum()),'query_rows_heldout_identities':int(heldmask.sum()),'identity_split_seed':cfg['identity_split_seed'],'identity_train_count':len(speakers)-nh,'identity_heldout_count':nh,'uniform_chance':chance,'quote_exact_duplicate_removal':'all matching utterance documents removed from every candidate profile per query'},'environment':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':__import__('sklearn').__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':cfg['cpu_threads'],'device':'CPU'},'metrics':recs,'elapsed_seconds':elapsed,'peak_rss_bytes':peak};rp=ROOT/'results/raw'/f"{cfg['experiment_id']}_{out['timestamp']}.json";rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8')
 lines=[f"# {cfg['experiment_id']}",'',f"Deterministic full-corpus lexical screen: {n} non-final utterance queries from {out['data']['query_speakers']} speakers; candidate profiles for all {len(speakers)} speakers; exact query utterances removed from every profile. Fixed identity split: {out['data']['identity_train_count']} seen / {nh} held out. Uniform chance {chance:.3%}.",'','| Method | All-row accuracy | Identity macro | Seen-ID accuracy | Heldout-ID accuracy | Shuffled mean ± SD | Vocabulary |','|---|---:|---:|---:|---:|---:|---:|']
 for r in recs:
  a=r['accuracy'];lines.append(f"| {r['method']} | {a['micro']:.4f} | {a['macro_identity']:.4f} | {a['seen_micro']:.4f} | {a['heldout_micro']:.4f} | {r['shuffled_mean']:.4f} ± {r['shuffled_sd']:.4f} | {r['vocabulary_features']:,} |")
 lines+=['',f"Any exact copy output is determined by selected speaker ID followed by its stored latest utterance; therefore exact-copy accuracy equals speaker retrieval accuracy and is not independent evidence. The query contains an earlier source utterance but no speaker name. This is a deterministic lexical baseline, not a learned architecture. Runtime {elapsed:.2f} sec; peak RSS {peak/2**20:.1f} MiB.",'',f"Decision: {'content-overlap baseline retrieves above chance on heldout identities; proceed to learned content-addressing model, retaining this as a nontrivial lexical control.' if any(r['accuracy']['heldout_micro']>chance for r in recs) else 'lexical profile overlap is insufficient; construct a controlled linking benchmark before training a learned content-addressing model.'}",'',f'Raw: `{rp.as_posix()}`','Runner/config: `scripts/run_m10_name_free_quote_address_lexical_v17.py`, `experiment_configs/m10_name_free_quote_address_lexical_v17.json`'];report=ROOT/'experiments/milestone_08'/f"{cfg['experiment_id']}_{out['timestamp']}.md";report.write_text('\n'.join(lines)+'\n',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
