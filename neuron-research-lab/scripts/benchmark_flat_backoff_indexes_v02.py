from __future__ import annotations
import importlib.util,json,pathlib,psutil,subprocess,sys,threading,time,statistics,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];RUNNER=ROOT/'scripts/run_natural_text_gated_retrieval_lm_v01.py'
def load_module():
 s=importlib.util.spec_from_file_location('retrieval_runner',RUNNER);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def child(corpus,kind):
 path=ROOT/'datasets/generated'/('frankenstein_byte/frankenstein.txt' if corpus=='frankenstein' else 'alice_byte/alice.txt');raw=path.read_bytes();train=list(raw[:int(.9*len(raw))]);m=load_module();cls={'counter':m.PackedBackoffNgramIndex,'flat_v01':m.PackedFlatBackoffIndex,'flat_v02':m.PackedFlatBackoffIndexV02}[kind];idx=cls(4,1);proc=psutil.Process();base=proc.memory_info().rss;peak=[base];stop=threading.Event()
 def sample():
  while not stop.wait(.005):peak[0]=max(peak[0],proc.memory_info().rss)
 th=threading.Thread(target=sample,daemon=True);th.start();t=time.perf_counter();idx.build(train);elapsed=time.perf_counter()-t;peak[0]=max(peak[0],proc.memory_info().rss);stop.set();th.join();print(json.dumps({'corpus':corpus,'kind':kind,'build_s':elapsed,'estimated_payload_bytes':idx.estimated_payload_bytes if hasattr(idx,'estimated_payload_bytes') else None,'unique_contexts':len(idx.counts),'short_unique_contexts':sum(len(t) for t in idx.short_counts.values()),'entry_count':idx.entries,'rss_start_bytes':base,'rss_end_bytes':proc.memory_info().rss,'rss_peak_bytes':peak[0],'rss_peak_delta_bytes':peak[0]-base}),flush=True)
if __name__=='__main__' and len(sys.argv)==3:
 child(sys.argv[1],sys.argv[2]);raise SystemExit
if __name__=='__main__':
 rows=[]
 for c in ('frankenstein','alice'):
  for k in ('counter','flat_v01','flat_v02'):
   out=subprocess.check_output([sys.executable,str(pathlib.Path(__file__).resolve()),c,k],cwd=ROOT, text=True);rows.append(json.loads(out.strip().splitlines()[-1]))
 m=load_module();corp='frankenstein';raw=(ROOT/'datasets/generated/frankenstein_byte/frankenstein.txt').read_bytes();train=list(raw[:int(.9*len(raw))]);pos=np.arange(4,len(train),13,dtype=np.int64)
 a=m.PackedBackoffNgramIndex(4,1);b=m.PackedFlatBackoffIndex(4,1);c=m.PackedFlatBackoffIndexV02(4,1)
 for i in (a,b,c):i.build(train)
 parity={}
 for bo in (False,True):
  for ex in (False,True):
   x=a.features(pos,raw,exclude_current=ex,backoff=bo);parity[f'backoff={bo};exclude={ex}']={}
   for nm,idx in [('flat_v01',b),('flat_v02',c)]:
    y=idx.features(pos,raw,exclude_current=ex,backoff=bo);d0=float(np.max(np.abs(x[0].numpy()-y[0].numpy())));d1=float(np.max(np.abs(x[1].numpy()-y[1].numpy())));parity[f'backoff={bo};exclude={ex}'][nm]={'max_dist_error':d0,'max_stats_error':d1,'backoff_hits_equal':idx.last_backoff_hits==a.last_backoff_hits}
 print(json.dumps({'benchmarks':rows,'frankenstein_feature_parity':parity},indent=2))
