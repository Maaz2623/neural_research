from __future__ import annotations
import importlib.util,json,pathlib,psutil,subprocess,sys,threading,time,statistics,random
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];RUNNER=ROOT/'scripts/run_natural_text_gated_retrieval_lm_v01.py';KINDS=('counter','flat_v01','flat_v02')
def load_module():
 s=importlib.util.spec_from_file_location('retrieval_runner',RUNNER);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def child(corpus,kind):
 ds='frankenstein_byte/frankenstein.txt' if corpus=='frankenstein' else 'alice_byte/alice.txt';raw=(ROOT/'datasets/generated'/ds).read_bytes();train=list(raw[:int(.9*len(raw))]);m=load_module();cls={'counter':m.PackedBackoffNgramIndex,'flat_v01':m.PackedFlatBackoffIndex,'flat_v02':m.PackedFlatBackoffIndexV02}[kind];idx=cls(4,1);proc=psutil.Process();base=proc.memory_info().rss;peak=[base];stop=threading.Event()
 def sample():
  while not stop.wait(.02):peak[0]=max(peak[0],proc.memory_info().rss)
 th=threading.Thread(target=sample,daemon=True);th.start();t=time.perf_counter();idx.build(train);elapsed=time.perf_counter()-t;peak[0]=max(peak[0],proc.memory_info().rss);stop.set();th.join();print(json.dumps({'corpus':corpus,'kind':kind,'build_s':elapsed,'estimated_payload_bytes':idx.estimated_payload_bytes if hasattr(idx,'estimated_payload_bytes') else None,'rss_peak_delta_bytes':peak[0]-base}),flush=True)
if __name__=='__main__' and len(sys.argv)==3:child(sys.argv[1],sys.argv[2]);raise SystemExit
if __name__=='__main__':
 build_rows=[];runs=3
 for corp in ('frankenstein','alice'):
  for kind in KINDS:
   for rep in range(runs):
    out=subprocess.check_output([sys.executable,str(pathlib.Path(__file__).resolve()),corp,kind],cwd=ROOT,text=True);row=json.loads(out.strip().splitlines()[-1]);row['replicate']=rep+1;build_rows.append(row)
 m=load_module();lookup={}
 for corp in ('frankenstein','alice'):
  ds='frankenstein_byte/frankenstein.txt' if corp=='frankenstein' else 'alice_byte/alice.txt';raw=(ROOT/'datasets/generated'/ds).read_bytes();cut=int(.9*len(raw));train=list(raw[:cut]);valid=raw[cut:];stream=raw
  count=min(1200,max(1,len(valid)-1));local=np.linspace(cut+4,len(raw)-1,count,dtype=np.int64)
  indexes={k:{'counter':m.PackedBackoffNgramIndex,'flat_v01':m.PackedFlatBackoffIndex,'flat_v02':m.PackedFlatBackoffIndexV02}[k](4,1) for k in KINDS}
  for idx in indexes.values():idx.build(train)
  for backoff in (False,True):
   for idx in indexes.values():idx.features(local,stream,exclude_current=False,backoff=backoff)
   measures={k:[] for k in KINDS};order=KINDS
   for rep in range(6):
    order=list(KINDS);random.Random(1000+rep).shuffle(order)
    for kind in order:
     t=time.perf_counter();indexes[kind].features(local,stream,exclude_current=False,backoff=backoff);measures[kind].append(time.perf_counter()-t)
   lookup[f'{corp};backoff={backoff}']={k:{'mean_seconds':statistics.mean(v),'sd_seconds':statistics.stdev(v),'positions_per_second':count/statistics.mean(v)} for k,v in measures.items()}
  # all-position sampled parity including target removal, fallback and exact
  parity={}
  pa=np.linspace(4,cut-1,min(1500,cut-4),dtype=np.int64)
  ref=indexes['counter']
  for bo in (False,True):
   for ex in (False,True):
    x=ref.features(pa,raw,exclude_current=ex,backoff=bo)
    for kind in ('flat_v01','flat_v02'):
     y=indexes[kind].features(pa,raw,exclude_current=ex,backoff=bo)
     parity[f'{kind};backoff={bo};exclude={ex}']={'dist_max_abs_error':float(np.max(np.abs(x[0].numpy()-y[0].numpy()))),'stats_max_abs_error':float(np.max(np.abs(x[1].numpy()-y[1].numpy())))}
  lookup[f'{corp};parity']=parity
 result={'experiment_id':'NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-INDEX-REPEAT-V02','date':'2026-12-11','fresh_process_build_repeats':runs,'rss_sampler_interval_ms':20,'lookup_positions_per_corpus':1200,'lookup_repeats_per_index_per_mode':6,'build_results':build_rows,'lookup_results':lookup,'notes':['Build/RSS and lookup were measured separately.','Each build replicate used a fresh subprocess; lookup conditions were warmed then alternated in deterministic shuffled order.','V02 lookup performance parity checked across both corpora, both target-exclusion modes, exact and backoff routes.','No full training runs were conducted in this screen.']}
 out=ROOT/'results/raw/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-INDEX-REPEAT-V02.json';out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({'raw':str(out),'build_repeats':runs,'lookup':lookup},indent=2))
