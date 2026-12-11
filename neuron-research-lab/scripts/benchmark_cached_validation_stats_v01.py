from __future__ import annotations
import json,pathlib,statistics,time,sys,math,gc
from array import array
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNNER=ROOT/'scripts/run_natural_text_gated_retrieval_lm_v01.py'
def load_module():
    source=RUNNER.read_text(encoding='utf-8')
    start=source.index('class PackedFlatBackoffIndex:')
    end=source.index('\nclass RetrievalGRU',start)
    namespace={'np':np,'math':math,'gc':gc,'time':time,'array':array,'Counter':Counter,'defaultdict':defaultdict,'torch':SimpleNamespace(from_numpy=lambda x:x)}
    exec(compile(source[start:end],str(RUNNER),'exec'),namespace)
    return SimpleNamespace(**namespace)

def main():
    m=load_module();rows=[];lookup_repeats=7;positions_count=4000
    for corpus,relative in [('frankenstein','frankenstein_byte/frankenstein.txt'),('alice','alice_byte/alice.txt')]:
        raw=(ROOT/'datasets/generated'/relative).read_bytes();cut=int(.9*len(raw));train=list(raw[:cut]);stream=raw
        for backoff in (False,True):
            indexes={}
            for kind,cls in [('v02',m.PackedFlatBackoffIndexV02),('v03_cached',m.PackedFlatBackoffIndexV03)]:
                idx=cls(4,1);t=time.perf_counter();idx.build(train);build=time.perf_counter()-t
                indexes[kind]=(idx,build)
            positions=np.linspace(cut+4,len(raw)-1,min(positions_count,len(raw)-cut-1),dtype=np.int64)
            ref=indexes['v02'][0].features(positions,stream,exclude_current=False,backoff=backoff)
            timings={k:[] for k in indexes};max_dist={k:0. for k in indexes};max_stats={k:0. for k in indexes}
            for kind,(idx,_) in indexes.items():
                got=idx.features(positions,stream,exclude_current=False,backoff=backoff)
                max_dist[kind]=float(np.max(np.abs(ref[0]-got[0])))
                max_stats[kind]=float(np.max(np.abs(ref[1]-got[1])))
            for rep in range(lookup_repeats):
                order=['v02','v03_cached'] if rep%2==0 else ['v03_cached','v02']
                for kind in order:
                    t=time.perf_counter();indexes[kind][0].features(positions,stream,exclude_current=False,backoff=backoff);timings[kind].append(time.perf_counter()-t)
            for kind,(idx,build) in indexes.items():
                rows.append({'corpus':corpus,'backoff':backoff,'implementation':kind,'positions':len(positions),'build_seconds':build,'lookup_seconds_mean':statistics.mean(timings[kind]),'lookup_seconds_sd':statistics.stdev(timings[kind]),'positions_per_second':len(positions)/statistics.mean(timings[kind]),'estimated_payload_bytes':idx.estimated_payload_bytes,'cached_stat_entries':sum(map(len,getattr(idx,'cached_stats',{}).values())),'dist_max_abs_error':max_dist[kind],'stats_max_abs_error':max_stats[kind]})
        # Target-exclusion path must remain identical to V02 for training.
        train_positions=np.linspace(4,cut-1,min(1500,cut-4),dtype=np.int64)
        a=indexes['v02'][0].features(train_positions,raw,exclude_current=True,backoff=True)
        b=indexes['v03_cached'][0].features(train_positions,raw,exclude_current=True,backoff=True)
        rows.append({'corpus':corpus,'backoff':'training_exclusion_parity','implementation':'v03_vs_v02','positions':len(train_positions),'dist_max_abs_error':float(np.max(np.abs(a[0]-b[0]))),'stats_max_abs_error':float(np.max(np.abs(a[1]-b[1])))})
    result={'experiment_id':'NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-V01','date':'2026-12-11','design':{'index':'PackedFlatBackoffIndexV02 vs V03 cached entropy/top-1 stats','corpora':['Frankenstein','Alice'],'orders':'4→3→2→1 backoff on/off','lookup_repeats':lookup_repeats,'positions_per_corpus':positions_count,'target_exclusion':'1,500 sampled training positions per corpus; V03 delegates to exact V02 path'},'results':rows,'notes':['Lookup timing is isolated feature generation, not end-to-end LM inference.','Estimated payload uses an approximate 48 bytes per cached context entry; actual RSS not sampled in this first prototype.','No model training was performed.']}
    out=ROOT/'results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-V01.json';out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
