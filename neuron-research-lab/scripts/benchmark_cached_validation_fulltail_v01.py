from __future__ import annotations
import json,pathlib,statistics,time
import numpy as np
from benchmark_cached_validation_stats_v01 import ROOT,load_module

def main():
    m=load_module();rows=[];repeats=7
    for corpus,relative in [('frankenstein','frankenstein_byte/frankenstein.txt'),('alice','alice_byte/alice.txt')]:
        raw=(ROOT/'datasets/generated'/relative).read_bytes();cut=int(.9*len(raw));train=list(raw[:cut]);positions=np.arange(cut+4,len(raw),dtype=np.int64)
        for backoff in (False,True):
            indexes={}
            for kind,cls in [('v02',m.PackedFlatBackoffIndexV02),('v03_cached',m.PackedFlatBackoffIndexV03)]:
                idx=cls(4,1);idx.build(train);indexes[kind]=idx
            ref=indexes['v02'].features(positions,raw,exclude_current=False,backoff=backoff)
            parity={};timings={k:[] for k in indexes}
            for kind,idx in indexes.items():
                out=idx.features(positions,raw,exclude_current=False,backoff=backoff)
                parity[kind]={'dist_max_abs_error':float(np.max(np.abs(ref[0]-out[0]))),'stats_max_abs_error':float(np.max(np.abs(ref[1]-out[1])))}
            for rep in range(repeats):
                order=['v02','v03_cached'] if rep%2==0 else ['v03_cached','v02']
                for kind in order:
                    start=time.perf_counter();indexes[kind].features(positions,raw,exclude_current=False,backoff=backoff);timings[kind].append(time.perf_counter()-start)
            for kind in indexes:
                mean=statistics.mean(timings[kind]);rows.append({'corpus':corpus,'route':'backoff' if backoff else 'exact_order4','implementation':kind,'evaluated_positions':len(positions),'lookup_seconds_mean':mean,'lookup_seconds_sd':statistics.stdev(timings[kind]),'positions_per_second':len(positions)/mean,'paired_speed_ratio_v03_over_v02':None,'dist_max_abs_error':parity[kind]['dist_max_abs_error'],'stats_max_abs_error':parity[kind]['stats_max_abs_error']})
            base=next(r['positions_per_second'] for r in rows if r['corpus']==corpus and r['route']==('backoff' if backoff else 'exact_order4') and r['implementation']=='v02')
            for r in rows:
                if r['corpus']==corpus and r['route']==('backoff' if backoff else 'exact_order4'):r['paired_speed_ratio_v03_over_v02']=r['positions_per_second']/base
    result={'experiment_id':'NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-FULLTAIL-V01','date':'2026-12-11','design':{'holdout':'exhaustive chronological validation tail (positions begin at split+4)','corpora':['Frankenstein','Alice'],'routes':['exact order 4','4→3→2→1 backoff'],'alternating_repeats':repeats,'feature_parity':'V02 vs V03, no target exclusion'},'results':rows,'notes':['Lookup time is feature generation only and excludes neural forward passes.','Arrays are generated for the full validation tail on each repeat.','No model training was run.']}
    path=ROOT/'results/raw'/f"{result['experiment_id']}.json";path.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
