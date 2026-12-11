from __future__ import annotations
import json,pathlib,statistics,subprocess,sys,time,threading
import psutil
from benchmark_cached_validation_stats_v01 import ROOT,load_module

CORPORA={'frankenstein':'frankenstein_byte/frankenstein.txt','alice':'alice_byte/alice.txt'}

def child(corpus,kind):
    m=load_module();raw=(ROOT/'datasets/generated'/CORPORA[corpus]).read_bytes();train=list(raw[:int(.9*len(raw))])
    cls=m.PackedFlatBackoffIndexV02 if kind=='v02' else m.PackedFlatBackoffIndexV03
    idx=cls(4,1);proc=psutil.Process();base=proc.memory_info().rss;peak=[base];stop=threading.Event()
    def sample():
        while not stop.wait(.005):peak[0]=max(peak[0],proc.memory_info().rss)
    worker=threading.Thread(target=sample,daemon=True);worker.start();started=time.perf_counter();idx.build(train);build=time.perf_counter()-started
    peak[0]=max(peak[0],proc.memory_info().rss);stop.set();worker.join()
    print(json.dumps({'corpus':corpus,'implementation':kind,'build_seconds':build,'base_rss_bytes':base,'peak_rss_bytes':peak[0],'rss_delta_bytes':peak[0]-base,'estimated_payload_bytes':idx.estimated_payload_bytes,'cached_stat_entries':sum(map(len,getattr(idx,'cached_stats',{}).values()))}),flush=True)

def main():
    rows=[];repeats=5
    for corpus in CORPORA:
        for kind in ('v02','v03'):
            for replicate in range(1,repeats+1):
                output=subprocess.check_output([sys.executable,str(pathlib.Path(__file__).resolve()),'--child',corpus,kind],cwd=ROOT,text=True)
                row=json.loads(output.strip().splitlines()[-1]);row['replicate']=replicate;rows.append(row)
    summary={}
    for corpus in CORPORA:
        summary[corpus]={}
        for kind in ('v02','v03'):
            selected=[r for r in rows if r['corpus']==corpus and r['implementation']==kind]
            summary[corpus][kind]={k:{'mean':statistics.mean(x[k] for x in selected),'sd':statistics.stdev(x[k] for x in selected)} for k in ('build_seconds','rss_delta_bytes','estimated_payload_bytes')}
    result={'experiment_id':'NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-RSS-V01','date':'2026-12-11','design':{'fresh_process_repeats':repeats,'rss_sampler_interval_ms':5,'corpora':list(CORPORA),'implementations':['v02','v03_cached'],'measurement':'peak RSS increase during index build; source bytes and index module loaded before baseline'},'runs':rows,'summary':summary,'notes':['Peak RSS uses psutil sampling and includes allocator effects.','Payload estimates use implementation-specific formulas; compare with measured RSS cautiously.','No LM training or inference was run.']}
    path=ROOT/'results/raw'/f"{result['experiment_id']}.json";path.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--child':child(sys.argv[2],sys.argv[3])
    else:main()
