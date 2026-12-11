from __future__ import annotations
import json,pathlib,statistics,subprocess,sys,time,threading
import psutil,torch
import evaluate_cached_validation_model_v01 as ev

def child(corpus,kind,rep):
    meta=ev.CORPORA[corpus];torch.set_num_threads(2);torch.set_num_interop_threads(1)
    raw=(ev.ROOT/meta['dataset']).read_bytes();cut=int(.9*len(raw));train=list(raw[:cut]);valid=list(raw[cut:]);stream=train+valid
    cls=ev.runner.PackedFlatBackoffIndexV02 if kind=='v02' else ev.runner.PackedFlatBackoffIndexV03
    idx=cls(4,1);proc=psutil.Process();baseline=proc.memory_info().rss;peak=[baseline];stop=threading.Event()
    def sample():
        while not stop.wait(.005):peak[0]=max(peak[0],proc.memory_info().rss)
    sampler=threading.Thread(target=sample,daemon=True);sampler.start();t=time.perf_counter();build=idx.build(train);peak[0]=max(peak[0],proc.memory_info().rss)
    cfg={'context_length':96,'eval_batches':10**9,'cpu_threads':2};rows=[]
    for seed in meta['seeds']:
        path=ev.ROOT/meta['checkpoint_dir']/f'gru_fixed_retrieval_mix_093_seed_{seed}.pt';checkpoint=torch.load(path,map_location='cpu',weights_only=False);saved=checkpoint['config'];model=ev.runner.RetrievalGRU(saved['hidden_size'],'gru_fixed_retrieval_mix_093',saved['gate_hidden'],saved['fixed_mix']);model.load_state_dict(checkpoint['model']);model.eval()
        for route in ('gru_fixed_retrieval_mix_093','gru_backoff_retrieval_mix_093'):
            elapsed=[];metrics=[]
            for _ in range(3):
                t0=time.perf_counter();metrics.append(ev.runner.measure(model,route,valid,stream,len(train),idx,cfg));elapsed.append(time.perf_counter()-t0);peak[0]=max(peak[0],proc.memory_info().rss)
            rows.append({'corpus':corpus,'implementation':kind,'replicate':rep,'seed':seed,'route':route,'validation_nll':statistics.mean(x['validation_nll'] for x in metrics),'bytes_per_second':statistics.mean(x['bytes_per_second'] for x in metrics),'measure_seconds':statistics.mean(elapsed),'evaluated_bytes':metrics[0]['evaluated_bytes']})
    stop.set();sampler.join();print(json.dumps({'corpus':corpus,'implementation':kind,'replicate':rep,'build_seconds':build,'estimated_payload_bytes':idx.estimated_payload_bytes,'baseline_rss_bytes':baseline,'peak_rss_bytes':peak[0],'peak_rss_delta_bytes':peak[0]-baseline,'records':rows}),flush=True)

def main():
    results=[];runs=[];replicates=3
    for corpus in ev.CORPORA:
        for rep in range(1,replicates+1):
            order=['v02','v03_cached'] if rep%2 else ['v03_cached','v02']
            for kind in order:
                output=subprocess.check_output([sys.executable,str(pathlib.Path(__file__).resolve()),'--child',corpus,kind,str(rep)],cwd=ev.ROOT,text=True)
                row=json.loads(output.strip().splitlines()[-1]);runs.append({k:v for k,v in row.items() if k!='records'});results.extend(row['records'])
    paired=[]
    keys={(r['corpus'],r['replicate'],r['seed'],r['route'],r['implementation']):r for r in results}
    for corpus,rep,seed,route in sorted({(r['corpus'],r['replicate'],r['seed'],r['route']) for r in results}):
        a=keys[(corpus,rep,seed,route,'v02')];b=keys[(corpus,rep,seed,route,'v03_cached')]
        paired.append({'corpus':corpus,'replicate':rep,'seed':seed,'route':route,'nll_difference':b['validation_nll']-a['validation_nll'],'throughput_ratio_v03_over_v02':b['bytes_per_second']/a['bytes_per_second']})
    summary={}
    for corpus in ev.CORPORA:
        summary[corpus]={}
        for route in ('gru_fixed_retrieval_mix_093','gru_backoff_retrieval_mix_093'):
            summary[corpus][route]={}
            for kind in ('v02','v03_cached'):
                group=[r for r in results if r['corpus']==corpus and r['route']==route and r['implementation']==kind]
                summary[corpus][route][kind]={k:{'mean':statistics.mean(x[k] for x in group),'sd':statistics.stdev(x[k] for x in group)} for k in ('validation_nll','bytes_per_second','measure_seconds')}
            ratios=[x['throughput_ratio_v03_over_v02'] for x in paired if x['corpus']==corpus and x['route']==route]
            summary[corpus][route]['paired_speed_ratio']={'mean':statistics.mean(ratios),'sd':statistics.stdev(ratios),'faster_pairs':sum(x>1 for x in ratios),'n':len(ratios)}
            ds=[x['nll_difference'] for x in paired if x['corpus']==corpus and x['route']==route]
            summary[corpus][route]['paired_nll_difference']={'mean':statistics.mean(ds),'sd':statistics.stdev(ds),'max_abs':max(abs(x) for x in ds)}
        summary[corpus]['process_rss']={kind:{k:{'mean':statistics.mean(x[k] for x in runs if x['corpus']==corpus and x['implementation']==kind),'sd':statistics.stdev(x[k] for x in runs if x['corpus']==corpus and x['implementation']==kind)} for k in ('peak_rss_delta_bytes','build_seconds')} for kind in ('v02','v03_cached')}
    result={'experiment_id':'NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-FRESH-PROC-V01','date':'2026-12-11','design':{'fresh_process_pair_replicates':replicates,'implementation_order':'alternated by replicate','corpora':list(ev.CORPORA),'seeds_per_corpus':5,'routes':['exact λ=.93','backoff λ=.93'],'timing_repeats_per_seed_route':3,'peak_rss':'sampled every 5 ms from before index build through full model evaluation'},'runs':runs,'paired':paired,'summary':summary,'notes':['Checkpoints are reused and identical between index implementations; no training was run.','Peak RSS delta includes index build and complete evaluation in each fresh process.','Full-tail validation NLL must match exactly because cached features are intended to be exact.']}
    out=ev.ROOT/'results/raw'/f"{result['experiment_id']}.json";out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({'raw':str(out),'summary':summary},indent=2))

if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='--child':child(sys.argv[2],sys.argv[3],int(sys.argv[4]))
    else:main()
