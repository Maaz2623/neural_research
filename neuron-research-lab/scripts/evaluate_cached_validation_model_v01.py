from __future__ import annotations
import json,pathlib,statistics,sys,time,importlib.util
import numpy as np,torch

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNNER=ROOT/'scripts/run_natural_text_gated_retrieval_lm_v01.py'
spec=importlib.util.spec_from_file_location('retrieval_runner',RUNNER);runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
CORPORA={
 'frankenstein':{'dataset':'datasets/generated/frankenstein_byte/frankenstein.txt','checkpoint_dir':'checkpoints/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-FRESH-V01/20261211_113319','seeds':[2003,2009,2011,2017,2027]},
 'alice':{'dataset':'datasets/generated/alice_byte/alice.txt','checkpoint_dir':'checkpoints/NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-INDEX-FRESH-V01/20261211_114316','seeds':[2101,2107,2111,2113,2129]},
}

def convert(record,implementation):
 out=dict(record)
 for key in ('inputs','targets','active_size','active_token_positions','active_order','structural_reuse'):
  out[key]=implementation.get(key,out.get(key))
 return out

def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);records=[]
 for corpus,meta in CORPORA.items():
  raw=(ROOT/meta['dataset']).read_bytes();cut=int(.9*len(raw));train=list(raw[:cut]);valid=list(raw[cut:]);stream=train+valid
  indexes={}
  for name,cls in [('v02',runner.PackedFlatBackoffIndexV02),('v03_cached',runner.PackedFlatBackoffIndexV03)]:
   idx=cls(4,1);build=idx.build(train);indexes[name]=(idx,build)
  cfg={'context_length':96,'eval_batches':10**9,'cpu_threads':2}
  for seed in meta['seeds']:
   path=ROOT/meta['checkpoint_dir']/f'gru_fixed_retrieval_mix_093_seed_{seed}.pt';checkpoint=torch.load(path,map_location='cpu',weights_only=False);saved=checkpoint['config'];model=runner.RetrievalGRU(saved['hidden_size'],'gru_fixed_retrieval_mix_093',saved['gate_hidden'],saved['fixed_mix']);model.load_state_dict(checkpoint['model']);model.eval()
   for route in ('gru_fixed_retrieval_mix_093','gru_backoff_retrieval_mix_093'):
    timings={k:[] for k in indexes};metrics={}
    # Alternate conditions to reduce order/load bias; each pass scores every eligible held-out byte.
    for rep in range(3):
     order=['v02','v03_cached'] if rep%2==0 else ['v03_cached','v02']
     for kind in order:
      idx,build=indexes[kind];start=time.perf_counter();result=runner.measure(model,route,valid,stream,len(train),idx,cfg);wall=time.perf_counter()-start;timings[kind].append(wall);metrics[kind]=result
    reference=metrics['v02'];cached=metrics['v03_cached']
    for kind in indexes:
     records.append({'corpus':corpus,'seed':seed,'route':route,'implementation':kind,'build_seconds':indexes[kind][1],'full_measure_seconds_mean':statistics.mean(timings[kind]),'full_measure_seconds_sd':statistics.stdev(timings[kind]),'validation_nll':metrics[kind]['validation_nll'],'evaluated_bytes':metrics[kind]['evaluated_bytes'],'bytes_per_second':metrics[kind]['bytes_per_second'],'peak_rss_bytes':__import__('psutil').Process().memory_info().rss,'paired_nll_difference_v03_minus_v02':cached['validation_nll']-reference['validation_nll'],'paired_throughput_ratio_v03_over_v02':reference['bytes_per_second'] and cached['bytes_per_second']/reference['bytes_per_second'],'retrieval_coverage':metrics[kind]['retrieval_coverage'],'backoff_usage':metrics[kind]['backoff_usage']})
    print(json.dumps({'corpus':corpus,'seed':seed,'routes':{route:{kind:{'nll':metrics[kind]['validation_nll'],'Bps':metrics[kind]['bytes_per_second'],'seconds':statistics.mean(timings[kind])} for kind in indexes} for route in ('gru_fixed_retrieval_mix_093','gru_backoff_retrieval_mix_093')}}),flush=True)
 summaries={}
 for corpus in CORPORA:
  summaries[corpus]={}
  for route in ('gru_fixed_retrieval_mix_093','gru_backoff_retrieval_mix_093'):
   vals=[r for r in records if r['corpus']==corpus and r['route']==route]
   summaries[corpus][route]={}
   for kind in ('v02','v03_cached'):
    group=[r for r in vals if r['implementation']==kind]
    summaries[corpus][route][kind]={k:{'mean':statistics.mean(x[k] for x in group),'sd':statistics.stdev(x[k] for x in group),'per_seed':[x[k] for x in group]} for k in ('validation_nll','full_measure_seconds_mean','bytes_per_second','build_seconds')}
   summaries[corpus][route]['paired_nll_difference_v03_minus_v02']=[r['paired_nll_difference_v03_minus_v02'] for r in vals if r['implementation']=='v02']
   summaries[corpus][route]['paired_throughput_ratio_v03_over_v02']=[r['paired_throughput_ratio_v03_over_v02'] for r in vals if r['implementation']=='v02']
 result={'experiment_id':'NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-V01','date':'2026-12-11','design':{'existing_checkpoints':'five fresh seeds/corpus from packed-index exact retrieval runs','corpora':['Frankenstein','Alice'],'routes':['fixed retrieval λ=.93','backoff retrieval λ=.93'],'validation':'full chronological tail, same model weights for V02/V03','alternating_repeats':3,'training':'none; reused checkpoints','software':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__}},'records':records,'summary':summaries,'notes':['V02 and V03 features are deterministic and parity was checked in prior full-tail experiment.','Full measure wall time includes retrieval feature generation and GRU model evaluation; peak RSS is process RSS observed after evaluation, not isolated peak per route.','Per-seed NLLs should be bit-identical; no model was retrained.']}
 out=ROOT/'results/raw'/f"{result['experiment_id']}.json";out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({'raw':str(out),'summary':summaries},indent=2))
if __name__=='__main__':main()
