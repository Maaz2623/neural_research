"""Recompute semantically valid parser metrics for a preserved M08 run.

Query events have no value field, so this excludes the value head on queries;
fact events score all four fields. It does not change predictions or memory
answer results in the original experiment.
"""
from __future__ import annotations
import importlib.util,json,random,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('runm08transformer',ROOT/'scripts/run_m08_transformer_memory_v01.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
RAW=ROOT/'results/raw/M08-TRANSFORMER-TEXT-MEMORY-V01_20261203_145120.json'
def main():
    r=json.loads(RAW.read_text(encoding='utf-8'));cfg=r['config'];torch.set_num_threads(cfg['torch_threads']);device=torch.device('cpu')
    vocab=m.m.make_vocab(cfg);stats={}
    for seed in cfg['seeds']:
        parser,_,_=m.train_field_transformer(cfg,vocab,seed,device)
        for heldout,wording in ((False,'familiar'),(True,'heldout')):
            for ep in range(cfg['episodes_per_seed']):
                events,queries=m.m.generate_episode(cfg,seed+1000,ep,cfg['noise_rates'])
                qrng=random.Random(seed*700000+ep);queries=qrng.sample(queries,cfg['evaluation_queries_per_episode'])
                trng=random.Random(seed*10_000_000+ep+(1 if heldout else 0))
                all_rows=events+queries;texts=[m.m.utterance(e,cfg,trng,heldout) for e in all_rows]
                pred=m.parser_batch(parser,texts,vocab,device);key=(seed,ep,wording)
                fact_correct=sum(a==b for p,e in zip(pred[:len(events)],events) for a,b in zip(p,m.m.labels(e)))
                fact_total=4*len(events)
                qcorrect=sum(a==b for p,e in zip(pred[len(events):],queries)
                             for a,b in zip(p[:3],m.m.labels(e)[:3]))
                qtotal=3*len(queries)
                stats[key]={'fact_field_accuracy':fact_correct/fact_total,'query_key_accuracy':qcorrect/qtotal,
                            'relevant_parse_accuracy':(fact_correct+qcorrect)/(fact_total+qtotal)}
    for row in r['episode_rows']:
        key=(row['seed'],row['episode'],row['wording'])
        row.update(stats[key])
    summary={}
    for wording in ('familiar','heldout'):
      for name in ('fact_field_accuracy','query_key_accuracy','relevant_parse_accuracy'):
        vals=[]
        for seed in cfg['seeds']:
            vals.append(float(np.mean([v[name] for (s,e,w),v in stats.items() if s==seed and w==wording])))
        summary[f'{wording}/{name}']={'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)),'per_seed':vals}
    r['parser_metric_correction']={'definition':'Fact rows score context, subject, relation and value. Query rows score only context, subject and relation. V01 accuracy and memory outputs are unchanged.',
        'summary':summary,'source_script':'scripts/recompute_transformer_parser_metrics_v01.py'}
    RAW.write_text(json.dumps(r,indent=2),encoding='utf-8')
    print(json.dumps(r['parser_metric_correction'],indent=2))
if __name__=='__main__':main()
