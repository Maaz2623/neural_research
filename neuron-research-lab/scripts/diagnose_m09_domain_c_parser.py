"""Reproduce parser-only transfer diagnostics for the M09 domain-C gate failure."""
from __future__ import annotations
import argparse, importlib.util, json, random, sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
RUNNER=ROOT/'scripts/run_m09_edrn_byte_lm_v01.py'
FIELDS=('context','subject','relation','value')

def load_runner():
    spec=importlib.util.spec_from_file_location('m09_byte_runner',RUNNER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m09_edrn_byte_lm_v05_cross_domain.json');ap.add_argument('--seed',type=int,default=69201);ap.add_argument('--episodes',type=int,default=6);args=ap.parse_args()
    r=load_runner();cfg=json.loads((ROOT/args.config).read_text(encoding='utf-8-sig'));domain=json.loads((ROOT/cfg['domain_spec']).read_text(encoding='utf-8-sig'))
    r.txt.SUBJECTS[:]=domain['subjects_text'];r.txt.CONTEXTS[:]=domain['contexts_text'];r.txt.RELATIONS[:]=domain['relations_text'];r.txt.VALUES[:]=domain['values_by_relation']
    if cfg.get('heldout_template_variant')=='fieldnotes_v03':
        r.txt.FACT_HELDOUT=[lambda c,s,rel,v:f'field note [{c}] :: {s} -> {rel} = {v}.',lambda c,s,rel,v:f'{v} corresponds to {rel} for {s} at {c}.']
        r.txt.QUERY_HELDOUT=[lambda c,s,rel:f'from the {c} index, return the {rel} belonging to {s}.',lambda c,s,rel:f'what entry for {s} is stored under {rel} at {c}?']
    elif cfg.get('heldout_template_variant')=='fieldnotes_v04':
        r.txt.FACT_HELDOUT=[lambda c,s,rel,v:f'{c} docket: {s} // classification {rel} — {v}.',lambda c,s,rel,v:f'{s} reports {v} as {rel} within {c}.']
        r.txt.QUERY_HELDOUT=[lambda c,s,rel:f'{c} index: retrieve {rel} linked with {s}.',lambda c,s,rel:f'for {s}, what value is registered for {rel} at {c}?']
    r.configure_parser_augmentation(cfg)
    r.txt.configure_base();vocab=r.txt.make_vocab(domain);torch.set_num_threads(cfg['cpu_threads'])
    pcfg={**domain,'train_parser_examples':cfg['train_parser_examples'],'parser_epochs':cfg['parser_epochs'],'batch_size':cfg['parser_batch_size'],'learning_rate':cfg['parser_learning_rate']}
    parser,elapsed,losses,_=r.txt.base.train_parser(pcfg,vocab,args.seed,torch.device('cpu'))
    counts=np.zeros((4,2),dtype=np.int64);kinds={'observe':np.zeros((4,2),dtype=np.int64),'query':np.zeros((4,2),dtype=np.int64)}
    for epi in range(args.episodes):
        events,queries=r.txt.generate_episode(cfg,args.seed+200000,epi,cfg['noise_rates']);all_events=events+queries
        texts=[r.txt.utterance(e,None,random.Random(args.seed*1009+epi+i),True) for i,e in enumerate(all_events)]
        preds=r.parser_predictions(parser,texts,vocab);labels=[r.txt.base.labels(e) for e in all_events]
        for pred,label,event in zip(preds,labels,all_events):
            n=4 if event['kind']=='observe' else 3
            for j in range(n):
                counts[j,1]+=1;counts[j,0]+=int(pred[j]==label[j]);kinds[event['kind']][j,1]+=1;kinds[event['kind']][j,0]+=int(pred[j]==label[j])
    result={'experiment':'M09-EDRN-BYTE-LM-V05-CROSS-DOMAIN','diagnostic':'parser only; memory metrics excluded because the predeclared mean parser threshold is 95%','seed':args.seed,'episodes':args.episodes,'domain':cfg['domain_spec'],'heldout_template_variant':cfg['heldout_template_variant'],'parser_training_seconds':elapsed,'training_loss_by_epoch':losses,'field_accuracy':{FIELDS[j]:float(counts[j,0]/counts[j,1]) for j in range(4)},'overall_field_accuracy':float(counts[:,0].sum()/counts[:,1].sum()),'by_event_kind':{kind:{FIELDS[j]:None if arr[j,1]==0 else float(arr[j,0]/arr[j,1]) for j in range(4)} for kind,arr in kinds.items()},'software':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'device':'cpu'}}
    raw=ROOT/'results/raw'/f'M09-EDRN-PARSER-TRANSFER-DIAGNOSTIC_seed{args.seed}.json';raw.parent.mkdir(parents=True,exist_ok=True);raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('RAW_RESULT='+str(raw))

if __name__=='__main__':main()
