"""Integrate learned value-span extraction with causal raw-byte memories."""
from __future__ import annotations
import importlib.util, json, random, statistics, sys, time
from datetime import datetime
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('span',ROOT/'scripts/run_m13_factorized_span_copy_v01.py')
span=importlib.util.module_from_spec(spec);sys.modules['span']=span;spec.loader.exec_module(span)
SEEDS=[73601,73607,73613]
TRAIN_VALUES=sorted(span.TRAIN); TEST_VALUES=sorted(span.TEST)

class Memory:
    def __init__(self,confirm=False): self.state={};self.pending={};self.confirm=confirm
    def observe(self,k,v):
        if not self.confirm or k not in self.state or self.state[k]==v:
            self.state[k]=v;self.pending.pop(k,None);return
        if self.pending.get(k)==v: self.state[k]=v;self.pending.pop(k,None)
        else: self.pending[k]=v
    def query(self,k): return self.state.get(k)
    def nbytes(self): return sum(len(str(k))+len(v) for k,v in self.state.items())+sum(len(str(k))+len(v) for k,v in self.pending.items())

def run_seed(seed):
    model,train_seconds=span.train(seed)
    rng=random.Random(seed+191);truth=[rng.choice(TRAIN_VALUES) for _ in range(48)];held={i for i in range(48) if i%2==1}
    for k in held: truth[k]=rng.choice(TEST_VALUES)
    revisions=set(rng.sample(range(48),9));noise=set(rng.sample([k for k in range(48) if k not in revisions],5))
    final=list(truth);events=[]
    for k,v in enumerate(truth): events += [(k,v),(k,v)]
    for k in sorted(revisions):
        v=rng.choice(TEST_VALUES if k in held else TRAIN_VALUES);final[k]=v;events += [(k,v),(k,v)]
    for k in sorted(noise):
        v=rng.choice(TEST_VALUES if k in held else TRAIN_VALUES)+'-noise';events.append((k,v))
    learned_last=Memory();learned_confirm=Memory(True);oracle_last=Memory();oracle_confirm=Memory(True)
    parser_exact=0;span_rows=[];t0=time.perf_counter()
    for k,v in events:
        text,_,_=span.make(rng,k,v);_,_,pred=span.extract(model,text);gold=v.encode();parser_exact+=int(pred==gold)
        learned_last.observe(k,pred);learned_confirm.observe(k,pred)
        oracle_last.observe(k,gold);oracle_confirm.observe(k,gold)
        span_rows.append({'slot':k,'target':v,'prediction':pred.decode('utf-8','replace'),'exact':pred==gold,'event_type':'noise' if v.endswith('-noise') else ('revision' if k in revisions and v==final[k] and v!=truth[k] else 'truth')})
    evals=[]
    vocab=set(TRAIN_VALUES)
    for k,v in enumerate(final):
        target=v.encode();evals.append({'slot':k,'split':'unseen_combination' if k in held else 'seen_combination','fixed_id_exact':v in vocab and True,'learned_last_exact':learned_last.query(k)==target,'learned_confirm_exact':learned_confirm.query(k)==target,'oracle_last_exact':oracle_last.query(k)==target,'oracle_confirm_exact':oracle_confirm.query(k)==target,'last_prediction':(learned_last.query(k) or b'').decode('utf-8','replace'),'confirm_prediction':(learned_confirm.query(k) or b'').decode('utf-8','replace')})
    # The fixed-ID score is a strict held-out-vocabulary lookup; seen entries are always representable.
    for row,v in zip(evals,final): row['fixed_id_exact']=v in vocab
    return {'seed':seed,'span_model_training_seconds':train_seconds,'integration_seconds':time.perf_counter()-t0,'parameters':sum(p.numel() for p in model.parameters()),'events':len(events),'revisions':len(revisions),'isolated_noise_writes':len(noise),'parser_exact':parser_exact/len(events),'event_examples':span_rows,'slots':evals,'state_bytes':{'learned_last':learned_last.nbytes(),'learned_confirm':learned_confirm.nbytes(),'oracle_last':oracle_last.nbytes(),'oracle_confirm':oracle_confirm.nbytes()}}

def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1);runs=[]
    for seed in SEEDS:
        runs.append(run_seed(seed));print(f'completed seed {seed}',flush=True)
    summary={}
    for split in ('seen_combination','unseen_combination','all'):
        summary[split]={}
        for metric in ('fixed_id_exact','learned_last_exact','learned_confirm_exact','oracle_last_exact','oracle_confirm_exact'):
            per=[]
            for r in runs:
                rows=r['slots'] if split=='all' else [x for x in r['slots'] if x['split']==split]
                per.append(sum(x[metric] for x in rows)/len(rows))
            summary[split][metric]={'mean':statistics.mean(per),'sd':statistics.stdev(per),'per_seed':per}
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');exp='M13-FACTORIZED-PAYLOAD-MEMORY-V01';stem=f'{exp}_{stamp}'
    raw={'experiment_id':exp,'timestamp':stamp,'seeds':SEEDS,'hypothesis':'A learned factorized span parser with deterministic copying will preserve enough unseen value payloads for relational retrieval under repeated revisions and isolated noisy writes.','protocol':{'slots':48,'held_out_combinations':len(TEST_VALUES),'templates':span.TEMPLATES,'train_examples_per_seed':1200,'epochs':16,'revisions':9,'revision_observations':2,'isolated_noise_writes':5,'key':'oracle controlled','query':'oracle slot key; payload retrieval evaluated directly','memory_policies':['learned parse + last write','learned parse + two-confirmation','oracle span + last write','oracle span + two-confirmation','fixed categorical ID']},'runs':runs,'summary':summary}
    (ROOT/'results/raw'/f'{stem}.json').write_text(json.dumps(raw,indent=2),encoding='utf-8')
    p=ROOT/'experiments/milestone_08'/f'{stem}.md'; lines=[f'# {exp}','','- Seeds: '+str(SEEDS)+f'; timestamp: {stamp}; CPU PyTorch {torch.__version__}.','- Question: does learned factorized span extraction retain enough raw bytes for useful relational retrieval when facts include revisions and isolated noise?','- 48 slots/seed; half use unseen lexical combinations; six familiar templates; 9 confirmed revisions (two observations each) and 5 isolated conflicting writes. Entity key and retrieval query are oracle-controlled to isolate value extraction and memory update.','- The parser predicts start/end positions, then copies the source span. It is trained on 18 combinations, evaluated on 18 unseen combinations. No natural language or neural decoder.','','## Exact final retrieval (mean ± SD across three seed rates)','','| Split | Fixed ID | Learned span + last-write | Learned span + confirmation | Oracle span + last-write | Oracle span + confirmation |','|---|---:|---:|---:|---:|---:|']
    for split,label in [('seen_combination','Seen'),('unseen_combination','Unseen'),('all','All')]:
        s=summary[split];lines.append('| '+label+' | '+' | '.join(f"{s[m]['mean']*100:.1f} ± {s[m]['sd']*100:.1f}%" for m in ('fixed_id_exact','learned_last_exact','learned_confirm_exact','oracle_last_exact','oracle_confirm_exact'))+' |')
    lines += ['','## Interpretation','','The oracle-span columns isolate memory-policy limits; learned-span columns include boundary mistakes. Revisions and noise can collide on a slot, so report per-slot event labels in raw data and interpret policy outcomes accordingly. Fixed-ID lookup cannot encode held-out combinations. Results are a controlled memory-interface diagnostic, not language modeling or an established-baseline victory.','',f"Mean parser exactness over all write events: {statistics.mean(r['parser_exact'] for r in runs)*100:.1f}%. Mean span-model training duration: {statistics.mean(r['span_model_training_seconds'] for r in runs):.1f}s/seed; model has {runs[0]['parameters']} parameters. Runtime excludes Python startup. State byte values are raw payload estimates and omit Python/container overhead.",'','## Decision and next experiment','','If exact retrieval remains high, test learned key extraction jointly with span extraction; if memory errors dominate, analyze revision/noise ordering and boundary failures before scaling. Even a positive result does not establish language generation. Roadmap remains 41.5% complete; 58.5% remains.','','## Artifacts','',f'- Raw per-write/per-slot results: `results/raw/{stem}.json`',f'- Runner: `scripts/run_m13_factorized_payload_memory_v01.py`','']
    p.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'report':str(p),'summary':summary},indent=2))
if __name__=='__main__':main()
