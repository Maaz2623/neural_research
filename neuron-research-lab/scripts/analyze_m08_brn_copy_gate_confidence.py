"""Replay copy-path test streams to audit BRN posterior confidence calibration.

No models are retrained. This reconstructs each BRN memory and the exact
held-out query sample, then verifies predictions against preserved raw runs.
"""
from __future__ import annotations
import importlib.util, json, random, statistics, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('bridge_v02',ROOT/'scripts/run_m08_brn_language_bridge_v02.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
RUNS=[ROOT/'results/raw/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE_20261203_182146.json',ROOT/'results/raw/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM_20261203_182638.json']

def main():
    rows=[];verified=[]
    for run_path in RUNS:
        result=json.loads(run_path.read_text(encoding='utf-8'));cfg=result['config']
        for seed in cfg['seeds']:
            for episode in range(cfg['test_episodes']):
                qseed=seed+200000;evd,allq=b.m.generate_episode(cfg,qseed,episode,cfg['noise_rates']);events=[(int(e['context']),int(e['subject']),int(e['relation']),int(e['value'])) for e in evd]
                rng=random.Random(seed*902117+episode+200000);queries=rng.sample(allq,cfg['test_queries_per_episode'])
                mem=b.AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step'])
                for i,(c,s,r,v) in enumerate(events):mem.step({'kind':'observe','context':c,'subject':s,'relation':r,'value':v},i)
                expected=[e for e in result['episodes'] if e['seed']==seed and e['episode']==episode and e['system'] in ('brn','brn_gated')]
                actual=[e for e in expected if e['system']=='brn_gated']
                if len(actual)!=len(queries):raise AssertionError('raw held-out query count mismatch')
                replay_matches=[]
                for j,q in enumerate(queries):
                    event={'kind':'query','context':int(q['context']),'subject':int(q['subject']),'relation':int(q['relation'])};prediction=mem.step(event,len(events)+j);idx=mem._index(event)
                    if prediction is None:confidence=0.
                    elif prediction+1==mem.top1[idx]:confidence=float(mem.p1[idx])
                    elif prediction+1==mem.top2[idx]:confidence=float(mem.p2[idx])
                    else:confidence=float(mem._per_residual(idx))
                    target=int(q['target']);replay_matches.append(int(prediction==actual[j]['memory_prediction']));rows.append({'seed':seed,'episode':episode,'query':j,'prediction':int(prediction) if prediction is not None else None,'target':target,'confidence':confidence,'correct':int(prediction==target)})
                verified.append({'seed':seed,'episode':episode,'replay_exact_match':float(statistics.mean(replay_matches)),'replayed_retrieval_accuracy':float(statistics.mean(r['correct'] for r in rows if r['seed']==seed and r['episode']==episode)),'recorded_gated_decoder_accuracy':float(statistics.mean(e['correct'] for e in actual))})
    conf=[r['confidence'] for r in rows];hit=[r['correct'] for r in rows];bins=[]
    for k in range(10):
        part=[r for r in rows if k/10<=r['confidence']<(k+1)/10 or (k==9 and r['confidence']==1.)]
        if part:bins.append({'lower':k/10,'upper':(k+1)/10,'n':len(part),'mean_confidence':statistics.mean(r['confidence'] for r in part),'retrieval_accuracy':statistics.mean(r['correct'] for r in part)})
    ece=sum(x['n']/len(rows)*abs(x['mean_confidence']-x['retrieval_accuracy']) for x in bins)
    out={'source_runs':[p.relative_to(ROOT).as_posix() for p in RUNS],'n_queries':len(rows),'overall_retrieval_accuracy':statistics.mean(hit),'mean_top_value_confidence':statistics.mean(conf),'binary_ece_by_decile':ece,'bins':bins,'conditional_decoder_use':{},'replay_match_check':{'episodes':len(verified),'mean_exact_prediction_match':statistics.mean(x['replay_exact_match'] for x in verified),'mean_replayed_retrieval_accuracy':statistics.mean(x['replayed_retrieval_accuracy'] for x in verified),'mean_recorded_gated_decoder_accuracy':statistics.mean(x['recorded_gated_decoder_accuracy'] for x in verified)},'queries':rows}
    for label,gate in [('brn_gated',True),('brn_plain',False)]:
        rawrows=[]
        for p in RUNS:
            rr=json.loads(p.read_text(encoding='utf-8'))['episodes'];rawrows.extend(e for e in rr if e['system']==('brn_gated' if gate else 'brn'))
        correctmem=sum(e['memory_prediction']==e['target'] for e in rawrows);wrongmem=len(rawrows)-correctmem
        out['conditional_decoder_use'][label]={'retrieval_accuracy':correctmem/len(rawrows),'answer_accuracy_given_correct_retrieval':sum(e['correct'] for e in rawrows if e['memory_prediction']==e['target'])/max(1,correctmem),'answer_accuracy_given_wrong_retrieval':sum(e['correct'] for e in rawrows if e['memory_prediction']!=e['target'])/max(1,wrongmem)}
    rawlw=[]
    for p in RUNS:
        rr=json.loads(p.read_text(encoding='utf-8'))['episodes'];rawlw.extend(e for e in rr if e['system']=='last_write_gated')
    lwgood=sum(e['memory_prediction']==e['target'] for e in rawlw);lwbad=len(rawlw)-lwgood
    out['conditional_decoder_use']['last_write_gated']={'retrieval_accuracy':lwgood/len(rawlw),'answer_accuracy_given_correct_retrieval':sum(e['correct'] for e in rawlw if e['memory_prediction']==e['target'])/max(1,lwgood),'answer_accuracy_given_wrong_retrieval':sum(e['correct'] for e in rawlw if e['memory_prediction']!=e['target'])/max(1,lwbad)}
    dest=ROOT/'results/processed/M08-BRN-COPY-GATE-CONFIDENCE-DIAGNOSTIC.json';dest.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k!='queries'},indent=2))
if __name__=='__main__':main()
