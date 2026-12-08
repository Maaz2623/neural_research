"""Shared-parser evaluation of provenance-aware EDRN V0.5."""
from __future__ import annotations
import argparse,csv,importlib.util,json,platform,random,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
txt=load('m09_provenance_text',ROOT/'scripts/run_m09_brn_text_relation_memory_v01.py')
mem=load('event_driven_relational_v02',ROOT/'architectures/experimental/event_driven_relational_v02.py')
edrn5=load('event_driven_relational_v05',ROOT/'architectures/experimental/event_driven_relational_v05_provenance.py')
MODELS=('last_write','brn_v11','edrn_v04','edrn_v05')
def stats(x):return {'mean':float(np.mean(x)),'sd':float(np.std(x,ddof=1)) if len(x)>1 else 0.,'per_seed':[float(v) for v in x]}
def setup_domain(d):
    txt.SUBJECTS[:]=d['subjects_text'];txt.CONTEXTS[:]=d['contexts_text'];txt.RELATIONS[:]=d['relations_text'];txt.VALUES[:]=d['values_by_relation'];txt.configure_base()
def fit_parser(c,d,seed):
    vocab=txt.make_vocab(d);p,sec,losses,_=txt.base.train_parser({'contexts':c['contexts'],'subjects':c['subjects'],'relations':c['relations'],'values':c['values'],'train_parser_examples':c['parser_train_examples'],'parser_epochs':c['parser_epochs'],'batch_size':c['parser_batch_size'],'learning_rate':c['parser_learning_rate']},vocab,seed,torch.device('cpu'));return p,vocab,sec,losses
def create_models(c):
    return {'last_write':txt.base.LastWriteRelationalMemory(),
      'brn_v11':mem.AdaptiveSparseBayesianRelationalNeuronV11(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability_model'],c['adaptive_noise_initial'],c['adaptive_noise_rate_step']),
      'edrn_v04':mem.EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],c['edrn_support_threshold'],c['edrn_evidence_window']),
      'edrn_v05':edrn5.ProvenanceEventDrivenRelationalNeuronV05(c['contexts'],c['subjects'],c['relations'],c['edrn_evidence_window'],True)}
def ev(k,v,source,trusted=False):return {'kind':'observe','context':k[0],'subject':k[1],'relation':k[2],'value':v,'source_id':source,'trusted':trusted}
def utter(e,rng):return {'event':e,'text':txt.utterance(e,None,rng)}
def make_stream(seed,c,protocol):
    rng=random.Random(seed*751+sum(map(ord,protocol['name'])));keys=[(a,b,d) for a in range(c['contexts']) for b in range(c['subjects']) for d in range(c['relations'])]
    truth={k:k[2]*16+rng.randrange(16) for k in keys};nrev=max(1,round(len(keys)*c['revision_fraction']));revised=set(rng.sample(keys,nrev));noise_keys=set(rng.sample([k for k in keys if k not in revised],max(1,round(len(keys)*c['noise_fraction']))))
    new={k:rng.choice([v for v in range(k[2]*16,(k[2]+1)*16) if v!=truth[k]]) for k in revised};bad={k:rng.choice([v for v in range(k[2]*16,(k[2]+1)*16) if v!=truth[k]]) for k in noise_keys}
    base=[utter(ev(k,v,10),rng) for k,v in truth.items()];rng.shuffle(base)
    up=[];delayed_a=[];delayed_b=[];fill=[]
    mode=protocol['revision_mode']
    for k,v in new.items():
        if mode=='single':seq=[ev(k,v,21)]
        elif mode=='same_source_pair':seq=[ev(k,v,21),ev(k,v,21)]
        elif mode=='independent_pair':seq=[ev(k,v,21),ev(k,v,22)]
        elif mode=='delayed_pair':delayed_a.append(utter(ev(k,v,21),rng));delayed_b.append(utter(ev(k,v,22),rng));continue
        elif mode=='trusted_single':seq=[ev(k,v,21,True)]
        else:raise ValueError(mode)
        up.extend(utter(x,rng) for x in seq)
    nmode=protocol['noise_mode']
    for k in noise_keys:
        val=bad[k]
        if nmode=='single':seq=[ev(k,val,31)]
        elif nmode=='same_source_burst':seq=[ev(k,val,31),ev(k,val,31)]
        elif nmode=='independent_burst':seq=[ev(k,val,31),ev(k,val,32)]
        else:raise ValueError(nmode)
        up.extend(utter(x,rng) for x in seq)
    rng.shuffle(up)
    if mode=='delayed_pair':
        filler_keys=[k for k in keys if k not in revised and k not in noise_keys]
        fill=[utter(ev(k,truth[k],40),rng) for k in filler_keys];rng.shuffle(fill)
    final=dict(truth);final.update(new)
    return keys,base,up,delayed_a,fill,delayed_b,truth,final,revised,noise_keys,bad,new
def parse_rows(parser,rows,vocab):return txt.base.parse_neural_batch(parser,[x['text'] for x in rows],vocab,torch.device('cpu'))
def apply_batch(models,steps,rows,preds):
    timing={m:0. for m in models}
    for row,p in zip(rows,preds):
        gold=row['event'];e={'kind':'observe','context':int(p[0]),'subject':int(p[1]),'relation':int(p[2]),'value':int(p[3]),'source_id':gold.get('source_id',0),'trusted':bool(gold.get('trusted',False))}
        for name,m in models.items():
            t=time.perf_counter()
            if name=='last_write':m.observe(e)
            else:m.step(e,steps[name])
            timing[name]+=time.perf_counter()-t;steps[name]+=1
    return timing
def score(models,steps,parser,vocab,keys,target,revised,noises,bad,seed,rng):
    qr=[utter({'kind':'query','context':k[0],'subject':k[1],'relation':k[2]},rng) for k in keys];preds=parse_rows(parser,qr,vocab)
    parse_ok=sum(tuple(p[:3])==k for p,k in zip(preds,keys));rows={}
    for name,m in models.items():
        t=time.perf_counter();ok=revok=stableok=noise_reject=false_noise=0
        for row,p,k in zip(qr,preds,keys):
            q={'kind':'query','context':int(p[0]),'subject':int(p[1]),'relation':int(p[2])};ans=m.query(q) if name=='last_write' else m.step(q,steps[name]);steps[name]+=1
            hit=ans==target[k];ok+=int(hit)
            if k in revised:revok+=int(hit)
            else:stableok+=int(hit)
            if k in noises:
                rejected=ans!=bad[k];noise_reject+=int(rejected);false_noise+=int(not rejected)
        rows[name]={'accuracy':ok/len(keys),'revision_accuracy':revok/max(1,len(revised)),'stable_accuracy':stableok/max(1,len(keys)-len(revised)),'noise_rejection':noise_reject/max(1,len(noises)),'noise_answer_rate':false_noise/max(1,len(noises)),'state_bytes':int(m.state_bytes_estimate()),'read_seconds':time.perf_counter()-t,'query_parse_accuracy':parse_ok/len(keys)}
    return rows,parse_ok/len(keys)
def run_one(seed,protocol,c,parser,vocab):
    keys,base,up,da,fill,db,initial,final,revised,noises,bad,new=make_stream(seed,c,protocol);models=create_models(c);steps={m:0 for m in models}
    bpred=parse_rows(parser,base,vocab);parse_num=parse_total=0
    for r,p in zip(base,bpred):parse_num+=sum(int(a==b) for a,b in zip(p,[r['event'][x] for x in ('context','subject','relation','value')]));parse_total+=4
    upd0=apply_batch(models,steps,base,bpred)
    if protocol['revision_mode']=='delayed_pair':
        pa=parse_rows(parser,da,vocab);parse_num+=sum(sum(int(a==b) for a,b in zip(p,[r['event'][x] for x in ('context','subject','relation','value')])) for r,p in zip(da,pa));parse_total+=4*len(da);ta=apply_batch(models,steps,da,pa)
        if up:
            pu=parse_rows(parser,up,vocab);parse_num+=sum(sum(int(a==b) for a,b in zip(p,[r['event'][x] for x in ('context','subject','relation','value')])) for r,p in zip(up,pu));parse_total+=4*len(up);tu=apply_batch(models,steps,up,pu)
        else:tu={m:0. for m in models}
        if fill:
            pf=parse_rows(parser,fill,vocab);parse_num+=sum(sum(int(a==b) for a,b in zip(p,[r['event'][x] for x in ('context','subject','relation','value')])) for r,p in zip(fill,pf));parse_total+=4*len(fill);tf=apply_batch(models,steps,fill,pf)
        else:tf={m:0. for m in models}
        pb=parse_rows(parser,db,vocab);parse_num+=sum(sum(int(a==b) for a,b in zip(p,[r['event'][x] for x in ('context','subject','relation','value')])) for r,p in zip(db,pb));parse_total+=4*len(db);tb=apply_batch(models,steps,db,pb)
        update={m:ta[m]+tu[m]+tf[m]+tb[m] for m in models}
    else:
        pu=parse_rows(parser,up,vocab);parse_num+=sum(sum(int(a==b) for a,b in zip(p,[r['event'][x] for x in ('context','subject','relation','value')])) for r,p in zip(up,pu));parse_total+=4*len(up);tu=apply_batch(models,steps,up,pu);update={m:tu[m] for m in models}
    rng=random.Random(seed+991);scores,query_parse=score(models,steps,parser,vocab,keys,final,revised,noises,bad,seed,rng)
    for m in scores:scores[m].update({'update_seconds':update[m],'parser_accuracy':parse_num/max(1,parse_total),'parser_training_seconds':0.})
    return scores,parse_num/max(1,parse_total)
def summarise(runs,seeds,protocols):
    out={}
    for p in protocols:
        out[p['name']]={}
        for m in MODELS:
            metrics={}
            for key in ('accuracy','revision_accuracy','stable_accuracy','noise_rejection','noise_answer_rate','state_bytes','update_seconds','read_seconds','parser_accuracy'):
                vals=[]
                for sd in seeds:vals.append(next(x[key] for x in runs if x['seed']==sd and x['protocol']==p['name'] and x['model']==m))
                metrics[key]=stats(vals)
            out[p['name']][m]=metrics
        deltas=[]
        for sd in seeds:
            v5=next(x['revision_accuracy'] for x in runs if x['seed']==sd and x['protocol']==p['name'] and x['model']=='edrn_v05');v4=next(x['revision_accuracy'] for x in runs if x['seed']==sd and x['protocol']==p['name'] and x['model']=='edrn_v04');deltas.append(v5-v4)
        out[p['name']]['revision_v05_minus_v04']=stats(deltas)
    return out
def write_report(o,raw):
    stem=f"{o['experiment_id']}_{o['timestamp']}";protos=[p['name'] for p in o['config']['protocols']];summ=o['summary'];colors={'last_write':'#697e94','brn_v11':'#27768c','edrn_v04':'#be7849','edrn_v05':'#705b9a'}
    svg=[];left=105;top=72;cw=220;h=265
    for i,pn in enumerate(protos):
        x=left+i*cw;svg.append(f'<text x="{x+10}" y="50" font-size="11">{pn.replace("_"," ")}</text>')
        for yv in (0,.25,.5,.75,1):
            y=top+h*(1-yv);svg.append(f'<line x1="{x}" y1="{y:.1f}" x2="{x+190}" y2="{y:.1f}" stroke="#ddd"/><text x="{x-35}" y="{y+3:.1f}" font-size="9">{yv:.2f}</text>')
        for j,m in enumerate(MODELS):
            val=summ[pn][m]['accuracy']['mean'];bx=x+15+j*44;bh=val*h;by=top+h-bh;svg.append(f'<rect x="{bx}" y="{by:.1f}" width="32" height="{bh:.1f}" fill="{colors[m]}"/><text x="{bx-1}" y="{by-4:.1f}" font-size="8">{val*100:.0f}%</text><text x="{bx}" y="{top+h+14}" font-size="8">{m}</text>')
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.parent.mkdir(parents=True,exist_ok=True);graph.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1450" height="410"><rect width="100%" height="100%" fill="white"/><text x="18" y="24" font-size="18">Provenance-aware relational update comparison</text><text x="12" y="225" font-size="11" transform="rotate(-90 12 225)">Final exact query accuracy</text>{"".join(svg)}<text x="18" y="395" font-size="10">Five paired seeds. Trusted-source behavior uses explicit provenance metadata.</text></svg>',encoding='utf-8')
    rows=[];effects=[]
    for p in protos:
        for m in MODELS:
            s=summ[p][m];rows.append(f"| {p} | {m} | {s['accuracy']['mean']:.3f} ± {s['accuracy']['sd']:.3f} | {s['revision_accuracy']['mean']:.3f} | {s['stable_accuracy']['mean']:.3f} | {s['noise_rejection']['mean']:.3f} | {s['state_bytes']['mean']:.0f} | {s['update_seconds']['mean']:.4f} | {s['read_seconds']['mean']:.4f} |")
        d=summ[p]['revision_v05_minus_v04'];effects.append(f"- **{p}:** V0.5−V0.4 revised-key accuracy {d['mean']*100:+.2f} ± {d['sd']*100:.2f} pp; {sum(x>0 for x in d['per_seed'])}/5 positive seeds.")
    gate=o['criterion_met']
    text=f'''# {o['experiment_id']} — provenance-aware EDRN V0.5

- **Research question:** {o['config']['research_question']}
- **Hypothesis:** {o['config']['hypothesis']}
- **Predeclared criterion:** {o['config']['primary_success_criterion']}
- **Seeds:** {o['config']['seeds']}; four paired systems receive identical utterances and parser predictions per seed.
- **Task:** one initial fact per key, then a held-out update transaction over 144 keys; 20% changed keys and 10% corrupted keys. Metrics are exact query accuracy after that transaction.
- **Parser:** controlled text parser trained on 20,000 examples for 10 epochs; {o['parser_runs'][0]['parameters']:,} trainable parameters; training time {np.mean([x['training_seconds'] for x in o['parser_runs']]):.1f} ± {np.std([x['training_seconds'] for x in o['parser_runs']],ddof=1):.1f} s/seed; mean event-field accuracy {o['parser_accuracy']['mean']*100:.2f}% ± {o['parser_accuracy']['sd']*100:.2f}%.
- **Provenance contract:** `source_id` and `trusted` are supplied out-of-band. The parser does not infer them. V0.5 commits a repeated candidate only after a different source_id corroborates it; an explicitly trusted single observation commits immediately.
- **Models:** exact last-write, adaptive BRN V0.11, packed EDRN V0.4, provenance-aware packed EDRN V0.5.
- **Environment:** CPU {o['environment']['cpu']}, Python {o['environment']['python']}, PyTorch {o['environment']['torch']}, {o['environment']['threads']} threads.

## Results

| Protocol | Model | Exact query accuracy | Revised-key accuracy | Stable-key accuracy | Noise rejection | State B | Update s | Read s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Exact query accuracy by provenance protocol.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)

### Paired revision effects

{chr(10).join(effects)}

**Predeclared criterion met:** {gate}. Same-source repetition, distinct-source corroboration, delayed corroboration, trusted one-shot changes, and coordinated independent-source noise are separate because the expected behavior differs. If independent sources collude or share the same error, provenance alone cannot establish truth; the independent-source-noise protocol is a deliberate limitation control.

## Interpretation and limits

This is controlled synthetic fact memory, not free-form generation or language-model superiority. Source and trust labels are assumed available externally; no experiment here demonstrates source attribution from language. Only one update transaction is performed per episode, so it tests the update rule rather than long-run adaptation. Memory sizes are implementation estimates and CPU timings are hardware-specific. Parser and memory costs are reported separately in the raw record.

## Reproduction

- Config: `experiment_configs/m03_edrn_provenance_v01.json`
- Runner: `scripts/run_m03_edrn_provenance_v01.py`
- Raw results: `results/raw/{raw.name}`
- Command: `.venv\\Scripts\\python.exe scripts\\run_m03_edrn_provenance_v01.py`
'''
    rep=ROOT/'experiments/milestone_03'/f'{stem}.md';rep.parent.mkdir(parents=True,exist_ok=True);rep.write_text(text,encoding='utf-8')
    board=ROOT/'results/leaderboard'/('edrn_provenance_pilot.csv' if o['pilot_only'] else 'edrn_provenance.csv');board.parent.mkdir(parents=True,exist_ok=True)
    with board.open('w',newline='',encoding='utf-8') as f:
        fields=['experiment','protocol','model','accuracy_mean','accuracy_sd','revision_accuracy','stable_accuracy','noise_rejection','state_bytes','update_seconds','read_seconds'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for p in protos:
            for m in MODELS:
                s=summ[p][m];w.writerow({'experiment':o['experiment_id'],'protocol':p,'model':m,'accuracy_mean':s['accuracy']['mean'],'accuracy_sd':s['accuracy']['sd'],'revision_accuracy':s['revision_accuracy']['mean'],'stable_accuracy':s['stable_accuracy']['mean'],'noise_rejection':s['noise_rejection']['mean'],'state_bytes':s['state_bytes']['mean'],'update_seconds':s['update_seconds']['mean'],'read_seconds':s['read_seconds']['mean']})
    print('REPORT='+str(rep));print('PLOT='+str(graph));print('LEADERBOARD='+str(board));print('RAW='+str(raw))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_edrn_provenance_v01.json');ap.add_argument('--pilot',action='store_true');a=ap.parse_args();p=Path(a.config);p=p if p.is_absolute() else ROOT/p;c=json.loads(p.read_text(encoding='utf-8-sig'));d=json.loads((ROOT/c['domain_spec']).read_text(encoding='utf-8-sig'))
    if a.pilot:c.update({'seeds':[65003],'parser_train_examples':256,'parser_epochs':1})
    c.update({'contexts':d['contexts'],'subjects':d['subjects'],'relations':d['relations'],'values':d['values']});torch.set_num_threads(c['torch_threads']);torch.set_num_interop_threads(1);setup_domain(d)
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');runs=[];prs=[]
    for seed in c['seeds']:
        parser,vocab,pt,loss=fit_parser(c,d,seed)
        for pr in c['protocols']:
            scores,pa=run_one(seed,pr,c,parser,vocab)
            for model,s in scores.items():runs.append({'seed':seed,'protocol':pr['name'],'model':model,**s})
        prs.append({'seed':seed,'training_seconds':pt,'parameters':sum(x.numel() for x in parser.parameters()),'losses':loss,'accuracy':float(np.mean([x['parser_accuracy'] for x in runs if x['seed']==seed]))})
        partial_dir=ROOT/'results/raw';partial_dir.mkdir(parents=True,exist_ok=True)
        (partial_dir/f"{c['experiment_id']}_PARTIAL_{stamp}.json").write_text(json.dumps({'experiment_id':c['experiment_id'],'timestamp':stamp,'completed_seeds':[x['seed'] for x in prs],'config':c,'parser_runs':prs,'runs':runs},indent=2),encoding='utf-8')
        print(json.dumps({'seed':seed,'parser_accuracy':prs[-1]['accuracy']}),flush=True)
    summary=summarise(runs,c['seeds'],c['protocols']);pacc=stats([x['accuracy'] for x in prs]);gate=all(summary[n]['edrn_v05']['revision_accuracy']['mean']>=.95 for n in ('independent_source_pair','delayed_independent_source','trusted_one_shot')) and summary['same_source_repeats']['edrn_v05']['noise_rejection']['mean']>=.95 and all(summary[n]['revision_v05_minus_v04']['mean']>=-.02 for n in ('independent_source_pair','delayed_independent_source')) and pacc['mean']>=.95
    out={'experiment_id':c['experiment_id']+('-PILOT' if a.pilot else ''),'timestamp':stamp,'config':c,'pilot_only':a.pilot,'environment':{'python':sys.version,'torch':torch.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':c['torch_threads']},'parser_runs':prs,'parser_accuracy':pacc,'runs':runs,'summary':summary,'criterion_met':False if a.pilot else bool(gate)}
    rawdir=ROOT/'results/raw';rawdir.mkdir(parents=True,exist_ok=True);raw=rawdir/f"{out['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8');write_report(out,raw)
if __name__=='__main__':main()
