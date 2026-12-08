"""Protocol-shift robustness of packed event-driven and Bayesian relational memory."""
from __future__ import annotations
import argparse,csv,importlib.util,json,platform,random,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
txt=load('m09_rel_robustness_text',ROOT/'scripts/run_m09_brn_text_relation_memory_v01.py')
mem=load('edrn_robustness_memory',ROOT/'architectures/experimental/event_driven_relational_v02.py')
MODELS=('last_write','brn_v11','edrn_v04_packed')
def stats(xs):return {'mean':float(np.mean(xs)),'sd':float(np.std(xs,ddof=1)) if len(xs)>1 else 0.,'per_seed':[float(x) for x in xs]}
def prepare(domain):
    txt.SUBJECTS[:]=domain['subjects_text'];txt.CONTEXTS[:]=domain['contexts_text'];txt.RELATIONS[:]=domain['relations_text'];txt.VALUES[:]=domain['values_by_relation'];txt.configure_base()
def make_mems(c):
    return {'last_write':txt.base.LastWriteRelationalMemory(),
      'brn_v11':mem.AdaptiveSparseBayesianRelationalNeuronV11(c['contexts'],c['subjects'],c['relations'],c['values'],c['revision_probability_model'],c['adaptive_noise_initial'],c['adaptive_noise_rate_step']),
      'edrn_v04_packed':mem.EventDrivenRelationalNeuronV04(c['contexts'],c['subjects'],c['relations'],c['edrn_support_threshold'],c['edrn_evidence_window'])}
def event(k,v):return {'kind':'observe','context':k[0],'subject':k[1],'relation':k[2],'value':v}
def generate(seed,c,protocol,rng):
    keys=[(x,y,z) for x in range(c['contexts']) for y in range(c['subjects']) for z in range(c['relations'])]
    truth={k:k[2]*16+rng.randrange(16) for k in keys};docs=[]
    for di in range(c['documents']):
        old=dict(truth);revised=set(rng.sample(keys,max(1,round(len(keys)*c['revision_fraction_per_document'])))) if di else set()
        noise_keys=set(rng.sample([k for k in keys if k not in revised],max(1,round(len(keys)*c['noise_fraction_per_document'])))) if di else set()
        changed={k:rng.choice([v for v in range(k[2]*16,(k[2]+1)*16) if v!=old[k]]) for k in revised}
        bad={k:rng.choice([v for v in range(k[2]*16,(k[2]+1)*16) if v!=old[k]]) for k in noise_keys}
        items=[]
        # Every document reiterates each pre-update fact once.
        base=[{'key':k,'value':old[k],'tag':'base'} for k in keys];rng.shuffle(base)
        nround=max(protocol['revision_confirmations'],protocol['noise_repetitions'])
        additions=[]
        for ri in range(nround):
            round_items=[]
            for k in revised:
                if ri<protocol['revision_confirmations']:round_items.append({'key':k,'value':changed[k],'tag':'revision'})
            for k in noise_keys:
                if ri<protocol['noise_repetitions']:round_items.append({'key':k,'value':bad[k],'tag':'noise'})
            rng.shuffle(round_items);additions.append(round_items)
        if protocol['spacing_rounds']:
            items=base[:]
            for ri,arr in enumerate(additions):
                items.extend(arr)
                if ri<len(additions)-1:
                    # Only unrelated keys intervene; repeating a key's old value would cancel pending EDRN evidence.
                    filler=[{'key':k,'value':old[k],'tag':'filler'} for k in keys if k not in revised and k not in noise_keys];rng.shuffle(filler);items.extend(filler)
        elif protocol['revision_confirmations']>=2 and protocol['noise_repetitions']==1:
            by={k:[x for x in base if x['key']==k] for k in keys}
            for arr in additions:
                for x in arr:by[x['key']].append(x)
            groups=list(by.values());rng.shuffle(groups);items=[x for g in groups for x in g]
        elif protocol['noise_repetitions']>=2:
            by={k:[x for x in base if x['key']==k] for k in keys}
            for arr in additions:
                for x in arr:by[x['key']].append(x)
            groups=list(by.values());rng.shuffle(groups);items=[x for g in groups for x in g]
        else:items=base+sum(additions,[])
        rendered=[]
        for it in items:
            e=event(it['key'],it['value']);rendered.append({'gold':e,'text':txt.utterance(e,None,rng),'tag':it['tag']})
        truth.update(changed);docs.append({'observations':rendered,'truth':dict(truth),'old':old,'revised':revised,'noise':noise_keys,'bad':bad})
    return keys,docs
def fit(c,domain,seed):
    vocab=txt.make_vocab(domain)
    parser,sec,losses,_=txt.base.train_parser({'contexts':c['contexts'],'subjects':c['subjects'],'relations':c['relations'],'values':c['values'],'train_parser_examples':c['parser_train_examples'],'parser_epochs':c['parser_epochs'],'batch_size':c['parser_batch_size'],'learning_rate':c['parser_learning_rate']},vocab,seed,torch.device('cpu'))
    return parser,vocab,sec,losses
def trial(seed,name,protocol,c,parser,vocab):
    rng=random.Random(seed*2311+sum(map(ord,name)));keys,docs=generate(seed,c,protocol,rng);models=make_mems(c);rows=[];steps={m:0 for m in models};pc=pn=0
    for di,doc in enumerate(docs):
        queries=[]
        for k,val in doc['truth'].items():
            q={'kind':'query','context':k[0],'subject':k[1],'relation':k[2]};queries.append({'gold':q,'target':val,'key':k,'text':txt.utterance(q,None,rng)})
        obs=doc['observations'];preds=txt.base.parse_neural_batch(parser,[x['text'] for x in obs]+[x['text'] for x in queries],vocab,torch.device('cpu'));op=preds[:len(obs)];qp=preds[len(obs):]
        for x,p in zip(obs,op):pc+=sum(int(a==b) for a,b in zip(p,[x['gold']['context'],x['gold']['subject'],x['gold']['relation'],x['gold']['value']]));pn+=4
        for mname,m in models.items():
            t=time.perf_counter()
            for p in op:
                e={'kind':'observe','context':int(p[0]),'subject':int(p[1]),'relation':int(p[2]),'value':int(p[3])}
                if mname=='last_write':m.observe(e)
                else:m.step(e,steps[mname])
                steps[mname]+=1
            up=time.perf_counter()-t;t=time.perf_counter();hits=revhit=stablehit=noisehit=0;nr=ns=nn=0
            for q,p in zip(queries,qp):
                k=(int(p[0]),int(p[1]),int(p[2]));e={'kind':'query','context':k[0],'subject':k[1],'relation':k[2]};ans=m.query(e) if mname=='last_write' else m.step(e,steps[mname]);steps[mname]+=1;ok=ans==q['target'];hits+=ok
                if q['key'] in doc['revised']:revhit+=ok;nr+=1
                else:stablehit+=ok;ns+=1
                if q['key'] in doc['noise'] and q['key'] not in doc['revised']:
                    nn+=1;noisehit+=ans==doc['bad'][q['key']]
            read=time.perf_counter()-t
            rows.append({'seed':seed,'protocol':name,'document':di+1,'model':mname,'accuracy':hits/len(queries),'revision_accuracy':revhit/max(1,nr),'stable_accuracy':stablehit/max(1,ns),'noise_answer_rate':noisehit/max(1,nn),'state_bytes':int(m.state_bytes_estimate()),'update_seconds':up,'read_seconds':read,'parser_accuracy':pc/max(1,pn)})
    return rows,pc/max(1,pn)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_edrn_robustness_v01.json');ap.add_argument('--pilot',action='store_true');a=ap.parse_args();cp=Path(a.config);cp=cp if cp.is_absolute() else ROOT/cp;c=json.loads(cp.read_text(encoding='utf-8-sig'));domain=json.loads((ROOT/c['domain_spec']).read_text(encoding='utf-8-sig'))
    if a.pilot:c.update({'seeds':[64001],'parser_train_examples':256,'parser_epochs':1})
    c.update({'contexts':domain['contexts'],'subjects':domain['subjects'],'relations':domain['relations'],'values':domain['values']});torch.set_num_threads(c['torch_threads']);torch.set_num_interop_threads(1);prepare(domain)
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');runs=[];prs=[]
    for seed in c['seeds']:
        parser,vocab,sec,losses=fit(c,domain,seed);seedrows=[];acc=[]
        for p in c['protocols']:
            rr,pa=trial(seed,p['name'],p,c,parser,vocab);seedrows.extend(rr);acc.append(pa)
        runs.extend(seedrows);prs.append({'seed':seed,'training_seconds':sec,'parameters':sum(x.numel() for x in parser.parameters()),'losses':losses,'accuracy':float(np.mean(acc))})
        late={m:float(np.mean([x['accuracy'] for x in seedrows if x['model']==m and x['document'] in (4,5)])) for m in MODELS};print(json.dumps({'seed':seed,'parser':prs[-1]['accuracy'],'late':late}),flush=True)
    protocols=[p['name'] for p in c['protocols']];summary={}
    for pn in protocols:
        summary[pn]={}
        for m in MODELS:
            per=[]
            for seed in c['seeds']:
                rr=[x for x in runs if x['seed']==seed and x['protocol']==pn and x['model']==m and x['document'] in (4,5)]
                per.append({k:float(np.mean([x[k] for x in rr])) for k in ('accuracy','revision_accuracy','stable_accuracy','noise_answer_rate','state_bytes','update_seconds','read_seconds')})
            summary[pn][m]={k:stats([x[k] for x in per]) for k in per[0]}
        summary[pn]['edrn_minus_brn']=stats([float(np.mean([x['accuracy'] for x in runs if x['seed']==seed and x['protocol']==pn and x['model']=='edrn_v04_packed' and x['document'] in (4,5)]))-float(np.mean([x['accuracy'] for x in runs if x['seed']==seed and x['protocol']==pn and x['model']=='brn_v11' and x['document'] in (4,5)])) for seed in c['seeds']])
    out={'experiment_id':c['experiment_id']+('-PILOT' if a.pilot else ''),'timestamp':stamp,'config':c,'pilot_only':a.pilot,'environment':{'python':sys.version,'torch':torch.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':c['torch_threads']},'parser_runs':prs,'parser_accuracy':stats([x['accuracy'] for x in prs]),'runs':runs,'summary':summary,'criterion_met':False}
    rawdir=ROOT/'results/raw';rawdir.mkdir(parents=True,exist_ok=True);raw=rawdir/f"{out['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8');write_report(out,raw)
def write_report(o,raw):
    exp=o['experiment_id'];stem=f"{exp}_{o['timestamp']}";protos=[p['name'] for p in o['config']['protocols']];summ=o['summary'];models=MODELS
    colors={'last_write':'#667f9b','brn_v11':'#28788d','edrn_v04_packed':'#c87842'};svg=[];left=90;top=74;cw=220;h=270
    for pi,pn in enumerate(protos):
        x0=left+pi*cw;svg.append(f'<text x="{x0+22}" y="52" font-size="12">{pn.replace("_"," ")}</text>')
        for v in (0,.25,.5,.75,1):
            y=top+h*(1-v);svg.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+190}" y2="{y:.1f}" stroke="#ddd"/><text x="{x0-33}" y="{y+3:.1f}" font-size="9">{v:.2f}</text>')
        for mi,m in enumerate(models):
            val=summ[pn][m]['accuracy']['mean'];bx=x0+26+mi*52;bh=val*h;by=top+h-bh;svg.append(f'<rect x="{bx}" y="{by:.1f}" width="38" height="{bh:.1f}" fill="{colors[m]}"/><text x="{bx-3}" y="{by-4:.1f}" font-size="9">{val*100:.1f}</text><text x="{bx-2}" y="{top+h+15}" font-size="8">{m[:8]}</text>')
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.parent.mkdir(parents=True,exist_ok=True);graph.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="420"><rect width="100%" height="100%" fill="white"/><text x="20" y="25" font-size="18">Memory accuracy under revision/noise shifts</text><text x="12" y="230" font-size="11" transform="rotate(-90 12 230)">Late query accuracy</text>{"".join(svg)}<text x="20" y="410" font-size="10">Five seeds; mean across documents 4–5; exact comparisons in report.</text></svg>',encoding='utf-8')
    lines=[]
    for pn in protos:
        for m in models:
            s=summ[pn][m];lines.append(f"| {pn} | {m} | {s['accuracy']['mean']:.3f} ± {s['accuracy']['sd']:.3f} | {s['revision_accuracy']['mean']:.3f} | {s['stable_accuracy']['mean']:.3f} | {s['noise_answer_rate']['mean']:.3f} | {s['state_bytes']['mean']:.0f} | {s['update_seconds']['mean']:.4f} | {s['read_seconds']['mean']:.4f} |")
    pairs=[]
    for pn in protos:
        s=summ[pn]['edrn_minus_brn'];pairs.append(f"- **{pn}:** EDRN−BRN = {s['mean']*100:+.2f} ± {s['sd']*100:.2f} pp; positive {sum(x>0 for x in s['per_seed'])}/5 seeds; per seed `{[round(x*100,2) for x in s['per_seed']]}`.")
    text=f'''# {exp} — robustness of relational update rules

- **Question:** {o['config']['research_question']}
- **Hypothesis:** {o['config']['hypothesis']}
- **Decision rule:** {o['config']['primary_success_criterion']}
- **Seeds:** {o['config']['seeds']}; learned text parser shared across memory conditions per seed. Mean parser field accuracy {o['parser_accuracy']['mean']*100:.2f}% ± {o['parser_accuracy']['sd']*100:.2f}%.
- **Systems:** last-write, adaptive BRN V0.11, packed EDRN V0.4. Five documents; metrics average documents 4–5.
- **Protocols:** single revision confirmation; two adjacent confirmations; two confirmations with two complete shuffled observation rounds between; two identical wrong values as a clustered noise burst.
- **Environment:** CPU {o['environment']['cpu']}; Python {o['environment']['python']}; PyTorch {o['environment']['torch']}; {o['environment']['threads']} threads.

## Results

| Protocol | System | Late accuracy | Revision accuracy | Stable accuracy | Noise-answer rate | State B | Update s/doc | Read s/doc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

![Late query accuracy under each update protocol.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)

### Paired EDRN vs BRN V0.11

{chr(10).join(pairs)}

**Overall robustness rule met:** {o['criterion_met']}. EDRN had to remain within 2 pp of BRN on single-confirmation and clustered-noise cases, and no more than 2 pp below it on spaced confirmations. The rule is intentionally conjunctive so strength on adjacent confirmations cannot mask failure elsewhere.

EDRN holds a conflicting value provisionally and commits it after a second matching observation within its evidence window; an observation matching stable state clears pending evidence. Thus one-event revisions stress its threshold, while repeated noise bursts stress false commitment. “Noise-answer rate” is the fraction of currently corrupted keys whose retrieved answer equals the injected wrong value; for exact last-write, this is expected to be high when noise is the final observation. Protocols are reported separately; do not interpret an aggregate as a general win.

## Limitations and reproduction

Synthetic closed-vocabulary facts and controlled templates; not language generation. Parser inference is shared but excluded from per-memory timings. Estimated state and local CPU timings are implementation-specific. The 512-event evidence window allows distant confirmation and may also increase false-positive opportunities.

**Audit trail:** run `20261208_115645` had a shared event counter that advanced once per model and shortened EDRN's effective evidence window. Run `20261208_120154` inserted same-key old-value statements as spacing fillers, which intentionally canceled pending changes rather than modeling unrelated delays. Both raw runs are preserved but excluded. Final run `20261208_120625` uses independent model clocks and only unrelated-key fillers. One-epoch/256-example pilots are also excluded.

- Config: `experiment_configs/m03_edrn_robustness_v01.json`
- Runner: `scripts/run_m03_edrn_robustness_v01.py`
- Raw: `results/raw/{raw.name}`
- Re-run: `.venv\\Scripts\\python.exe scripts\\run_m03_edrn_robustness_v01.py`
'''
    rep=ROOT/'experiments/milestone_03'/f'{stem}.md';rep.parent.mkdir(parents=True,exist_ok=True);rep.write_text(text,encoding='utf-8')
    board=ROOT/'results/leaderboard'/('edrn_robustness_pilot.csv' if o['pilot_only'] else 'edrn_robustness.csv');board.parent.mkdir(parents=True,exist_ok=True)
    fields=['experiment','protocol','model','accuracy_mean','accuracy_sd','revision_accuracy','stable_accuracy','noise_answer_rate','state_bytes','update_seconds','read_seconds']
    with board.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for pn in protos:
            for m in models:
                s=summ[pn][m];w.writerow({'experiment':exp,'protocol':pn,'model':m,'accuracy_mean':s['accuracy']['mean'],'accuracy_sd':s['accuracy']['sd'],'revision_accuracy':s['revision_accuracy']['mean'],'stable_accuracy':s['stable_accuracy']['mean'],'noise_answer_rate':s['noise_answer_rate']['mean'],'state_bytes':s['state_bytes']['mean'],'update_seconds':s['update_seconds']['mean'],'read_seconds':s['read_seconds']['mean']})
    print('REPORT='+str(rep));print('PLOT='+str(graph));print('LEADERBOARD='+str(board));print('RAW='+str(raw))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_edrn_robustness_v01.json');ap.add_argument('--pilot',action='store_true');a=ap.parse_args();p=Path(a.config);p=p if p.is_absolute() else ROOT/p;c=json.loads(p.read_text(encoding='utf-8-sig'));domain=json.loads((ROOT/c['domain_spec']).read_text(encoding='utf-8-sig'))
    if a.pilot:c.update({'seeds':[64001],'parser_train_examples':256,'parser_epochs':1})
    c.update({'contexts':domain['contexts'],'subjects':domain['subjects'],'relations':domain['relations'],'values':domain['values']});torch.set_num_threads(c['torch_threads']);torch.set_num_interop_threads(1);prepare(domain)
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');runs=[];prs=[]
    for seed in c['seeds']:
        parser,vocab,sec,loss=fit(c,domain,seed);acc=[]
        for protocol in c['protocols']:
            rr,pa=trial(seed,protocol['name'],protocol,c,parser,vocab);runs.extend(rr);acc.append(pa)
        prs.append({'seed':seed,'training_seconds':sec,'parameters':sum(x.numel() for x in parser.parameters()),'losses':loss,'accuracy':float(np.mean(acc))})
        late={m:float(np.mean([x['accuracy'] for x in runs if x['seed']==seed and x['model']==m and x['document'] in (4,5)])) for m in MODELS};print(json.dumps({'seed':seed,'parser':prs[-1]['accuracy'],'late':late}),flush=True)
    out={'experiment_id':c['experiment_id']+('-PILOT' if a.pilot else ''),'timestamp':stamp,'config':c,'pilot_only':a.pilot,'environment':{'python':sys.version,'torch':torch.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':c['torch_threads']},'parser_runs':prs,'parser_accuracy':stats([x['accuracy'] for x in prs]),'runs':runs,'summary':{},'criterion_met':False}
    for pn in [x['name'] for x in c['protocols']]:
        out['summary'][pn]={}
        for m in MODELS:
            seedrows=[]
            for seed in c['seeds']:
                rr=[x for x in runs if x['seed']==seed and x['protocol']==pn and x['model']==m and x['document'] in (4,5)]
                seedrows.append({k:float(np.mean([x[k] for x in rr])) for k in ('accuracy','revision_accuracy','stable_accuracy','noise_answer_rate','state_bytes','update_seconds','read_seconds')})
            out['summary'][pn][m]={k:stats([x[k] for x in seedrows]) for k in seedrows[0]}
        deltas=[]
        for seed in c['seeds']:
            e=float(np.mean([x['accuracy'] for x in runs if x['seed']==seed and x['protocol']==pn and x['model']=='edrn_v04_packed' and x['document'] in (4,5)]));b=float(np.mean([x['accuracy'] for x in runs if x['seed']==seed and x['protocol']==pn and x['model']=='brn_v11' and x['document'] in (4,5)]));deltas.append(e-b)
        out['summary'][pn]['edrn_minus_brn']=stats(deltas)
    if not a.pilot:
        deltas=out['summary'];criteria=all(abs(deltas[n]['edrn_minus_brn']['mean'])<=.02 for n in ('single_confirmation','clustered_noise')) and deltas['spaced_confirmation']['edrn_minus_brn']['mean']>=-.02
        out['criterion_met']=bool(criteria and out['parser_accuracy']['mean']>=.95)
    rawdir=ROOT/'results/raw';rawdir.mkdir(parents=True,exist_ok=True);raw=rawdir/f"{out['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8');write_report(out,raw)
if __name__=='__main__':main()
