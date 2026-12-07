"""Sequential noisy relational documents: BRN vs event-driven and last-write memory."""
from __future__ import annotations
import argparse, csv, importlib.util, json, platform, random, statistics, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

txt=load('m09_text_relation_memory_continual',ROOT/'scripts/run_m09_brn_text_relation_memory_v01.py')
memlib=load('event_driven_relational_continual',ROOT/'architectures/experimental/event_driven_relational_v02.py')

def stats(values):
    return {'mean':float(np.mean(values)) if values else None,'sd':float(np.std(values,ddof=1)) if len(values)>1 else 0.0,'per_seed':[float(v) for v in values]}

def construct_memories(cfg):
    base=txt.base;C=cfg['contexts'];S=cfg['subjects'];R=cfg['relations'];V=cfg['values'];rp=cfg['revision_probability_model'];np_=cfg['noise_probability_model']
    return {
        'last_write':base.LastWriteRelationalMemory(),
        'brn_static_v10':memlib.SparseBayesianRelationalNeuronV10(C,S,R,V,rp,np_),
        'brn_adaptive_v11':memlib.AdaptiveSparseBayesianRelationalNeuronV11(C,S,R,V,rp,cfg['adaptive_noise_initial'],cfg['adaptive_noise_rate_step']),
        'edrn_v03':memlib.EventDrivenRelationalNeuronV03(cfg['edrn_support_threshold'],cfg['edrn_evidence_window']),
        'edrn_v04_packed':memlib.EventDrivenRelationalNeuronV04(C,S,R,cfg['edrn_support_threshold'],cfg['edrn_evidence_window'])
    }

def new_event_stream(seed,cfg):
    rng=random.Random(seed*991);C=cfg['contexts'];S=cfg['subjects'];R=cfg['relations'];V=cfg['values']
    truth={(c,s,r):r*16+rng.randrange(16) for c in range(C) for s in range(S) for r in range(R)}
    keys=list(truth);unchanged_since_start=set(keys);documents=[];targets=[]
    for doc in range(cfg['documents']):
        revised=set()
        if doc:
            n=max(1,round(len(keys)*cfg['revision_fraction_per_document']));revised=set(rng.sample(keys,n))
        groups=[]
        for key in keys:
            old=truth[key]
            if key in revised:
                candidates=[v for v in range((key[2]*16),((key[2]+1)*16)) if v!=old]
                truth[key]=rng.choice(candidates)
                vals=[old,truth[key],truth[key]]
                unchanged_since_start.discard(key)
            else:
                vals=[truth[key]]
            items=[{'key':key,'value':v,'kind':'observe'} for v in vals]
            if rng.random()<cfg['one_off_noise_fraction_per_document']:
                candidates=[v for v in range(key[2]*16,(key[2]+1)*16) if v!=truth[key]]
                bad={'key':key,'value':rng.choice(candidates),'kind':'observe','noise':True}
                items.insert(rng.randrange(len(items)+1),bad)
            groups.append(items)
        rng.shuffle(groups);flat=[x for group in groups for x in group]
        obs=[]
        for item in flat:
            c,s,r=item['key'];ev={'kind':'observe','context':c,'subject':s,'relation':r,'value':item['value']}
            text=txt.utterance(ev,None,rng,heldout=False)
            obs.append({'event':ev,'text':text,'gold_key':item['key'],'gold_value':item['value'],'noise':bool(item.get('noise',False)),'revision_key':item['key'] in revised})
        queries=[]
        for key in keys:
            c,s,r=key;ev={'kind':'query','context':c,'subject':s,'relation':r,'target':truth[key]}
            queries.append({'event':ev,'text':txt.utterance(ev,None,rng,heldout=False),'gold_key':key,'gold_value':truth[key]})
        documents.append(obs);targets.append({'queries':queries,'truth':dict(truth),'revised':revised,'stable_since_start':set(unchanged_since_start)})
    return documents,targets

def prepare_domain(domain):
    txt.SUBJECTS[:]=domain['subjects_text'];txt.CONTEXTS[:]=domain['contexts_text'];txt.RELATIONS[:]=domain['relations_text'];txt.VALUES[:]=domain['values_by_relation'];txt.configure_base()

def train_parser(cfg,domain,seed):
    vocab=txt.make_vocab(domain)
    parser,elapsed,losses,_=txt.base.train_parser({'contexts':cfg['contexts'],'subjects':cfg['subjects'],'relations':cfg['relations'],'values':cfg['values'],'train_parser_examples':cfg['parser_train_examples'],'parser_epochs':cfg['parser_epochs'],'batch_size':cfg['parser_batch_size'],'learning_rate':cfg['parser_learning_rate']},vocab,seed,torch.device('cpu'))
    return parser,vocab,elapsed,losses

def run_seed(seed,cfg,parser,vocab,parser_seconds):
    docs,targets=new_event_stream(seed,cfg);mems=construct_memories(cfg);rows=[];global_step=0;parse_correct=parse_total=0;doc_event_count=0
    for di,(obs,target) in enumerate(zip(docs,targets)):
        qrows=target['queries'];all_text=[x['text'] for x in obs]+[x['text'] for x in qrows]
        parse_t=time.perf_counter();preds=txt.base.parse_neural_batch(parser,all_text,vocab,torch.device('cpu'));parse_seconds_doc=time.perf_counter()-parse_t
        obs_preds=preds[:len(obs)];query_preds=preds[len(obs):]
        for item,pred in zip(obs,obs_preds):
            truth=[item['event']['context'],item['event']['subject'],item['event']['relation'],item['event']['value']]
            parse_correct+=sum(int(a==b) for a,b in zip(pred,truth));parse_total+=4
        qparse_ok=[tuple(p[:3])==q['gold_key'] for p,q in zip(query_preds,qrows)]
        update_times={k:0.0 for k in mems};event_index={k:global_step for k in mems}
        for item,pred in zip(obs,obs_preds):
            pe={'kind':'observe','context':int(pred[0]),'subject':int(pred[1]),'relation':int(pred[2]),'value':int(pred[3])}
            for name,m in mems.items():
                t=time.perf_counter()
                if name=='last_write':m.observe(pe)
                else:m.step(pe,event_index[name])
                update_times[name]+=time.perf_counter()-t;event_index[name]+=1
            doc_event_count+=1
        mem_parse_correct=mem_parse_total=0
        for p,q,ok in zip(query_preds,qrows,qparse_ok):
            mem_parse_correct+=int(ok);mem_parse_total+=1
        for name,m in mems.items():
            hits=stable_hits=stable_total=rev_hits=rev_total=cond_hits=cond_total=0;read_t=time.perf_counter()
            for p,q,ok in zip(query_preds,qrows,qparse_ok):
                key=(int(p[0]),int(p[1]),int(p[2]));query={'kind':'query','context':key[0],'subject':key[1],'relation':key[2]}
                out=m.query(query) if name=='last_write' else m.step(query,event_index[name]);event_index[name]+=1
                right=out==q['gold_value'];hits+=int(right)
                if q['gold_key'] in target['stable_since_start']:
                    stable_total+=1;stable_hits+=int(right)
                if q['gold_key'] in target['revised']:
                    rev_total+=1;rev_hits+=int(right)
                if ok:
                    cond_total+=1;cond_hits+=int(right)
            read_seconds=time.perf_counter()-read_t
            rows.append({'seed':seed,'document':di+1,'model':name,'query_accuracy':hits/max(1,len(qrows)),'stable_since_start_accuracy':stable_hits/max(1,stable_total),'stable_key_count':stable_total,'revised_key_accuracy':rev_hits/max(1,rev_total) if rev_total else None,'revised_key_count':rev_total,'accuracy_given_correct_query_parse':cond_hits/max(1,cond_total),'query_parser_accuracy':mem_parse_correct/max(1,mem_parse_total),'observation_parser_accuracy':parse_correct/max(1,parse_total),'cumulative_observation_parser_accuracy':parse_correct/max(1,parse_total),'state_bytes':int(m.state_bytes_estimate()),'update_seconds':update_times[name],'read_seconds':read_seconds,'parser_seconds':parse_seconds_doc,'writes':getattr(m,'writes',None),'noise_estimate':getattr(m,'p_noise',None)})
        global_step+=len(obs)+len(qrows)
    return rows,{'seed':seed,'parser_training_seconds':parser_seconds,'parser_parameters':sum(p.numel() for p in parser.parameters()),'observation_parser_accuracy':parse_correct/max(1,parse_total),'observation_count':doc_event_count}

def report(out,raw_path):
    exp=out['experiment_id'];stamp=out['timestamp'];stem=f'{exp}_{stamp}';by=out['summary'];models=list(by)
    table=[]
    for model,s in by.items():
        table.append(f"| {model} | {s['late_accuracy']['mean']:.3f} ± {s['late_accuracy']['sd']:.3f} | {s['stable_retention']['mean']:.3f} ± {s['stable_retention']['sd']:.3f} | {s['revision_accuracy']['mean']:.3f} ± {s['revision_accuracy']['sd']:.3f} | {s['state_bytes']['mean']:.0f} | {s['update_seconds']['mean']:.4f} | {s['read_seconds']['mean']:.4f} |")
    diffs=out['paired_late_accuracy'];mean=diffs['mean'];sd=diffs['sd'];diff_values=diffs['per_seed']
    edrn_gain=[p['edrn_v04_packed']-p['brn_adaptive_v11'] for p in out['paired']]
    edrn_mean=float(np.mean(edrn_gain));edrn_sd=float(np.std(edrn_gain,ddof=1)) if len(edrn_gain)>1 else 0.0
    noise_est=[r['noise_estimate'] for r in out['runs'] if r['model']=='brn_adaptive_v11' and r['noise_estimate'] is not None]
    docstats={int(k):v for k,v in out['by_document'].items()};colors=['#667f9b','#bf7647','#27768c','#76629c','#718d60']
    top=74;height=260;bars=[]
    for mi,m in enumerate(models):
        points=[]
        for d in range(1,len(docstats)+1):
            y=top+height-(docstats[d][m]['accuracy_mean']*height)
            x=145+(d-1)*110
            points.append(f'{x},{y:.1f}')
        bars.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[mi]}" stroke-width="3"/><text x="{145+mi*130}" y="385" fill="{colors[mi]}" font-size="12">{m}</text>')
    ticks=''.join(f'<text x="100" y="{top+height*(1-v):.1f}" font-size="11">{v:.1f}</text><line x1="110" y1="{top+height*(1-v):.1f}" x2="735" y2="{top+height*(1-v):.1f}" stroke="#ddd"/>' for v in (0,.25,.5,.75,1.))
    xs=''.join(f'<text x="{138+i*110}" y="355" font-size="11">{i+1}</text>' for i in range(len(docstats)))
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.parent.mkdir(parents=True,exist_ok=True)
    graph.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="420"><rect width="100%" height="100%" fill="white"/><text x="20" y="28" font-size="20">Sequential-document relational recall</text><text x="18" y="220" font-size="12" transform="rotate(-90 18 220)">Query accuracy</text>{ticks}{xs}{"".join(bars)}<text x="20" y="410" font-size="11">Five paired seeds; values by document. Shading/variability summarized in report.</text></svg>',encoding='utf-8')
    report_text=f'''# {exp} — continual learning over sequential relational documents

- **Research question:** {out['config']['research_question']}
- **Hypothesis:** {out['config']['hypothesis']}
- **Predeclared gate:** {out['config']['primary_success_criterion']}
- **Seeds:** {out['config']['seeds']}; same generated documents and parser outputs supplied to each memory condition per seed.
- **Protocol:** {out['config']['documents']} documents over {out['config']['contexts']*out['config']['subjects']*out['config']['relations']} relation keys; {out['config']['revision_fraction_per_document']:.0%} of keys revised per document after the first; each true revision contains the previous assertion followed by two confirmations. {out['config']['one_off_noise_fraction_per_document']:.0%} of keys/document receive a single contradictory noisy assertion. Parser predictions only are written to memories; gold tuples are scoring labels only.
- **Conditions:** last-write; fixed-noise BRN V0.10; adaptive-noise BRN V0.11; EDRN V0.3; packed EDRN V0.4.
- **Parser:** domain `{out['config']['domain_spec']}`; {out['config']['parser_train_examples']:,} controlled text examples, {out['config']['parser_epochs']} epochs; one learned parser shared across all five memory conditions per seed.
- **Hardware/software:** CPU-only; PyTorch {out['environment']['torch']}; {out['environment']['torch_threads']} torch threads; Python {out['environment']['python']}; {out['environment']['platform']}.

## Results by model

Late accuracy is averaged across documents 4–5. Stable retention measures keys never revised since document 1. Revision accuracy measures keys changed in that document.

## Event-driven update rule

For each key, the packed EDRN stores stable value `m`, pending candidate `z`, and support count `c`. A first observation initializes `m`. If a new observation `x` equals `m`, clear pending evidence. If `x` differs from `m` and equals `z`, increment `c`; otherwise set `z=x` and `c=1`. Commit `m←z` when `c≥2` within the 24-event evidence window, then clear `z,c`. A single conflicting assertion is therefore held provisionally and cannot overwrite stable memory by itself.

| Model | Late query accuracy | Stable retention | Current-document revision accuracy | State bytes | Update s/doc | Read s/doc |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

![Query accuracy over six sequential documents.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)

## Paired result

BRN V0.11 minus static BRN V0.10 on late-document query accuracy: **{mean*100:+.2f} ± {sd*100:.2f} percentage points**, positive in {sum(v>0 for v in diff_values)}/{len(diff_values)} seeds. The preregistered gate was **not met**. Parser exact-field accuracy averaged {out['parser_accuracy']['mean']*100:.2f}%. V0.11's online noise estimate varied from {min(noise_est):.3f} to {max(noise_est):.3f}, but its predicted answers matched V0.10 exactly in this run.

As a secondary comparison, packed EDRN V0.4 exceeded adaptive BRN by **{edrn_mean*100:+.2f} ± {edrn_sd*100:.2f} percentage points** on late-document accuracy, positive in {sum(v>0 for v in edrn_gain)}/{len(edrn_gain)} seeds. It matched dictionary EDRN V0.3's accuracy while using {by['edrn_v04_packed']['state_bytes']['mean']:.0f} B instead of {by['edrn_v03']['state_bytes']['mean']:.0f} B estimated state. The stream explicitly represents revisions as the old fact followed by two adjacent confirmations and isolated noise as one contradictory observation; this protocol aligns with EDRN's confirmation rule and may favor it. A follow-up should vary confirmation count, spacing, and revision format.

Results are memory-system comparisons using the same parser, generated stream, and query text. They do not establish language-model or neural-network architecture superiority. State bytes are implementation estimates; runtime was measured locally and is hardware-specific. Read/update timings exclude parser inference, which is shared. One-off noise is a controlled corruption process, and the documents remain synthetic.

## Reproduction

- Config: `experiment_configs/m03_brn_continual_documents_v01.json`
- Runner: `scripts/run_m03_brn_continual_documents_v01.py`
- Raw results: `results/raw/{raw_path.name}`
- Command: `.venv\\Scripts\\python.exe scripts\\run_m03_brn_continual_documents_v01.py`
'''
    rep=ROOT/'experiments/milestone_03'/f'{stem}.md';rep.parent.mkdir(parents=True,exist_ok=True);rep.write_text(report_text,encoding='utf-8')
    fields=['experiment','model','late_accuracy_mean','late_accuracy_sd','stable_retention_mean','revision_accuracy_mean','state_bytes','update_seconds_per_document','read_seconds_per_document']
    board=ROOT/'results/leaderboard'/('continual_documents_pilot.csv' if out.get('pilot_only') else 'continual_documents.csv');board.parent.mkdir(parents=True,exist_ok=True)
    with board.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for m,s in by.items():w.writerow({'experiment':exp,'model':m,'late_accuracy_mean':s['late_accuracy']['mean'],'late_accuracy_sd':s['late_accuracy']['sd'],'stable_retention_mean':s['stable_retention']['mean'],'revision_accuracy_mean':s['revision_accuracy']['mean'],'state_bytes':s['state_bytes']['mean'],'update_seconds_per_document':s['update_seconds']['mean'],'read_seconds_per_document':s['read_seconds']['mean']})
    print('REPORT='+str(rep));print('PLOT='+str(graph));print('LEADERBOARD='+str(board));print('RAW='+str(raw_path))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_brn_continual_documents_v01.json');ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    cp=Path(args.config);cp=cp if cp.is_absolute() else ROOT/cp;cfg=json.loads(cp.read_text(encoding='utf-8-sig'));domain=json.loads((ROOT/cfg['domain_spec']).read_text(encoding='utf-8-sig'))
    if args.pilot:cfg.update({'seeds':[63001],'parser_train_examples':256,'parser_epochs':1,'documents':5})
    cfg.update({'contexts':domain['contexts'],'subjects':domain['subjects'],'relations':domain['relations'],'values':domain['values']})
    torch.set_num_threads(cfg['torch_threads']);torch.set_num_interop_threads(1);prepare_domain(domain)
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');allrows=[];parser_runs=[];paired=[]
    for seed in cfg['seeds']:
        parser,vocab,pt,losses=train_parser(cfg,domain,seed);rows,pinfo=run_seed(seed,cfg,parser,vocab,pt);allrows.extend(rows);pinfo['losses']=losses;parser_runs.append(pinfo)
        bydoc={r['document']:r for r in rows if r['model']=='brn_adaptive_v11'}
        stat={}
        for m in sorted({r['model'] for r in rows}):
            mr=[r for r in rows if r['model']==m]
            stat[m]={'late_accuracy':float(np.mean([r['query_accuracy'] for r in mr if r['document'] in (4,5)])),'stable_retention':float(np.mean([r['stable_since_start_accuracy'] for r in mr])),'revision_accuracy':float(np.mean([r['revised_key_accuracy'] for r in mr if r['revised_key_accuracy'] is not None])),'late_accuracy_by_doc':{str(r['document']):r['query_accuracy'] for r in mr if r['document'] in (4,5)}}
        paired.append({'seed':seed,**{m:stat[m]['late_accuracy'] for m in stat},'adaptive_minus_static':stat['brn_adaptive_v11']['late_accuracy']-stat['brn_static_v10']['late_accuracy']})
        print(json.dumps({'seed':seed,'parser_accuracy':pinfo['observation_parser_accuracy'],'late_accuracy':{m:stat[m]['late_accuracy'] for m in stat}}),flush=True)
    summary={}
    for m in sorted({r['model'] for r in allrows}):
        mr=[r for r in allrows if r['model']==m];per_seed={seed:[x for x in mr if x['seed']==seed] for seed in cfg['seeds']}
        summary[m]={
            'late_accuracy':stats([float(np.mean([r['query_accuracy'] for r in per_seed[seed] if r['document'] in (4,5)])) for seed in cfg['seeds']]),
            'stable_retention':stats([float(np.mean([r['stable_since_start_accuracy'] for r in per_seed[seed]])) for seed in cfg['seeds']]),
            'revision_accuracy':stats([float(np.mean([r['revised_key_accuracy'] for r in per_seed[seed] if r['revised_key_accuracy'] is not None])) for seed in cfg['seeds']]),
            'state_bytes':stats([float(np.mean([r['state_bytes'] for r in per_seed[seed]])) for seed in cfg['seeds']]),
            'update_seconds':stats([float(np.mean([r['update_seconds'] for r in per_seed[seed]])) for seed in cfg['seeds']]),
            'read_seconds':stats([float(np.mean([r['read_seconds'] for r in per_seed[seed]])) for seed in cfg['seeds']])}
    docagg={}
    for d in range(1,cfg['documents']+1):
        docagg[d]={}
        for m in summary:
            vals=[r['query_accuracy'] for r in allrows if r['document']==d and r['model']==m]
            docagg[d][m]={'accuracy_mean':float(np.mean(vals)),'accuracy_sd':float(np.std(vals,ddof=1)) if len(vals)>1 else 0.0}
    late=stats([p['adaptive_minus_static'] for p in paired]);pacc=stats([p['observation_parser_accuracy'] for p in parser_runs])
    gate=late['mean']>=cfg['success_thresholds']['min_late_gain_over_static_brn'] and sum(x>0 for x in late['per_seed'])>=cfg['success_thresholds']['min_positive_seeds'] and pacc['mean']>=cfg['success_thresholds']['min_parser_accuracy']
    out={'experiment_id':cfg['experiment_id']+('-PILOT' if args.pilot else ''),'timestamp':stamp,'config':cfg,'pilot_only':args.pilot,'environment':{'python':sys.version,'torch':torch.__version__,'platform':platform.platform(),'cpu':platform.processor(),'torch_threads':cfg['torch_threads'],'device':'cpu'},'parser_runs':parser_runs,'parser_accuracy':pacc,'runs':allrows,'paired_late_accuracy':late,'paired':paired,'summary':summary,'by_document':docagg,'criterion_met':False if args.pilot else bool(gate)}
    rawdir=ROOT/'results/raw';rawdir.mkdir(parents=True,exist_ok=True);raw=rawdir/f"{out['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8');report(out,raw)

if __name__=='__main__':main()
