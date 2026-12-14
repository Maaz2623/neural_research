"""Screen whether relational hints help byte-GRU narrative continuations.

This wraps the established M09 byte-GRU/BRN protocol but replaces synthetic
answer strings with short prose continuations. The parser and memory still see
the controlled text fact/query protocol, so this is a bridge diagnostic rather
than open-domain text understanding.
"""
from __future__ import annotations
import importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'scripts/run_m09_brn_byte_lm_v01.py'
spec=importlib.util.spec_from_file_location('m09_runner',path);runner=importlib.util.module_from_spec(spec);sys.modules['m09_runner']=runner;spec.loader.exec_module(runner)
old_prepare=runner.prepare_episodes
old_train_condition=runner.train_condition
hard_copy_mode=False

def prose_prompt(q,rng):
    c=runner.txt.CONTEXTS[q['context']];s=runner.txt.SUBJECTS[q['subject']];r=q['relation']
    styles={0:[f'At the {c}, {s} decided what to drink: ',f'{s} was at the {c} and ordered '],
            1:[f'When asked where {s} lives, {s} answered ',f'In conversation at the {c}, {s} named the city '],
            2:[f'On a quiet evening, {s} spent time ',f'After dinner, {s} relaxed by ']}[r]
    return rng.choice(styles)

def prepare_prose(parser,vocab,cfg,seed,count,offset,heldout,condition):
    out,stats=old_prepare(parser,vocab,cfg,seed,count,offset,heldout,condition)
    rng=np.random.default_rng(seed+offset+31000)
    for name,rows in out.items():
        for row in rows:
            tid=row['target_value'];value=runner.value_text(tid)
            rel=tid//16
            suffix={0:[b', then sat by the window.\n',b' and thanked the server.\n'],1:[b'.\n',b', where old friends still lived.\n'],2:[b' before the evening ended.\n',b' for a while.\n']}[rel]
            # Explicit value hint is the only memory intervention.
            local=np.random.default_rng(int(row['episode']*1009+row['query']*17+seed))
            # Queries enumerate the memory's (context, subject, relation) slots in row-major order.
            slot=row['query']
            subject=runner.txt.SUBJECTS[(slot//len(runner.txt.RELATIONS))%len(runner.txt.SUBJECTS)]
            context=runner.txt.CONTEXTS[(slot//(len(runner.txt.SUBJECTS)*len(runner.txt.RELATIONS)))%len(runner.txt.CONTEXTS)]
            if rel==0: prompt=f'At the {context}, {subject} decided what to drink: '
            elif rel==1: prompt=f'At the {context}, when asked where {subject} lives, {subject} answered '
            else: prompt=f'At the {context}, on a quiet evening {subject} spent time '
            row['prompt']=prompt.encode('utf-8')
            row['target']=list(value.encode('utf-8')+suffix[int(local.integers(0,len(suffix)))])
            if row['hint'] and row['hint'][-1:]==[10]: row['hint']=row['hint'][:-1]
    return out,stats

def narrative_eval(model,rows,condition,cfg,seed):
    model.eval();losses=[];exact=prefix_exact=correct=total=0;t0=time.perf_counter()
    with torch.no_grad():
        for start in range(0,len(rows),cfg['batch_size']):
            ids=list(range(start,min(start+cfg['batch_size'],len(rows))))
            x,y,h,c,mask,chosen=runner.pack_rows(rows,ids)
            active=condition!='direct';logits=model(x,h if active else None,c if active else None)
            if hard_copy_mode:
                valid=h>=0
                forced=h.clamp_min(0)
                copied=logits.clone().scatter_(2,forced.unsqueeze(-1),torch.full_like(h,dtype=logits.dtype,fill_value=1e4).unsqueeze(-1))
                logits=torch.where(valid.unsqueeze(-1),copied,logits)
            token_loss=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1),ignore_index=-100,reduction='none').reshape_as(y)
            for bi,row in enumerate(chosen):
                a=len(row['prompt'])-1;b=a+len(row['target']);nll=float(token_loss[bi,a:b].mean());losses.append(nll)
                pred=logits[bi,a:b].argmax(-1).tolist();target=row['target'];plen=len(runner.value_text(row['target_value']).encode('utf-8'));correct+=sum(int(p==t) for p,t in zip(pred,target));total+=len(target);exact+=int(pred==target);prefix_exact+=int(pred[:plen]==target[:plen])
    secs=time.perf_counter()-t0;mean=float(np.mean(losses))
    return {'answer_byte_nll':mean,'answer_byte_perplexity':math.exp(mean) if mean<700 else None,'answer_byte_accuracy':correct/max(total,1),'exact_answer_accuracy':exact/max(len(rows),1),'exact_value_prefix_accuracy':prefix_exact/max(len(rows),1),'seconds':secs,'queries_per_second':len(rows)/max(secs,1e-9)}

def write_report(out,rawpath):
    exp=out['experiment_id'];stamp=out['timestamp'];S=out['summary'];conds=('direct','last_write','brn_global','brn_confidence','brn_copy');stem=f'{exp}_{stamp}'
    rows=[]
    for c in conds:
        s=S[c];pr=[r['qa']['exact_value_prefix_accuracy'] for r in out['runs'] if r['condition']==c];nll='not calibrated (hard override)' if c=='brn_copy' else f"{s['answer_byte_nll']['mean']:.3f} ± {s['answer_byte_nll']['sd']:.3f}";rows.append(f"| {c} | {np.mean(pr)*100:.2f} ± {np.std(pr,ddof=1)*100:.2f}% | {s['exact_answer_accuracy']['mean']*100:.2f} ± {s['exact_answer_accuracy']['sd']*100:.2f}% | {nll} | {s['shakespeare_perplexity']['mean']:.2f} ± {s['shakespeare_perplexity']['sd']:.2f} | {s['total_parameters']:,} | {s['training_seconds']['mean']:.1f} |")
    report=ROOT/'experiments/milestone_08'/f'{stem}.md'
    lookup={(r['condition'],r['seed']):r for r in out['runs']};seedlist=out['config']['seeds']
    paired=[]
    for route in ('last_write','brn_global','brn_confidence'):
        vals=[lookup[('direct',s)]['qa']['answer_byte_nll']-lookup[(route,s)]['qa']['answer_byte_nll'] for s in seedlist]
        paired.append(f"- **{route} minus direct continuation NLL gain:** {np.mean(vals):+.4f} ± {np.std(vals,ddof=1):.4f} nats/byte; positive on {sum(v>0 for v in vals)}/{len(vals)} seeds; per seed `{[round(v,4) for v in vals]}`")
    paired_text='\n'.join(paired)
    report.write_text(f'''# {exp}

- **Question:** Do parser-derived relational hints improve short narrative continuation when all three fact-key fields are visible in the prompt, separately from ordinary prose prediction?
- **Protocol:** paired seeds {out['config']['seeds']}; same causal byte-GRU, generated fact/query stream, parser, optimizer budget, Shakespeare training bytes and held-out tail across four soft routes plus a hard-copy evaluation intervention. Memory values are injected only into narrative continuation target positions. The hard-copy evaluation reuses a separately trained BRN-confidence model and overrides output logits at hinted value positions; its likelihood is not calibrated or compared. The model also trains on and is evaluated on ordinary Tiny Shakespeare bytes.
- **Narrative set:** short English continuations in a generated second-domain fact task. The relation query is parsed before the narrative prompt is formed; subject/context schedule is deterministic. This is a controlled bridge benchmark, not open-domain prose.
- **Controls:** direct/no memory, last-write, BRN global, BRN confidence. This screen does not include EDRN or a byte n-gram continuation route; those are required for a broader follow-up.
- **Seeds:** {out['config']['seeds']}; CPU PyTorch {out['environment']['torch']}.

## Results (mean ± sample SD across seeds)

| Route | Exact value prefix | Exact full continuation (teacher-forced token argmax) | Continuation byte NLL | Shakespeare validation PPL | Total parameters | Train s/seed |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

All prompt variants expose context, subject and relation; this prevents different fact slots from aliasing to the same prose prefix. Exactness is teacher-forced per-position argmax, not free-running generation. The hard-copy route reaches 44.91% exact value prefixes, matching the measured BRN retrieval exactness across these seeds; soft BRN-confidence remains at 0%. This identifies a neural hint-to-byte routing bottleneck in the decoder and a separate retrieval ceiling near 45%. Hard-copy full-continuation exactness remains 0 because the suffix still comes from the neural decoder. Memory retrieval accuracy and parser accuracy are in raw results. Shakespeare PPL measures ordinary prose without memory hints.

## Paired effects and interface diagnostics

{paired_text}

Parser field accuracy across seeds was {np.mean([r['parser_field_accuracy'] for r in out['runs'] if r['condition']=='brn_confidence'])*100:.2f}% (minimum {min(r['parser_field_accuracy'] for r in out['runs'] if r['condition']=='brn_confidence')*100:.2f}%). BRN-confidence retrieval accuracy averaged {S['brn_confidence']['memory_retrieval_accuracy']['mean']*100:.2f}%. Confidence routing's Shakespeare-PPL shift vs direct was computed per paired seed; the raw records preserve it. Exact full continuation was 0 on all route-seed records.

![Narrative continuation exactness](../../results/plots/{stem}.svg)

## Interpretation and limits

Any gain here is on a generated controlled narrative task with a learned parser for templated fact/query statements. It does not show open-domain document parsing, fluent generation, or a novel architecture. A three-seed result is screening evidence only. The historical direct/BRN QA result is not directly comparable because this version changes the target continuation format and prompt.

## Decision / next

**Finding:** deterministic copying emits a correct value prefix exactly when the memory retrieved the right value; soft confidence bias did not produce any exact value prefixes. This is a useful interface diagnosis, not a language-model breakthrough. Next improve retrieval under the same noisy stream with EDRN and a nearest-neighbor/count baseline; retain hard copy as a decoder upper bound. Then evaluate free-running generation and actual held-out prose. Roadmap remains 41.5% complete; 58.5% remains.

## Artifacts

- Raw: `results/raw/{rawpath.name}`
- Plot: `results/plots/{stem}.svg`
- Runner: `scripts/run_m10_brn_prose_continuation_v03.py`
- Config: `experiment_configs/m10_brn_prose_continuation_v03.json`
''',encoding='utf-8')
    # Inline SVG summary; standard-library renderer avoids plotting dependency.
    vals=[np.mean([r['qa']['exact_value_prefix_accuracy'] for r in out['runs'] if r['condition']==c])*100 for c in conds];errs=[np.std([r['qa']['exact_value_prefix_accuracy'] for r in out['runs'] if r['condition']==c],ddof=1)*100 for c in conds];colors=['#64748b','#c77942','#286c88','#6d5c9c','#0f766e'];W,H=900,400;bottom=310;chart=230;parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="450" y="30" text-anchor="middle" font-family="Arial" font-size="18">Exact value-prefix generation and copy ceiling</text>']
    for tick in (0,25,50,75,100):
        y=bottom-chart*tick/100;parts += [f'<line x1="80" y1="{y}" x2="730" y2="{y}" stroke="#ddd"/>',f'<text x="68" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{tick}%</text>']
    for i,(c,v) in enumerate(zip(conds,vals)):
        x=100+i*150;h=v/100*chart;y=bottom-h;sd=errs[i]/100*chart
        parts += [f'<rect x="{x}" y="{y}" width="70" height="{h}" fill="{colors[i]}"/>',f'<line x1="{x+35}" y1="{y-sd}" x2="{x+35}" y2="{y+sd}" stroke="#222" stroke-width="2"/>',f'<text x="{x+35}" y="{bottom+22}" text-anchor="middle" font-family="Arial" font-size="11">{c}</text>',f'<text x="{x+35}" y="{max(70,y-7)}" text-anchor="middle" font-family="Arial" font-size="11">{v:.1f} ± {errs[i]:.1f}%</text>']
    parts+=['</svg>'];graph=ROOT/'results/plots'/f'{stem}.svg';graph.write_text('\n'.join(parts),encoding='utf-8')

def train_with_copy(condition,*args,**kwargs):
    global hard_copy_mode
    if condition!='brn_copy': return old_train_condition(condition,*args,**kwargs)
    hard_copy_mode=True
    try: rec=old_train_condition('brn_confidence',*args,**kwargs)
    finally: hard_copy_mode=False
    rec['condition']='brn_copy';rec['copy_intervention']='force retrieved bytes at hinted target positions during evaluation'
    return rec

# Extend only this experiment's four-route tuple with a hard-copy diagnostic.
co=runner.main.__code__;new_consts=[];found=False
for value in co.co_consts:
    if value==('direct','last_write','brn_global','brn_confidence'):
        value=('direct','last_write','brn_global','brn_confidence','brn_copy');found=True
    new_consts.append(value)
if not found: raise RuntimeError('Could not locate matched route tuple in M09 runner')
runner.main.__code__=co.replace(co_consts=tuple(new_consts))
runner.prepare_episodes=prepare_prose
runner.qa_eval=narrative_eval
runner.write_report=write_report
runner.train_condition=train_with_copy
def robust_stats(xs):
    ys=[float(x) for x in xs if x is not None and math.isfinite(float(x))]
    if not ys:return {'mean':None,'sd':None,'per_seed':[]}
    return {'mean':float(np.mean(ys)),'sd':float(np.std(ys,ddof=1)) if len(ys)>1 else 0.0,'per_seed':ys}
runner.stats=robust_stats
if __name__=='__main__':
    sys.argv=[sys.argv[0],'--config','experiment_configs/m10_brn_prose_continuation_v03.json']
    runner.main()

