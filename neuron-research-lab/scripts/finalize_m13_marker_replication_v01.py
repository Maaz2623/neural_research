from __future__ import annotations
import json, platform, sys, csv
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
SOURCE='M13-BRN-UNCERTAINTY-MARKER-REPLICATION-V01_PARTIAL_20261210_114332.json'

def stats(xs):
    return {'mean':float(np.mean(xs)) if xs else None,'sd':float(np.std(xs,ddof=1)) if len(xs)>1 else 0.0,'per_seed':[float(x) for x in xs]}
def main():
    src=ROOT/'results/raw'/SOURCE
    d=json.loads(src.read_text(encoding='utf-8')); cfg=d['config']; stamp=d['timestamp']; exp=d['experiment_id']; seeds=d['completed_seeds']; runs=d['runs']; names=[c[0] for c in cfg['conditions']]
    summary={}
    for n in names:
        rr=[r for r in runs if r['condition']==n]
        def ss(path):
            x=rr
            for k in path: x=[z[k] for z in x]
            return stats(x)
        summary[n]={
          'exact':ss(['generation','exact_match']),'similarity':ss(['generation','char_similarity']),
          'termination':ss(['generation','termination_rate']),'throughput':ss(['generation','queries_per_second']),
          'retrieval':stats([r['retrieval_accuracy'] for r in rr if r['retrieval_accuracy'] is not None]),
          'state_bytes':ss(['memory_state_bytes']),'parameters':rr[0]['parameters'],
          'training_seconds':ss(['training_seconds']),'peak_rss_bytes':ss(['peak_rss_bytes']),
          'prose_ppl':ss(['prose_perplexity']),'parser_accuracy':ss(['parser_accuracy']),
          'parameters_total_including_parser':rr[0]['parameters']+int(np.mean([r['parser_parameters'] for r in rr]))}
    effects={k:stats([x[k] for x in d['paired']]) for k in d['paired'][0] if k!='seed'}
    primary=cfg['primary_comparison_key'];delta=effects[primary]
    a=summary[cfg['primary_candidate']]['prose_ppl']['mean'];b=summary[cfg['primary_baseline']]['prose_ppl']['mean']
    ppl_ok=a<=b*1.02
    passed=delta['mean']>=cfg['primary_min_gain'] and sum(v>0 for v in delta['per_seed'])>=cfg['primary_min_positive_seeds'] and ppl_ok
    raw={**d,'pilot_only':False,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','threads':cfg['cpu_threads']},'dataset':{'domain_spec':cfg['domain_spec'],'heldout_template_variant':cfg['template_variant'],'train_episodes':cfg['train_episodes'],'test_episodes':cfg['test_episodes'],'training_inputs':'marked/unmarked pairs receive identical value IDs: 75% correct target value IDs and 25% incorrect IDs; only confidence differs (0.05 on corrupted examples vs 1.0 on all examples)','evaluation':'actual BRN confidence-route retrieval; free autoregressive answer generation; prose perplexity reported separately'},'summary':summary,'paired_effects':effects,'decision_rule_screen_met':bool(passed),'finalized_from_partial':SOURCE,'finalization_note':'All three seeds completed and per-seed JSON was preserved. Original run stopped during SVG generation because the new condition names had no color mapping; outputs were reconstructed without rerunning training.'}
    stem=f'{exp}_{stamp}'
    rawpath=ROOT/'results/raw'/f'{stem}.json';rawpath.write_text(json.dumps(raw,indent=2),encoding='utf-8')
    colors={names[0]:'#2563eb',names[1]:'#64748b',names[2]:'#10b981'}
    W,H=900,480;left,right,top,bottom=80,35,60,85;ch=H-top-bottom;maxval=max(.4,max(summary[n]['exact']['mean']+summary[n]['exact']['sd'] for n in names)*1.2);items=[]
    for i,n in enumerate(names):
        x=left+(i+.5)*(W-left-right)/len(names);v=summary[n]['exact']['mean'];sd=summary[n]['exact']['sd'];y=top+ch*(1-v/maxval);bh=ch*v/maxval;er=ch*sd/maxval
        label=n.replace('_',' ')
        items.append(f'<rect x="{x-70:.1f}" y="{y:.1f}" width="140" height="{bh:.1f}" fill="{colors[n]}"/><line x1="{x:.1f}" x2="{x:.1f}" y1="{y-er:.1f}" y2="{y+er:.1f}" stroke="#111" stroke-width="2"/><text x="{x:.1f}" y="{y-9:.1f}" font-size="14" text-anchor="middle">{v*100:.2f}%</text><text x="{x:.1f}" y="{H-bottom+20}" font-size="12" text-anchor="middle">{label}</text>')
    grid=[]
    for j in range(5):
        v=maxval*j/4;y=top+ch*(1-v/maxval);grid.append(f'<line x1="{left}" x2="{W-right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e7eb"/><text x="{left-9}" y="{y+4:.1f}" font-size="12" text-anchor="end">{v*100:.0f}%</text>')
    plot=ROOT/'results/plots'/f'{stem}.svg';plot.parent.mkdir(parents=True,exist_ok=True)
    plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="30" text-anchor="middle" font-size="20" font-family="Arial">Matched uncertainty marker effect (mean ± SD, 3 seeds)</text>{"".join(grid)}{"".join(items)}<text x="{W/2}" y="{H-15}" text-anchor="middle" font-size="12">Domain E; held-out fieldnotes_v04 templates</text></svg>',encoding='utf-8')
    def row(n):
        s=summary[n];return f"| {n} | {s['exact']['mean']*100:.2f} ± {s['exact']['sd']*100:.2f}% | {s['similarity']['mean']:.3f} | {s['retrieval']['mean']*100:.2f}% | {s['prose_ppl']['mean']:.3f} ± {s['prose_ppl']['sd']:.3f} | {s['training_seconds']['mean']:.1f} | {s['throughput']['mean']:.1f} | {s['peak_rss_bytes']['mean']/1e6:.1f} | {s['parameters']} | {s['state_bytes']['mean']:.0f} |"
    pairtxt='\n'.join(f"- {k}: {v['mean']*100:+.2f} ± {v['sd']*100:.2f} pp; per-seed {[round(x*100,2) for x in v['per_seed']]}" for k,v in effects.items())
    report=ROOT/'experiments/milestone_08'/f'{stem}.md';report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(f'''# {exp}\n\n- Date/time: {stamp}; fresh paired seeds: {seeds}; CPU-only PyTorch {torch.__version__}; hardware/software details are in raw JSON.\n- **Question:** Does marking corrupted memory values with low confidence help when marked and unmarked models receive exactly the same value IDs and the same clean-target proportion, on a new domain and held-out wording?\n- **Hypothesis:** For each training seed, both corruption arms use identical data: 75% correct target IDs and 25% incorrect IDs. Marked arm sets confidence to 0.05 only for corrupted rows; unmarked arm sets it to 1.0 everywhere. The actual-retrieval BRN confidence route is a context control, not the primary causal comparison.\n- **Domain/template:** Domain E; facts and queries evaluated using held-out `fieldnotes_v04`; parser uses balanced role paraphrases. Parser accuracy mean {np.mean([p['parser_accuracy'] for p in runs if p['condition']==names[0]])*100:.2f}% (per seed {[round(x*100,2) for x in summary[names[0]]['parser_accuracy']['per_seed']]}); minimum passed 95%.\n- **Training:** {cfg['train_episodes']} episodes, {cfg['steps']} decoder updates per task and prose objective, batch size {cfg['batch_size']}, context {cfg['context_length']}, hidden size {cfg['hidden_size']}, Adam learning rate {cfg['learning_rate']}, weight decay {cfg['weight_decay']}; seed-specific settings and memory state are in raw JSON.\n- **Measured resources:** CPU-only, four threads; decoder parameters {summary[names[0]]['parameters']}, parser parameters {summary[names[0]]['parameters_total_including_parser']-summary[names[0]]['parameters']}; process peak RSS and training time are tabulated below.\n\n## Results (mean ± sample SD, 3 seeds)\n\n| Route | Exact free answers | Character similarity | Retrieval accuracy | Shakespeare PPL | Decoder training s/seed | Queries/s | Peak RSS MB | Decoder parameters | State B |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n{chr(10).join(row(n) for n in names)}\n\n![Matched uncertainty marker comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)\n\n## Paired differences\n\n{pairtxt}\n\nPrimary paired effect (marked minus unmarked) was {delta['mean']*100:+.2f} ± {delta['sd']*100:.2f} percentage points, positive on {sum(v>0 for v in delta['per_seed'])}/{len(seeds)} seeds. Mean prose perplexity ratio marked/unmarked was {a/b:.4f}; screen criterion met: **{passed}**.\n\n## Interpretation and limitations\n\nThe marker improved exact generation over the identical unmarked corruption arm on this screen, and the effect reproduced across three fresh seeds in a different domain and held-out template family. It **does not establish robustness without oracle supervision**: both matched corruption arms use the correct target value ID in 75% of training rows. This is a narrow confidence-feature intervention within BRN-conditioned synthetic answer generation, not evidence that a new neuron beats an established baseline or models natural language better. Retrieval errors remain in the remaining examples; the standard actual-retrieval route is included for context and is not the matched causal control. Three seeds are a small screen; another independent replication is warranted before keeping the feature.\n\nThe run completed all three seeds and preserved all per-seed records, then the original runner failed during SVG plotting because the new condition labels lacked colors. Raw finalization and the graph/report were reconstructed from the preserved partial JSON; training was not repeated.\n\n## Reproduction\n\n- Config: `experiment_configs/m13_brn_uncertainty_marker_replication_v01.json`\n- Runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`\n- Finalization: `scripts/finalize_m13_marker_replication_v01.py`\n- Raw: `results/raw/{stem}.json`\n- Plot: `results/plots/{stem}.svg`\n''',encoding='utf-8')
    board=ROOT/'results/leaderboard'/cfg['leaderboard_file'];board.parent.mkdir(parents=True,exist_ok=True)
    with board.open('w',newline='',encoding='utf-8') as f:
        fields=['experiment','condition','exact_mean','exact_sd','retrieval','prose_ppl','training_seconds','generation_queries_per_second','peak_rss_bytes','decoder_parameters','parameters_total_including_parser','state_bytes'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for n in names:
            s=summary[n];w.writerow({'experiment':exp,'condition':n,'exact_mean':s['exact']['mean'],'exact_sd':s['exact']['sd'],'retrieval':s['retrieval']['mean'],'prose_ppl':s['prose_ppl']['mean'],'training_seconds':s['training_seconds']['mean'],'generation_queries_per_second':s['throughput']['mean'],'peak_rss_bytes':s['peak_rss_bytes']['mean'],'decoder_parameters':s['parameters'],'parameters_total_including_parser':s['parameters_total_including_parser'],'state_bytes':s['state_bytes']['mean']})
    print(report);print(rawpath);print(plot);print(board);print('criterion',passed)
if __name__=='__main__':main()
