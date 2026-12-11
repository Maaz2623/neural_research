from __future__ import annotations
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'results/raw/M03-SHIFTED-RELATIONAL-REPLAY-V01_V01.json';data=json.loads(source.read_text(encoding='utf-8'))
models=['edrn_v04_packed','last_write','brn_v06','mlp_online','mlp_replay'];seeds=data['config']['seeds'];by={}
for model in models:
    by[model]={}
    for seed in seeds:
        rows=[r for r in data['runs'] if r['model']==model and r['seed']==seed and r['task']>=4]
        by[model][seed]={metric:statistics.mean(r[metric] for r in rows if r[metric] is not None) for metric in ('accuracy','stable_retention','revision_accuracy')}
    by[model]['summary']={metric:{'mean':statistics.mean(by[model][s][metric] for s in seeds),'sd':statistics.stdev(by[model][s][metric] for s in seeds),'per_seed':[by[model][s][metric] for s in seeds]} for metric in ('accuracy','stable_retention','revision_accuracy')}
    first={r['seed']:r['accuracy'] for r in data['runs'] if r['model']==model and r['task']==1};final={r['seed']:r['accuracy'] for r in data['runs'] if r['model']==model and r['task']==data['config']['tasks']}
    changes=[final[s]-first[s] for s in seeds];by[model]['summary']['task1_to_task6_change']={'mean':statistics.mean(changes),'sd':statistics.stdev(changes),'per_seed':changes}
comparisons={}
for other in models[1:]:
    comparisons[f'edrn_minus_{other}']={}
    for metric in ('accuracy','stable_retention','revision_accuracy'):
        delta=[by['edrn_v04_packed'][s][metric]-by[other][s][metric] for s in seeds]
        comparisons[f'edrn_minus_{other}'][metric]={'mean':statistics.mean(delta),'sd':statistics.stdev(delta),'per_seed':delta,'positive_seeds':sum(x>0 for x in delta)}
processed={'analysis_id':'M03-SHIFTED-RELATIONAL-REPLAY-V01-SEED-AGGREGATION-CORRECTION','source_raw':source.name,'aggregation':'average stages 4–6 within each seed, then report mean ± sample SD across 5 seeds','by_model':by,'paired_edrn_contrasts':comparisons,'correction':'Original runner summary treated 15 task×seed observations as independent. Raw run rows are unchanged; this processed summary uses the seed as the independent unit.'}
out=ROOT/'results/processed'/f"{processed['analysis_id']}.json";out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(processed,indent=2),encoding='utf-8')
lines=[]
for model in models:
    s=by[model]['summary'];mem=statistics.mean(x['memory_bytes_estimate'][model] for x in data['seed_metadata'])
    lines.append(f"| {model} | {s['accuracy']['mean']:.3f} ± {s['accuracy']['sd']:.3f} | {s['stable_retention']['mean']:.3f} ± {s['stable_retention']['sd']:.3f} | {s['revision_accuracy']['mean']:.3f} ± {s['revision_accuracy']['sd']:.3f} | {s['task1_to_task6_change']['mean']:+.3f} ± {s['task1_to_task6_change']['sd']:.3f} | {mem:.0f} |")
report=ROOT/'experiments/milestone_03/M03-SHIFTED-RELATIONAL-REPLAY-V01_V01.md'
text=f"""# M03-SHIFTED-RELATIONAL-REPLAY-V01 — online relational learning under sequential shifts

- **Date:** 2026-12-11
- **Research question:** Under changing noisy input-output relations, which online learner adapts to revisions while retaining unchanged relations, and at what state/compute cost?
- **Hypothesis:** Packed EDRN will retain stable relations under one-off contradictory observations and revise confirmed relations with less state than replay MLP, while replay MLP will outperform online MLP on late overall accuracy.
- **Seeds:** {seeds}; identical generated streams per seed supplied to all learners.
- **Protocol:** {data['config']['keys']} relations and {data['config']['values']} categorical values across {data['config']['tasks']} stages. Stage 1 introduces all mappings. Later stages revise {data['config']['revision_fraction']:.0%} of keys with repeated observations; {data['config']['stable_noise_fraction']:.0%} of unchanged keys receive one contradictory observation. Observation-label noise is {data['config']['observation_noise']:.0%}. Evaluate every key after each stage.
- **Conditions:** Packed EDRN V0.4 (support 2), packed Bayesian BRN V0.6 (repeat/revision/noise priors .70/.20/.10), last-write table, online MLP, reservoir-replay MLP (capacity {data['config']['replay_capacity']}). Neural inputs are one-hot key IDs; parser is intentionally excluded.
- **Compute:** Both MLPs take one optimizer step per observation. Replay MLP adds one stored example per update after the buffer fills; examples processed are reported in raw results. Replay has a higher example compute budget.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy {data['environment']['numpy']}, CPU, 2 Torch threads.

## Late-stage results (stages 4–6 averaged within each seed; mean ± sample SD across 5 seeds)

| Model | Overall accuracy | Stable retention | Revision accuracy | Stage 1→6 accuracy change | Estimated state bytes |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

Paired late-stage contrasts (EDRN minus comparison):\n\n"""+"\n".join(f"- **{name}:** " + "; ".join(f"{metric} {vals['mean']:+.3f} ± {vals['sd']:.3f}, positive {vals['positive_seeds']}/5" for metric,vals in metrics.items()) for name,metrics in comparisons.items())+f"""

Stage 1→6 change is an endpoint trend diagnostic; it is not the standard task-wise forgetting metric because this benchmark revises a shared mapping instead of retaining separate task labels. Raw per-stage/per-seed data: `results/raw/{source.name}`. Corrected seed-level summary: `results/processed/{out.name}`.

## Interpretation and limits

The synthetic stream isolates update rules from parsing and language generation. EDRN's support threshold matches the two-repeat revision pattern and therefore may favor its mechanism. BRN priors are matched to generated rates. Replay adds one stored sample to each update, so its example compute is higher. EDRN retained more unchanged relations, while replay improved online MLP stable retention at a cost to revision accuracy. These results do not show general continual-learning superiority; the learner/task scale is small, and the memory systems receive symbolic keys directly.

## Reproduction

Run `python scripts/run_m03_shifted_relational_replay_v01.py` from `neuron-research-lab/`; then `python scripts/analyze_m03_shifted_relational_replay_v01.py` to regenerate the seed-level corrected summary. Experiment configuration is embedded in the runner and raw file.
"""
report.write_text(text,encoding='utf-8');print(json.dumps({'processed':str(out),'report':str(report),'paired_edrn_contrasts':comparisons},indent=2))
