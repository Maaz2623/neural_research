"""Create report and SVG plot for the V02 provisional candidate benchmark."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];raw=ROOT/'results/raw/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.json';d=json.loads(raw.read_text());s=d['summary'];conds=list(s);seeds=d['config']['evaluation_seeds'];cp='1536';final='3072'
methods=['last_write','brn_online_noise','top2_frozen','top2_phase_oracle','top2_window_512_128','full_exact_bank_995','collapsed_bank_995','queryable_provisional']
def acc(m,cpt):return statistics.mean(s[c][m][cpt]['accuracy']['mean'] for c in conds)
def paired(m,ref):
 x=[100*statistics.mean(s[c][m][cp]['accuracy']['per_seed'][i]-s[c][ref][cp]['accuracy']['per_seed'][i] for c in conds) for i in range(len(seeds))]
 return statistics.mean(x),statistics.stdev(x),sum(v>0 for v in x)
def rt(m):return 1000*statistics.mean(s[c][m]['median_seconds_per_episode'] for c in conds)
def state(m):return statistics.mean(s[c][m]['state_bytes_mean'] for c in conds)
colors=['#888888','#d28b26','#577590','#277da1','#43aa8b','#7b2cbf','#b5179e','#f94144'];series=['last_write','brn_online_noise','top2_frozen','top2_window_512_128','full_exact_bank_995','collapsed_bank_995','queryable_provisional']
W,H=1150,620;L,R,T,B=90,25,70,120;pw,ph=W-L-R,H-T-B;x=[L+i*pw/(len(conds)-1) for i in range(len(conds))]
def y(v):return T+(90-v)/70*ph
p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>','<text x="575" y="30" text-anchor="middle" font-family="Arial" font-weight="bold" font-size="21">Queryable provisional relation memory V02</text>','<text x="575" y="52" text-anchor="middle" font-family="Arial" font-size="13">All-key accuracy at first-shift +512 • six conditions • 10 evaluation seeds</text>']
for tick in range(20,91,10):
 yy=y(tick);p.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W-R}" y2="{yy:.1f}" stroke="#ddd"/><text x="{L-12}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
p.extend([f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#333"/>',f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#333"/>'])
for i,c in enumerate(conds):
 lines=c.replace('__','\n').replace('_',' ').splitlines();p.append(f'<text x="{x[i]:.1f}" y="{H-B+19}" text-anchor="middle" font-family="Arial" font-size="11">'+''.join(f'<tspan x="{x[i]:.1f}" dy="{0 if j==0 else 14}">{v}</tspan>' for j,v in enumerate(lines))+'</text>')
for i,m in enumerate(series):
 pts=' '.join(f'{x[j]:.1f},{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}' for j,c in enumerate(conds));p.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i]}" stroke-width="2.5"/>')
 for j,c in enumerate(conds):p.append(f'<circle cx="{x[j]:.1f}" cy="{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}" r="3.5" fill="{colors[i]}"/>')
 lx=L+(i%4)*260;ly=H-37+(i//4)*18;p.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+20}" y2="{ly-4}" stroke="{colors[i]}" stroke-width="3"/><text x="{lx+26}" y="{ly}" font-family="Arial" font-size="11">{m.replace("_"," ")}</text>')
p.append('</svg>');plot=ROOT/'results/plots/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.svg';plot.write_text(''.join(p),encoding='utf-8')
rows=[{'experiment':d['config']['experiment_id'],'method':m,'accuracy_first_shift_plus512_mean':acc(m,cp),'accuracy_final_mean':acc(m,final),'episode_time_ms':rt(m),'state_bytes':state(m),'benchmark':'all_key_query_accuracy'} for m in methods]
lp=ROOT/'results/leaderboard/queryable_provisional_memory.csv'
with lp.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
against={m:paired('queryable_provisional',m) for m in ['collapsed_bank_995','full_exact_bank_995','top2_window_512_128','brn_online_noise']};crit=d['predeclared_criteria_check']
table='| Method | Shift +512 | Final | ms/episode | State bytes |\n|---|---:|---:|---:|---:|\n'+''.join(f"| {r['method']} | {r['accuracy_first_shift_plus512_mean']*100:.2f}% | {r['accuracy_final_mean']*100:.2f}% | {r['episode_time_ms']:.2f} | {r['state_bytes']:.0f} |\n" for r in rows)
noise=[c for c in conds if 'noise_off_grid' in c];revision=[c for c in conds if 'revision_off_grid' in c]
report=f'''# M08 queryable provisional relation memory V02

- **Experiment ID:** {d['config']['experiment_id']}
- **Completed:** {d['completed_utc']}
- **Question:** Can a queryable provisional relation avoid V01's revision delay while filtering noise?
- **Hypothesis:** Rate-weighted provisional evidence would improve both noise-shift cells over collapsed memory without harming revision-shift accuracy.
- **Candidate:** one stable top-2 distribution plus one provisional candidate and scalar log odds; evidence decay λ={d['config']['provisional_evidence_decay']}.

## Method

For the first unsupported value, initialize log odds `L=log(r/n)`. Matching candidate events update `L ← λL + log(1-r-n) − log(n/(V−1))`; stable-support events push odds down using the configured likelihood ratio. The query mixes stable mode and candidate using `σ(L)`. Unsupported values are not written into stable memory; the shared event-rate posterior continues updating. This is an approximate, single-candidate model rather than the exact latent-state posterior. The benchmark used the same six off-grid access/change cells, separate calibration data, ten fresh evaluation seeds and three episodes per seed/cell. Full configuration and raw per-seed metrics are retained.

Stationary equivalence validation passed: rate error {d['validation']['rate_error']:.3g}, stable query mismatches {d['validation']['stable_query_mismatches']} over {d['validation']['events']} events.

## Results

At first-shift+512, V02 averaged **{acc('queryable_provisional',cp)*100:.2f}%**, versus collapsed memory **{acc('collapsed_bank_995',cp)*100:.2f}%**, rolling-window refit **{acc('top2_window_512_128',cp)*100:.2f}%**, full exact bank **{acc('full_exact_bank_995',cp)*100:.2f}%**, and BRN online-noise **{acc('brn_online_noise',cp)*100:.2f}%**. At final checkpoint V02 averaged {acc('queryable_provisional',final)*100:.2f}% vs collapsed {acc('collapsed_bank_995',final)*100:.2f}%.

Paired V02 differences: collapsed {against['collapsed_bank_995'][0]:+.2f}±{against['collapsed_bank_995'][1]:.2f} pp ({against['collapsed_bank_995'][2]}/10 seeds positive); full exact {against['full_exact_bank_995'][0]:+.2f}±{against['full_exact_bank_995'][1]:.2f}; window {against['top2_window_512_128'][0]:+.2f}±{against['top2_window_512_128'][1]:.2f}; BRN {against['brn_online_noise'][0]:+.2f}±{against['brn_online_noise'][1]:.2f}.

Noise cells vs collapsed: {', '.join(f'{c} {((s[c]["queryable_provisional"][cp]["accuracy"]["mean"]-s[c]["collapsed_bank_995"][cp]["accuracy"]["mean"])*100):+.2f} pp' for c in noise)}. Revision cells: {', '.join(f'{c} {((s[c]["queryable_provisional"][cp]["accuracy"]["mean"]-s[c]["collapsed_bank_995"][cp]["accuracy"]["mean"])*100):+.2f} pp' for c in revision)}.

{table}

![Per-condition baseline comparison]({plot.as_posix()})

## Decision

V02 **failed** the predeclared criteria: {crit['noise_conditions_gain_1pp_over_collapsed']}/2 noise cells gained ≥1 pp, worst revision-cell loss {crit['max_revision_shift_accuracy_regression_pp']:.2f} pp; state {crit['max_state_multiple_frozen_top2']:.2f}× frozen top-2 and runtime {crit['max_runtime_multiple_collapsed']:.3f}× collapsed met their caps. It did not beat any of the selected adaptive-memory baselines at the primary point. The one-candidate score is not a proper posterior over competing relation histories; immediate queryability alone does not fix calibration.

Next: test a proper per-key categorical state posterior with explicit competing relation hypotheses. Use known transition rates as an oracle diagnostic first, then estimated rates. The full exact likelihood bank is currently strongest here; prune/compress its latent history representation rather than adding another heuristic gate. Preserve V01/V02 as negative controls.

## Artifacts and limits

- Raw benchmark: `results/raw/{raw.name}`
- One-seed smoke run (not pooled): `results/raw/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182748.json`
- Plot: `results/plots/{plot.name}`
- Leaderboard: `results/leaderboard/{lp.name}`
- Runner/config: `scripts/run_m08_queryable_provisional_v02.py`, `experiment_configs/m08_queryable_provisional_v02.json`

CPU-only synthetic key/value memory task; results do not establish language-model performance. Estimated state is not process peak RSS; timing is single-machine descriptive data.
'''
rp=ROOT/'experiments/milestone_08/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.md';rp.write_text(report,encoding='utf-8')
print(json.dumps({'report':str(rp),'plot':str(plot),'leaderboard':str(lp),'paired':against,'accuracy':{m:acc(m,cp) for m in methods}},indent=2))
