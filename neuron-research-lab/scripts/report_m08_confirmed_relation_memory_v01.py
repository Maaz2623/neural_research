"""Create the report and comparison plot for confirmed-relation-memory V01."""
import csv, json, statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'results/raw/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.json'
data=json.loads(RAW.read_text(encoding='utf-8'))
summary=data['summary']; conditions=list(summary); seeds=data['config']['evaluation_seeds']
cp='1536'; final='3072'
methods=['last_write','brn_online_noise','top2_frozen','top2_phase_oracle','top2_window_512_128','top2_bocpd','full_exact_bank_995','top2_pruned_6','collapsed_bank_995','confirmation_gate_2','confirmation_gate_3']
def agg(method, checkpoint, condition_set=conditions):
    vals=[summary[c][method][checkpoint]['accuracy']['mean'] for c in condition_set]
    return statistics.mean(vals)
def paired(method, ref, checkpoint):
    ds=[]
    for i,_seed in enumerate(seeds):
        own=[];base=[]
        for c in conditions:
            own.extend(summary[c][method][checkpoint]['accuracy']['per_seed'][i:i+1])
            base.extend(summary[c][ref][checkpoint]['accuracy']['per_seed'][i:i+1])
        ds.append((statistics.mean(own)-statistics.mean(base))*100)
    return statistics.mean(ds),statistics.stdev(ds),sum(x>0 for x in ds)
def mean_runtime(method):return statistics.mean(summary[c][method]['median_seconds_per_episode'] for c in conditions)*1000
def mean_state(method):return statistics.mean(summary[c][method]['state_bytes_mean'] for c in conditions)

outdir=ROOT/'experiments/milestone_08';outdir.mkdir(parents=True,exist_ok=True)
plot=ROOT/'results/plots/M08-CONFIRMED-RELATION-MEMORY-V01_20261204_182203.svg';plot.parent.mkdir(parents=True,exist_ok=True)
colors={'last_write':'#888888','brn_online_noise':'#d28b26','top2_frozen':'#577590','top2_window_512_128':'#277da1','full_exact_bank_995':'#43aa8b','collapsed_bank_995':'#7b2cbf','confirmation_gate_2':'#f94144','confirmation_gate_3':'#9d0208'}
series=['last_write','brn_online_noise','top2_frozen','top2_window_512_128','full_exact_bank_995','collapsed_bank_995','confirmation_gate_2','confirmation_gate_3']
W,H=1200,650;left,right,top,bottom=95,30,80,135;pw,ph=W-left-right,H-top-bottom
xpos=[left+i*pw/(len(conditions)-1) for i in range(len(conditions))]
def sy(v):return top+(90-v)/70*ph
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>',
 '<text x="600" y="35" text-anchor="middle" font-family="Arial" font-size="22" font-weight="bold">Confirmation-gated writes: first shift +512 updates</text>',
 '<text x="600" y="59" text-anchor="middle" font-family="Arial" font-size="14">All-key accuracy across six conditions • 10 evaluation seeds</text>']
for tick in range(20,91,10):
    y=sy(tick);parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W-right}" y2="{y:.1f}" stroke="#dddddd"/><text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="13">{tick}%</text>')
parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{H-bottom}" stroke="#333"/><line x1="{left}" y1="{H-bottom}" x2="{W-right}" y2="{H-bottom}" stroke="#333"/>')
for i,c in enumerate(conditions):
    label=c.replace('__','\n').replace('_',' ');lines=label.splitlines();y=H-bottom+22
    parts.append(f'<text x="{xpos[i]:.1f}" y="{y}" text-anchor="middle" font-family="Arial" font-size="12">'+''.join(f'<tspan x="{xpos[i]:.1f}" dy="{0 if j==0 else 15}">{line}</tspan>' for j,line in enumerate(lines))+'</text>')
for si,m in enumerate(series):
    vals=[summary[c][m][cp]['accuracy']['mean']*100 for c in conditions]
    points=' '.join(f'{xpos[i]:.1f},{sy(vals[i]):.1f}' for i in range(len(vals)))
    parts.append(f'<polyline points="{points}" fill="none" stroke="{colors[m]}" stroke-width="2.5"/>')
    for i,val in enumerate(vals):parts.append(f'<circle cx="{xpos[i]:.1f}" cy="{sy(val):.1f}" r="4" fill="{colors[m]}"/>')
    lx=left+(si%4)*270;ly=H-42+(si//4)*20
    parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+24}" y2="{ly-4}" stroke="{colors[m]}" stroke-width="3"/><text x="{lx+31}" y="{ly}" font-family="Arial" font-size="12">{m.replace("_"," ")}</text>')
parts.append('</svg>');plot.write_text(''.join(parts),encoding='utf-8')

rows=[]
for m in methods:
    rows.append({'experiment':data['config']['experiment_id'],'method':m,'accuracy_first_shift_plus512_mean':agg(m,cp),'accuracy_final_mean':agg(m,final),'episode_time_ms':mean_runtime(m),'state_bytes':mean_state(m),'benchmark':'all_key_query_accuracy'})
csvpath=ROOT/'results/leaderboard/confirmed_relation_memory.csv';csvpath.parent.mkdir(parents=True,exist_ok=True)
with csvpath.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

g2c=paired('confirmation_gate_2','collapsed_bank_995',cp);g3c=paired('confirmation_gate_3','collapsed_bank_995',cp)
noise=[c for c in conditions if 'noise_off_grid' in c];revision=[c for c in conditions if 'revision_off_grid' in c]
noise_diffs={c:(summary[c]['confirmation_gate_2'][cp]['accuracy']['mean']-summary[c]['collapsed_bank_995'][cp]['accuracy']['mean'])*100 for c in noise}
rev_diffs={c:(summary[c]['confirmation_gate_2'][cp]['accuracy']['mean']-summary[c]['collapsed_bank_995'][cp]['accuracy']['mean'])*100 for c in revision}
criterion=data['predeclared_criteria_check']
report=f'''# M08 confirmed-relation memory V01 — confirmation-gated writes

- **Experiment ID:** {data['config']['experiment_id']}
- **Completed:** {data['completed_utc']}
- **Question:** Does delaying an out-of-support key/value write until local recurrence reject one-off noise without blocking real relation revisions?
- **Hypothesis:** A recurrence gate of two would improve accuracy by at least 1 percentage point in both noise-shift conditions while losing no more than 1 point in revision-shift conditions; state ≤3× frozen top-2 and runtime ≤1.25× collapsed memory.
- **Version:** `ConfirmedRelationMemoryV01`, preserved in `architectures/experimental/confirmed_relation_memory_v01.py`.

## Design and reproducibility

The candidate shares the collapsed event-likelihood bank's online revision/noise-rate posterior. Each key stores at most one pending value outside its retained top-2 support. The first observation is held; a matching recurrence commits the pending evidence and current event to the categorical posterior. Pending candidates expire after {data['config']['pending_timeout']} key-local observations. Thresholds 2 and 3 are compared. Rate evidence updates on every event. Calibration uses five separate seeds; evaluation uses ten fresh seeds, three streams per seed and condition, two access patterns, and three off-grid change profiles. Checkpoints include the first-shift +512 point (1,536 updates) and final point (3,072 updates). All methods receive identical generated streams.

Stationary equivalence validation used {data['validation']['events']} repeated events: rate error {data['validation']['rate_error']:.3g}; query mismatches {data['validation']['query_mismatches']}; passed = **{data['validation']['passed']}**. The runner is `scripts/run_m08_confirmed_relation_memory_v01.py`; configuration is `experiment_configs/m08_confirmed_relation_memory_v01.json`.

## Results

Across six condition cells at the primary 1,536-update checkpoint, threshold 2 averaged **{agg('confirmation_gate_2',cp)*100:.2f}%**, versus collapsed bank **{agg('collapsed_bank_995',cp)*100:.2f}%**, rolling-window refit **{agg('top2_window_512_128',cp)*100:.2f}%**, dense exact bank **{agg('full_exact_bank_995',cp)*100:.2f}%**, and phase oracle **{agg('top2_phase_oracle',cp)*100:.2f}%**. Threshold 3 averaged **{agg('confirmation_gate_3',cp)*100:.2f}%**. At the final 3,072-update checkpoint, threshold 2 averaged {agg('confirmation_gate_2',final)*100:.2f}% vs collapsed {agg('collapsed_bank_995',final)*100:.2f}%.

Paired seed-level difference for threshold 2 vs collapsed at the primary point: **{g2c[0]:+.2f} ± {g2c[1]:.2f} percentage points**, positive in {g2c[2]}/10 seeds. Threshold 3: {g3c[0]:+.2f} ± {g3c[1]:.2f} pp, positive in {g3c[2]}/10.

The two noise-shift condition differences for threshold 2 vs collapsed were {', '.join(f'{c}: {d:+.2f} pp' for c,d in noise_diffs.items())}. The two revision-shift differences were {', '.join(f'{c}: {d:+.2f} pp' for c,d in rev_diffs.items())}. Thus noise protection was observed, but the revision hit was large: worst regression {criterion['max_revision_shift_accuracy_regression_pp']:.2f} pp.

Mean measured runtime / estimated state across conditions:

| Method | Shift +512 accuracy | Final accuracy | ms/episode | State bytes |
|---|---:|---:|---:|---:|
'''+''.join(f"| {r['method']} | {r['accuracy_first_shift_plus512_mean']*100:.2f}% | {r['accuracy_final_mean']*100:.2f}% | {r['episode_time_ms']:.2f} | {r['state_bytes']:.0f} |\n" for r in rows if r['method'] in ['last_write','brn_online_noise','top2_frozen','top2_window_512_128','full_exact_bank_995','collapsed_bank_995','confirmation_gate_2','confirmation_gate_3'])+f'''
![Per-condition accuracy comparison]({plot.as_posix()})

## Decision

**The proposed fix failed its predeclared composite criterion.** Threshold 2 met the two noise-condition gain checks, stayed within the state budget ({criterion['max_state_multiple_frozen_top2']:.2f}× frozen top-2), and stayed within the runtime budget ({criterion['max_runtime_multiple_collapsed']:.3f}× collapsed), but failed revision tolerance by {criterion['max_revision_shift_accuracy_regression_pp']:.2f} pp. Threshold 3 is worse at detecting revisions. We do not claim a baseline win or a superior neuron.

The mechanism exposes the core weakness: local recurrence is not a reliable discriminator between noise and a true change when both can repeat, and a strict gate incurs adaptation delay. The next candidate should use **confidence-weighted provisional evidence**: update a bounded per-key posterior immediately, but let evidence accumulate across separated events and decay with time; query from stable+provisional belief rather than freezing the stable relation. Calibrate its threshold on separate validation seeds, then compare on fresh seeds using the same criteria. Preserve this gate as a negative-result baseline.

## Environment and artifacts

Python {data['environment']['python'].split()[0]}, NumPy {data['environment']['numpy']}, {data['environment']['cpu'] or data['environment']['platform']}, CPU-only. Software package versions and full per-seed measurements are retained in the raw JSON. Runtime is a single-machine descriptive measurement; state bytes are the architecture's estimate, not process peak RSS. Synthetic key/value streams only; this is not language-model evidence.

- Raw: `results/raw/{RAW.name}`
- Graph: `results/plots/{plot.name}`
- Leaderboard: `results/leaderboard/confirmed_relation_memory.csv`
- Runner/config: `scripts/run_m08_confirmed_relation_memory_v01.py`, `experiment_configs/m08_confirmed_relation_memory_v01.json`
'''
reportpath=outdir/f"{data['config']['experiment_id']}_20261204_182203.md";reportpath.write_text(report,encoding='utf-8')
print(json.dumps({'report':str(reportpath),'plot':str(plot),'leaderboard':str(csvpath),'aggregate_primary':{m:agg(m,cp) for m in methods},'paired_gate2_vs_collapsed':g2c,'noise_diffs':noise_diffs,'revision_diffs':rev_diffs},indent=2))
