"""Report corrected exclusive-event per-key posterior benchmark."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];raw=ROOT/'results/raw/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.json';d=json.loads(raw.read_text());s=d['summary'];cs=list(s);seeds=d['config']['evaluation_seeds'];cp='1536';final='3072';methods=d['config']['methods']
def acc(m,k):return statistics.mean(s[c][m][k]['accuracy']['mean'] for c in cs)
def state(m):return statistics.mean(s[c][m]['state_bytes_mean'] for c in cs)
def runtime(m):return 1000*statistics.mean(s[c][m]['median_seconds_per_episode'] for c in cs)
def paired(m,ref):
 x=[100*statistics.mean(s[c][m][cp]['accuracy']['per_seed'][i]-s[c][ref][cp]['accuracy']['per_seed'][i] for c in cs) for i in range(len(seeds))]
 return statistics.mean(x),statistics.stdev(x),sum(v>0 for v in x)
rows=[{'experiment':d['config']['experiment_id'],'method':m,'accuracy_first_shift_plus512_mean':acc(m,cp),'accuracy_final_mean':acc(m,final),'episode_time_ms':runtime(m),'state_bytes':state(m),'benchmark':'exclusive_generator_semantics_all_key_accuracy'} for m in methods]
leader=ROOT/'results/leaderboard/exclusive_per_key_posterior.csv'
with leader.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
colors=['#888','#d28b26','#577590','#f8961e','#277da1','#43aa8b','#7b2cbf','#f94144','#c1121f','#06a77d'];W,H=1250,660;L,R,T,B=95,25,72,125;pw,ph=W-L-R,H-T-B;x=[L+i*pw/(len(cs)-1) for i in range(len(cs))]
def y(v):return T+(90-v)/70*ph
p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>','<text x="625" y="30" text-anchor="middle" font-family="Arial" font-size="21" font-weight="bold">Exclusive-event Bayesian relation memory</text>','<text x="625" y="52" text-anchor="middle" font-family="Arial" font-size="13">Corrected generator semantics • first shift +512 • 6 conditions • 10 paired seeds</text>']
for tick in range(20,91,10):
 yy=y(tick);p.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W-R}" y2="{yy:.1f}" stroke="#ddd"/><text x="{L-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
p.extend([f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#333"/>',f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#333"/>'])
for j,c in enumerate(cs):
 lines=c.replace('__','\n').replace('_',' ').splitlines();p.append(f'<text x="{x[j]:.1f}" y="{H-B+20}" text-anchor="middle" font-family="Arial" font-size="10">'+''.join(f'<tspan x="{x[j]:.1f}" dy="{0 if z==0 else 13}">{v}</tspan>' for z,v in enumerate(lines))+'</text>')
for i,m in enumerate(methods):
 pts=' '.join(f'{x[j]:.1f},{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}' for j,c in enumerate(cs));p.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i]}" stroke-width="2.2"/>')
 for j,c in enumerate(cs):p.append(f'<circle cx="{x[j]:.1f}" cy="{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}" r="3.5" fill="{colors[i]}"/>')
 lx=L+(i%5)*225;ly=H-40+(i//5)*18;p.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+20}" y2="{ly-4}" stroke="{colors[i]}" stroke-width="3"/><text x="{lx+25}" y="{ly}" font-family="Arial" font-size="10">{m.replace("_"," ")}</text>')
p.append('</svg>');plot=ROOT/'results/plots/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.svg';plot.write_text(''.join(p),encoding='utf-8')
table='| Method | Shift +512 accuracy | Final accuracy | State bytes | Runtime ms/episode | Rate information |\n|---|---:|---:|---:|---:|---|\n'
priv={'exclusive_full_known_schedule':'True rates by phase','exclusive_sparse_top4_known_schedule':'True rates by phase','exclusive_full_frozen_calibrated':'Separate calibration, frozen','top2_phase_oracle':'True rates by phase','top2_exactbank_995':'Online rate hypotheses','collapsed_bank_995':'Online rate hypotheses','top2_window_512_128':'Rolling fit','top2_frozen':'Calibrated, frozen','brn_online_noise':'Online estimate','last_write':'None'}
for r in rows:table+=f"| {r['method']} | {r['accuracy_first_shift_plus512_mean']*100:.2f}% | {r['accuracy_final_mean']*100:.2f}% | {r['state_bytes']:.0f} | {r['episode_time_ms']:.2f} | {priv[r['method']]} |\n"
full=paired('exclusive_full_known_schedule','top2_phase_oracle');sparse=paired('exclusive_sparse_top4_known_schedule','top2_phase_oracle');frozen=paired('exclusive_full_frozen_calibrated','top2_frozen')
report=f'''# M08 Exclusive Per-Key Relation Posterior V04 — corrected event model

- **Experiment ID:** {d['config']['experiment_id']}
- **Completed:** {d['completed_utc']}
- **Reason for this rerun:** the previous HMM V01 treated revision and noise as sequential independent channels, but the dataset generator selects mutually exclusive revision, noise, or stable-observation events. V01–V03 HMM results are preserved but superseded for this benchmark.
- **Question:** Does a full categorical posterior over a key's latent relation preserve useful uncertainty better than top-2 under the actual generator?

## Corrected update rule

Let `p_y` be the current probability of the observed value `y`, `r` revision rate, `n` noise rate, and `V` value count. The generator's exclusive event semantics imply:

`w_y = p_y (1-r-n) + (1-p_y) r/(V-1)`

`w_z = p_z n/(V-1), z ≠ y`

Normalize `w` to obtain the posterior over current latent relations. This is the same exclusive-event posterior family implemented in the dense reference memory. Dense implementation equivalence passed over 600 events exactly (max error0; no query mismatch); sparse top-4 matched its top-m reference to {d['validation']['sparse_compression']['sparse_max_posterior_error_vs_topm_reference']:.2g} with zero query mismatches.

The rerun reused six off-grid shift/access conditions, separate calibration, ten fresh paired seeds, three episodes/seed/condition, and identical query snapshots. Full/sparse posterior versions with `known_schedule` receive true per-phase rates, matching `top2_phase_oracle`; this is a representation diagnostic. `frozen_calibrated` uses separate-stream estimates without online changes.

## Results

At first shift+512, the corrected full posterior averaged **{acc('exclusive_full_known_schedule',cp)*100:.2f}%**, top-4 sparse **{acc('exclusive_sparse_top4_known_schedule',cp)*100:.2f}%**, phase-oracle top-2 **{acc('top2_phase_oracle',cp)*100:.2f}%**, and online exact rate bank **{acc('top2_exactbank_995',cp)*100:.2f}%**. Full posterior paired differences: {full[0]:+.2f}±{full[1]:.2f} pp vs phase-oracle top-2 ({full[2]}/10 seeds positive), and {paired('exclusive_full_known_schedule','top2_exactbank_995')[0]:+.2f}±{paired('exclusive_full_known_schedule','top2_exactbank_995')[1]:.2f} pp vs exact bank. Sparse top-4 vs top-2: {sparse[0]:+.2f}±{sparse[1]:.2f} pp ({sparse[2]}/10 positive). Frozen full posterior was {acc('exclusive_full_frozen_calibrated',cp)*100:.2f}% vs frozen top-2 {acc('top2_frozen',cp)*100:.2f}%; paired {frozen[0]:+.2f}±{frozen[1]:.2f} pp ({frozen[2]}/10 positive), not a robust learned-rate gain.

{table}

![Corrected per-condition comparison]({plot.as_posix()})

## Decision

The corrected run retains the state-representation signal under known rate schedules, but the effect is modest and privileged. Dense full state costs {state('exclusive_full_known_schedule'):.0f} B vs {state('top2_phase_oracle'):.0f} B top-2 and runs {runtime('exclusive_full_known_schedule'):.2f} ms/episode vs {runtime('top2_phase_oracle'):.2f} ms. Top-4 cuts state to {state('exclusive_sparse_top4_known_schedule'):.0f} B but costs {runtime('exclusive_sparse_top4_known_schedule'):.2f} ms due Python/NumPy sparse work. Frozen calibration shows no consistent accuracy improvement. This is not yet an overall efficiency win, online-learning win, or language-model result.

The prior serial-channel HMM claims in V01, compression V02, and direct-sparse V03 are **superseded**, not erased: their raw files remain intact for audit, but those equations did not match the actual event generator. The corrected V04 is the valid result for this task.

Next: test a batched/compiled implementation of this corrected exclusive-event posterior at larger K and V, while retaining top-2 and exact rate-bank controls. Then learn rates online without phase schedule information. Keep synthetic memory work tied to the ultimate goal—trainable language generation—and do not call this a language result.

## Artifacts

- Raw corrected run: `results/raw/{raw.name}`
- Graph: `results/plots/{plot.name}`
- Leaderboard: `results/leaderboard/{leader.name}`
- Architecture: `architectures/experimental/per_key_exclusive_relation_posterior_v02.py`
- Runner/config: `scripts/run_m08_exclusive_per_key_posterior_v04.py`, `experiment_configs/m08_exclusive_per_key_posterior_v04.json`

State bytes are model-state estimates, not peak RSS. Runtime is descriptive CPU measurement; known rates are privileged.
'''
rp=ROOT/'experiments/milestone_08/M08-EXCLUSIVE-PER-KEY-POSTERIOR-V04_20261205_113159.md';rp.write_text(report,encoding='utf-8')
print(json.dumps({'report':str(rp),'plot':str(plot),'leaderboard':str(leader),'full_vs_phase_oracle':full,'sparse_vs_phase_oracle':sparse,'frozen_vs_top2':frozen},indent=2))
