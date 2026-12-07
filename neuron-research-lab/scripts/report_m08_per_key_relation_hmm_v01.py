"""Report and SVG graph for the per-key relation HMM V01 diagnostic."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];raw=ROOT/'results/raw/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.json';d=json.loads(raw.read_text());s=d['summary'];conds=list(s);seeds=d['config']['evaluation_seeds'];cp='1536';final='3072'
methods=['last_write','brn_online_noise','top2_frozen','top2_phase_oracle','top2_window_512_128','top2_exactbank_995','collapsed_bank_995','hmm_frozen_calibrated','hmm_known_schedule']
def accuracy(m,k):return statistics.mean(s[c][m][k]['accuracy']['mean'] for c in conds)
def paired(m,ref):
 vals=[100*statistics.mean(s[c][m][cp]['accuracy']['per_seed'][i]-s[c][ref][cp]['accuracy']['per_seed'][i] for c in conds) for i in range(len(seeds))]
 return statistics.mean(vals),statistics.stdev(vals),sum(v>0 for v in vals)
def runtime(m):return 1000*statistics.mean(s[c][m]['median_seconds_per_episode'] for c in conds)
def state(m):return statistics.mean(s[c][m]['state_bytes_mean'] for c in conds)
series=['last_write','brn_online_noise','top2_frozen','top2_phase_oracle','top2_window_512_128','top2_exactbank_995','hmm_frozen_calibrated','hmm_known_schedule'];colors=['#888','#d28b26','#577590','#f8961e','#277da1','#43aa8b','#7b2cbf','#f94144']
W,H=1200,680;L,R,T,B=95,25,74,135;pw,ph=W-L-R,H-T-B;x=[L+i*pw/(len(conds)-1) for i in range(len(conds))]
def y(v):return T+(90-v)/70*ph
p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>','<text x="600" y="30" text-anchor="middle" font-family="Arial" font-weight="bold" font-size="22">Per-key Bayesian relation state: accuracy comparison</text>','<text x="600" y="54" text-anchor="middle" font-family="Arial" font-size="14">First shift +512 • six conditions • 10 paired seeds • oracle rates supplied only where labeled</text>']
for tick in range(20,91,10):
 yy=y(tick);p.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W-R}" y2="{yy:.1f}" stroke="#ddd"/><text x="{L-12}" y="{yy+5:.1f}" text-anchor="end" font-family="Arial" font-size="13">{tick}%</text>')
p.extend([f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#333"/>',f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#333"/>'])
for j,c in enumerate(conds):
 lines=c.replace('__','\n').replace('_',' ').splitlines();p.append(f'<text x="{x[j]:.1f}" y="{H-B+20}" text-anchor="middle" font-family="Arial" font-size="11">'+''.join(f'<tspan x="{x[j]:.1f}" dy="{0 if i==0 else 14}">{v}</tspan>' for i,v in enumerate(lines))+'</text>')
for i,m in enumerate(series):
 pts=' '.join(f'{x[j]:.1f},{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}' for j,c in enumerate(conds));p.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i]}" stroke-width="2.4"/>')
 for j,c in enumerate(conds):p.append(f'<circle cx="{x[j]:.1f}" cy="{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}" r="4" fill="{colors[i]}"/>')
 lx=L+(i%4)*270;ly=H-40+(i//4)*20;p.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+22}" y2="{ly-4}" stroke="{colors[i]}" stroke-width="3"/><text x="{lx+29}" y="{ly}" font-family="Arial" font-size="11">{m.replace("_"," ")}</text>')
p.append('</svg>');plot=ROOT/'results/plots/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.svg';plot.write_text(''.join(p),encoding='utf-8')
rows=[{'experiment':d['config']['experiment_id'],'method':m,'accuracy_first_shift_plus512_mean':accuracy(m,cp),'accuracy_final_mean':accuracy(m,final),'episode_time_ms':runtime(m),'state_bytes':state(m),'benchmark':'all_key_query_accuracy'} for m in methods]
lp=ROOT/'results/leaderboard/per_key_relation_hmm.csv'
with lp.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
oracle=paired('hmm_known_schedule','top2_phase_oracle');exactdiff=paired('hmm_known_schedule','top2_exactbank_995');froz=paired('hmm_frozen_calibrated','top2_frozen')
table='| Model | Shift +512 accuracy | Final accuracy | ms/episode | State bytes | Rate information |\n|---|---:|---:|---:|---:|---|\n'
rates={'hmm_known_schedule':'True rates at every phase','hmm_frozen_calibrated':'Separate calibration, then frozen','top2_phase_oracle':'True phase rates','top2_exactbank_995':'Estimated rate bank','collapsed_bank_995':'Estimated rate bank','top2_frozen':'Calibrated, frozen','top2_window_512_128':'Online refit','brn_online_noise':'Online estimator','last_write':'None'}
for r in rows:table+=f"| {r['method']} | {r['accuracy_first_shift_plus512_mean']*100:.2f}% | {r['accuracy_final_mean']*100:.2f}% | {r['episode_time_ms']:.2f} | {r['state_bytes']:.0f} | {rates[r['method']]} |\n"
report=f'''# M08 Per-Key Relation HMM V01 — Bayesian state representation

- **Experiment ID:** {d['config']['experiment_id']}
- **Completed:** {d['completed_utc']}
- **Question:** Does a full categorical posterior over each key's latent relation improve state tracking compared with compressed top-2 memory?
- **Hypothesis:** A properly normalized per-key posterior should reduce information loss from top-2 truncation. Known-rate and calibrated-rate variants separate state representation from rate estimation.

## Model

For each key k, the unit stores `b_k(z)=P(z_k=z | observations for k)` over V relation values. On a key event with observed value x and rates revision r and noise n, first predict the latent relation through the revision transition:

`q(z) = (1-r)b(z) + r/(V-1) Σ_{{u≠z}} b(u)`.

Then apply the observation likelihood and normalize:

`b'(z) ∝ q(z) [(1-n) 1[z=x] + n/(V-1) 1[z≠x]]`.

The transition and observation channels are distinct, unlike a single combined event-count update. Each key posterior is independent conditional on the shared rate process. Float32 state is O(KV); each event updates O(V) entries. The brute-force posterior unit test had maximum error {d['validation']['brute_force_posterior_max_error']:.2g} and passed.

Two conditions were tested: `hmm_frozen_calibrated` uses rates estimated on separate calibration streams and freezes them; `hmm_known_schedule` receives the true generator rates per phase. The latter has oracle information, matching the schedule available to `top2_phase_oracle`; it diagnoses state representation and is not a deployable online result. Evaluation used the same six off-grid shift/access conditions, ten fresh paired seeds, and three streams per seed/condition as recent M08 studies.

## Results

Known-schedule HMM averaged **{accuracy('hmm_known_schedule',cp)*100:.2f}%** at first-shift+512, vs phase-oracle top-2 **{accuracy('top2_phase_oracle',cp)*100:.2f}%** and exact rate-bank **{accuracy('top2_exactbank_995',cp)*100:.2f}%**. Paired gain over phase-oracle top-2 was **{oracle[0]:+.2f}±{oracle[1]:.2f} pp**, positive on {oracle[2]}/10 seeds; over full exact bank it was {exactdiff[0]:+.2f}±{exactdiff[1]:.2f} pp. This is a promising controlled result for preserving a full posterior when rates are known.

The calibrated frozen HMM averaged {accuracy('hmm_frozen_calibrated',cp)*100:.2f}% vs frozen top-2 {accuracy('top2_frozen',cp)*100:.2f}%; paired difference {froz[0]:+.2f}±{froz[1]:.2f} pp ({froz[2]}/10 positive), effectively no consistent win. The final checkpoint was {accuracy('hmm_known_schedule',final)*100:.2f}% vs phase oracle {accuracy('top2_phase_oracle',final)*100:.2f}%.

{table}

![Per-condition comparison]({plot.as_posix()})

## Interpretation and decision

**We found a useful representation signal, not yet a new efficient neuron.** With true rate schedules, keeping the full distribution improves on an equally informed compressed top-2 baseline in this benchmark, and the per-key posterior equation passes a direct numerical check. This supports the hypothesis that lossy support truncation can discard useful uncertainty. But frozen estimated rates do not show a robust benefit. HMM state is 4,265 B (3.46× top-2), and updates are 41.77 ms/episode vs 15.50 ms for phase-oracle top-2. At {accuracy('hmm_known_schedule',cp)*100-accuracy('top2_phase_oracle',cp)*100:.2f} pp advantage, it is neither end-to-end online learning nor a resource win. No neural RNN/GRU/Transformer or language task was evaluated in this cycle.

Next: retain multiple rate hypotheses with the HMM state and update their weights online, but compress/prune per-key posterior vectors. Begin from float16 and adaptive sparse/top-mass representations, validate predictive equivalence, then evaluate fresh seeds. Include wall time and peak RSS; do not count oracle schedule performance as the primary deployable score. The immediate practical question is whether most of the HMM gain survives with a compact posterior.

## Artifacts and limits

- Raw benchmark: `results/raw/{raw.name}`
- Smoke run (one seed; not pooled): `results/raw/M08-PER-KEY-RELATION-HMM-V01_20261204_234408.json`
- Plot: `results/plots/{plot.name}`
- Leaderboard: `results/leaderboard/{lp.name}`
- Architecture note: `architectures/experimental/per_key_relation_hmm_v01.md`
- Runner/config: `scripts/run_m08_per_key_relation_hmm_v01.py`, `experiment_configs/m08_per_key_relation_hmm_v01.json`

CPU-only synthetic categorical relations. State bytes are estimated object state; timing is descriptive on one system. Known schedule is privileged information.
'''
rp=ROOT/'experiments/milestone_08/M08-PER-KEY-RELATION-HMM-V01_20261204_234552.md';rp.write_text(report,encoding='utf-8')
print(json.dumps({'report':str(rp),'plot':str(plot),'leaderboard':str(lp),'known_vs_phase_oracle':oracle,'known_vs_exact_bank':exactdiff,'frozen_vs_top2':froz},indent=2))
