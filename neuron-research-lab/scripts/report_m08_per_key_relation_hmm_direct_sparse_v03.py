"""Generate report, SVG and leaderboard for direct sparse HMM updates."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];raw=ROOT/'results/raw/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.json';d=json.loads(raw.read_text());s=d['summary'];cs=list(s);seeds=d['config']['evaluation_seeds'];cp='1536';final='3072';methods=d['config']['methods']
def acc(m,k):return statistics.mean(s[c][m][k]['accuracy']['mean'] for c in cs)
def paired(a,b):
 vals=[100*statistics.mean(s[c][a][cp]['accuracy']['per_seed'][i]-s[c][b][cp]['accuracy']['per_seed'][i] for c in cs) for i in range(len(seeds))]
 return statistics.mean(vals),statistics.stdev(vals),sum(v>0 for v in vals)
def state(m):return statistics.mean(s[c][m]['state_bytes_mean'] for c in cs)
def runtime(m):return 1000*statistics.mean(s[c][m]['median_seconds_per_episode'] for c in cs)
rows=[{'experiment':d['config']['experiment_id'],'method':m,'accuracy_first_shift_plus512_mean':acc(m,cp),'accuracy_final_mean':acc(m,final),'episode_time_ms':runtime(m),'state_bytes':state(m),'benchmark':'known_schedule_relational_query'} for m in methods]
leader=ROOT/'results/leaderboard/per_key_relation_hmm_direct_sparse.csv'
with leader.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
colors=['#f8961e','#43aa8b','#577590','#277da1','#b5179e','#f94144'];W,H=1150,620;L,R,T,B=90,25,70,120;pw,ph=W-L-R,H-T-B;x=[L+i*pw/(len(cs)-1) for i in range(len(cs))]
def y(v):return T+(90-v)/70*ph
p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>','<text x="575" y="30" text-anchor="middle" font-family="Arial" font-size="21" font-weight="bold">Direct sparse relation-posterior updates</text>','<text x="575" y="52" text-anchor="middle" font-family="Arial" font-size="13">Known-rate diagnostic • first shift +512 • six conditions • 10 paired seeds</text>']
for tick in range(20,91,10):
 yy=y(tick);p.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W-R}" y2="{yy:.1f}" stroke="#ddd"/><text x="{L-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
p.extend([f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#333"/>',f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#333"/>'])
for j,c in enumerate(cs):
 lines=c.replace('__','\n').replace('_',' ').splitlines();p.append(f'<text x="{x[j]:.1f}" y="{H-B+20}" text-anchor="middle" font-family="Arial" font-size="11">'+''.join(f'<tspan x="{x[j]:.1f}" dy="{0 if z==0 else 14}">{v}</tspan>' for z,v in enumerate(lines))+'</text>')
for i,m in enumerate(methods):
 pts=' '.join(f'{x[j]:.1f},{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}' for j,c in enumerate(cs));p.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i]}" stroke-width="2.5"/>')
 for j,c in enumerate(cs):p.append(f'<circle cx="{x[j]:.1f}" cy="{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}" r="4" fill="{colors[i]}"/>')
 lx=L+(i%3)*350;ly=H-40+(i//3)*18;p.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+22}" y2="{ly-4}" stroke="{colors[i]}" stroke-width="3"/><text x="{lx+28}" y="{ly}" font-family="Arial" font-size="11">{m.replace("_"," ")}</text>')
p.append('</svg>');plot=ROOT/'results/plots/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.svg';plot.write_text(''.join(p),encoding='utf-8')
table='| Method | Accuracy +512 | Final accuracy | State bytes | Runtime ms/episode |\n|---|---:|---:|---:|---:|\n'+''.join(f"| {r['method']} | {r['accuracy_first_shift_plus512_mean']*100:.2f}% | {r['accuracy_final_mean']*100:.2f}% | {r['state_bytes']:.0f} | {r['episode_time_ms']:.2f} |\n" for r in rows)
direct=paired('hmm_top4_direct_known','hmm_top4_known');hmm=paired('hmm_top4_direct_known','hmm_fp32_known');oracle=paired('hmm_fp32_known','top2_phase_oracle')
report=f'''# M08 Direct Sparse Relation HMM V03

- **Experiment ID:** {d['config']['experiment_id']}
- **Completed:** {d['completed_utc']}
- **Question:** Can top-m relation-state updates avoid dense reconstruction and improve CPU runtime without changing the approximation?
- **Hypothesis:** Direct updates over explicit values and residual mass preserve top-4 accuracy/state while reducing update overhead.

## Method

For `m=4`, the state stores four IDs, four probabilities, and residual mass uniformly distributed among omitted values. For explicit state probability pᵢ, relation revision predicts `qᵢ = A pᵢ + B`, with `A=1-r-r/(V−1)` and `B=r/(V−1)`. The omitted tail has per-value mass `R/(V−m)` and the same transition. Apply the observation likelihood `(1−n)` for the observed value and `n/(V−1)` otherwise, select the top four candidates among current explicit IDs and the observed/tail candidates, and normalize the remaining mass into R. This avoids allocating a dense V-vector; current implementation uses NumPy small arrays and Python selection.

Validation against the existing reconstruct-and-prune implementation: {d['validation']['direct_sparse']['steps']} events over changing rates; max posterior difference {d['validation']['direct_sparse']['posterior_max_error_vs_dense_reconstruction']:.2g}; query mismatches {d['validation']['direct_sparse']['query_mismatches']}; passed **{d['validation']['direct_sparse']['passed']}**. Brute-force HMM equation check max error {d['validation']['filter']['brute_force_posterior_max_error']:.2g}. Full evaluation is six conditions, ten fresh paired seeds, three episodes/seed/condition. All HMM variants received the known phase schedule, so results diagnose representation/implementation only.

## Results

Top-4 direct and reconstruct/prune versions both averaged **{acc('hmm_top4_direct_known',cp)*100:.2f}%** at shift+512; paired direct-minus-reference {direct[0]:+.3f}±{direct[1]:.3f} pp ({direct[2]}/10 positive). Direct sparse vs dense float32 was {hmm[0]:+.3f}±{hmm[1]:.3f} pp. State was {state('hmm_top4_direct_known'):.0f} B vs float32 {state('hmm_fp32_known'):.0f} B (60% smaller), and exact-rate top-2 {state('top2_phase_oracle'):.0f} B.

However, direct sparse measured **{runtime('hmm_top4_direct_known'):.2f} ms/episode**, slower than reconstruct/prune top-4 ({runtime('hmm_top4_known'):.2f} ms), float32 dense ({runtime('hmm_fp32_known'):.2f} ms), float16 dense ({runtime('hmm_fp16_known'):.2f} ms), and phase-oracle top-2 ({runtime('top2_phase_oracle'):.2f} ms). It preserves the storage reduction but does not improve actual runtime. Float16 remains the better compact HMM option here: {acc('hmm_fp16_known',cp)*100:.2f}% accuracy and {state('hmm_fp16_known'):.0f} B, although still slower/larger than top-2.

{table}

![Direct sparse per-condition accuracy comparison]({plot.as_posix()})

## Decision

The direct update is mathematically equivalent to reconstruct-and-prune on the tested stream, but the performance hypothesis failed: scalar Python bookkeeping and small NumPy allocations cost more than dense vector arithmetic at V=16. Top-4 retains the accuracy and memory trade-off, but is neither faster nor smaller than top-2. No overall efficiency win, and no online-rate or language-model evidence.

Also preserve two excluded smoke diagnostics: `...235926.json` failed sparse-filter equivalence (the first draft omitted a new observed candidate from sparse selection); `...000004.json` passed the corrected filter check but the runner instantiated the direct candidate densely. Neither informs the full benchmark.

Next investigate batched updates across keys or a compiled kernel so event updates are fused; benchmark at larger V and key counts where dense O(V) work is costly. Then integrate online rate hypotheses with no oracle schedule and compare fresh seeds. Advance toward language only after this memory primitive has a credible online accuracy/cost profile; the ultimate objective remains a trainable model that generates language.

## Artifacts

- Raw full run: `results/raw/{raw.name}`
- Report: `experiments/milestone_08/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.md`
- Plot: `results/plots/{plot.name}`
- Leaderboard: `results/leaderboard/{leader.name}`
- Runner/config: `scripts/run_m08_per_key_relation_hmm_direct_sparse_v03.py`, `experiment_configs/m08_per_key_relation_hmm_direct_sparse_v03.json`
- Implementation: `architectures/experimental/per_key_relation_hmm_v01.py`

Known phase rates are privileged. State estimate excludes process peak RSS; runtime is single-host CPU measurement.
'''
rp=ROOT/'experiments/milestone_08/M08-PER-KEY-RELATION-HMM-DIRECT-SPARSE-V03_20261205_000138.md';rp.write_text(report,encoding='utf-8')
print(json.dumps({'report':str(rp),'plot':str(plot),'leaderboard':str(leader),'direct_vs_reconstruct':direct,'direct_vs_dense':hmm,'dense_vs_top2':oracle},indent=2))
