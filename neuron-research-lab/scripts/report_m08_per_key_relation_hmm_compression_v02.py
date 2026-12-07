"""Create report, CSV and SVG for sparse/low-precision HMM compression."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];raw=ROOT/'results/raw/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115.json';d=json.loads(raw.read_text());s=d['summary'];cs=list(s);seeds=d['config']['evaluation_seeds'];cp='1536';final='3072';methods=d['config']['methods']
def acc(m,k):return statistics.mean(s[c][m][k]['accuracy']['mean'] for c in cs)
def state(m):return statistics.mean(s[c][m]['state_bytes_mean'] for c in cs)
def time_ms(m):return statistics.mean(s[c][m]['median_seconds_per_episode'] for c in cs)*1000
def paired(a,b):
 ds=[100*statistics.mean(s[c][a][cp]['accuracy']['per_seed'][i]-s[c][b][cp]['accuracy']['per_seed'][i] for c in cs) for i in range(len(seeds))]
 return statistics.mean(ds),statistics.stdev(ds),sum(x>0 for x in ds)
rows=[{'experiment':d['config']['experiment_id'],'method':m,'accuracy_first_shift_plus512_mean':acc(m,cp),'accuracy_final_mean':acc(m,final),'episode_time_ms':time_ms(m),'state_bytes':state(m),'benchmark':'all_key_query_accuracy_known_phase_rates'} for m in methods]
leader=ROOT/'results/leaderboard/per_key_relation_hmm_compression.csv'
with leader.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
colors=['#f8961e','#43aa8b','#277da1','#7b2cbf','#d62828','#f94144'];W,H=1150,630;L,R,T,B=90,30,70,120;pw,ph=W-L-R,H-T-B;x=[L+i*pw/(len(cs)-1) for i in range(len(cs))]
def y(v):return T+(90-v)/70*ph
p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>','<text x="575" y="29" text-anchor="middle" font-family="Arial" font-size="21" font-weight="bold">HMM posterior compression under known phase rates</text>','<text x="575" y="51" text-anchor="middle" font-family="Arial" font-size="13">First shift +512 • 6 conditions • 10 paired seeds • same observations</text>']
for tick in range(20,91,10):
 yy=y(tick);p.append(f'<line x1="{L}" y1="{yy:.1f}" x2="{W-R}" y2="{yy:.1f}" stroke="#ddd"/><text x="{L-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
p.extend([f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#333"/>',f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#333"/>'])
for j,c in enumerate(cs):
 label=c.replace('__','\n').replace('_',' ').splitlines();p.append(f'<text x="{x[j]:.1f}" y="{H-B+20}" text-anchor="middle" font-family="Arial" font-size="11">'+''.join(f'<tspan x="{x[j]:.1f}" dy="{0 if z==0 else 14}">{v}</tspan>' for z,v in enumerate(label))+'</text>')
for i,m in enumerate(methods):
 pts=' '.join(f'{x[j]:.1f},{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}' for j,c in enumerate(cs));p.append(f'<polyline points="{pts}" fill="none" stroke="{colors[i]}" stroke-width="2.5"/>')
 for j,c in enumerate(cs):p.append(f'<circle cx="{x[j]:.1f}" cy="{y(s[c][m][cp]["accuracy"]["mean"]*100):.1f}" r="4" fill="{colors[i]}"/>')
 lx=L+(i%3)*345;ly=H-40+(i//3)*18;p.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+22}" y2="{ly-4}" stroke="{colors[i]}" stroke-width="3"/><text x="{lx+29}" y="{ly}" font-family="Arial" font-size="11">{m.replace("_"," ")}</text>')
p.append('</svg>');plot=ROOT/'results/plots/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115.svg';plot.write_text(''.join(p),encoding='utf-8')
table='| Representation | Accuracy +512 | Final accuracy | State bytes | Runtime ms/episode |\n|---|---:|---:|---:|---:|\n'+''.join(f"| {r['method']} | {r['accuracy_first_shift_plus512_mean']*100:.2f}% | {r['accuracy_final_mean']*100:.2f}% | {r['state_bytes']:.0f} | {r['episode_time_ms']:.2f} |\n" for r in rows)
f16=paired('hmm_fp16_known','hmm_fp32_known');top8=paired('hmm_top8_known','hmm_fp32_known');top4=paired('hmm_top4_known','hmm_fp32_known');v1=paired('hmm_fp32_known','top2_phase_oracle')
report=f'''# M08 Per-Key Relation HMM Compression V02

- **Experiment ID:** {d['config']['experiment_id']}
- **Completed:** {d['completed_utc']}
- **Research question:** Can the full per-key Bayesian posterior be compressed without losing its representation gain?
- **Hypothesis:** Float16 storage and top-m-plus-residual encoding preserve shift accuracy with materially lower state.

## Changes and validation

Kept the V01 HMM transition/emission update unchanged. Compared float32 dense, float16 dense, and genuine sparse top-8/top-4 storage. Sparse state stores m categorical IDs and probabilities plus one uniform residual mass for all omitted values; on update it reconstructs the 16-way distribution, applies the exact posterior update, retains the m largest entries, and sums the remainder. Every HMM received true phase rates; this is an oracle-rate compression diagnostic. Six conditions, ten fresh paired seeds, three streams per seed/condition. The direct brute-force update check passed at {d['validation']['brute_force_posterior_max_error']:.2g} maximum posterior error.

## Results

Float32 HMM averaged **{acc('hmm_fp32_known',cp)*100:.2f}%** at shift+512. Float16 averaged **{acc('hmm_fp16_known',cp)*100:.2f}%**; paired difference {f16[0]:+.3f}±{f16[1]:.3f} pp ({f16[2]}/10 positive). Float16 reduced estimated state from {state('hmm_fp32_known'):.0f} to {state('hmm_fp16_known'):.0f} bytes ({100*(1-state('hmm_fp16_known')/state('hmm_fp32_known')):.1f}% reduction) with essentially unchanged measured runtime.

True top-8 sparse HMM averaged {acc('hmm_top8_known',cp)*100:.2f}% with {state('hmm_top8_known'):.0f} B state; paired vs float32 {top8[0]:+.3f}±{top8[1]:.3f} pp ({top8[2]}/10 positive). Top-4 averaged {acc('hmm_top4_known',cp)*100:.2f}%, {state('hmm_top4_known'):.0f} B state, paired difference {top4[0]:+.3f}±{top4[1]:.3f} pp ({top4[2]}/10 positive). Top-4 retains {100*state('hmm_top4_known')/state('hmm_fp32_known'):.1f}% of dense state, but increased runtime from {time_ms('hmm_fp32_known'):.2f} to {time_ms('hmm_top4_known'):.2f} ms/episode because sparse updates reconstruct and prune the vector in Python/NumPy. Top-8 is similarly slower.

Float32 HMM vs phase-oracle top-2 was {v1[0]:+.2f}±{v1[1]:.2f} pp ({v1[2]}/10 positive) in this same compression run. This remains an oracle-rate representation result.

{table}

![Compression accuracy comparison]({plot.as_posix()})

## Decision

**Useful efficiency result, no overall win.** Float16 preserves measured accuracy while nearly halving state. Top-4 residual compression preserves nearly all accuracy while cutting estimated state by about 60%, but is materially slower on CPU. Neither is smaller than the top-2 baseline (1,234 B); float16 and top-4 remain 2,217 B and 1,705 B. Known rates are privileged, and no online rate learner is present. Do not call these a superior neuron yet.

Next: implement a compiled/vectorized sparse update or use exact low-rank/residual updates that avoid reconstructing every omitted dimension. Then combine compact posterior with online rate hypotheses and evaluate with no known schedule. Include end-to-end CPU timing and process peak memory. The eventual target remains efficient continuous learning that can support language generation; this synthetic memory benchmark is only a building block.

## Artifacts

- Raw results: `results/raw/{raw.name}`
- Smoke run, one seed and excluded: `results/raw/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_234948.json`
- Plot: `results/plots/{plot.name}`
- Leaderboard: `results/leaderboard/{leader.name}`
- Runner/config: `scripts/run_m08_per_key_relation_hmm_compression_v02.py`, `experiment_configs/m08_per_key_relation_hmm_compression_v02.json`
- Architecture: `architectures/experimental/per_key_relation_hmm_v01.py`

State values are model estimates, runtime is single-machine CPU timing. HMM known-rate performance is not deployable performance.
'''
rp=ROOT/'experiments/milestone_08/M08-PER-KEY-RELATION-HMM-COMPRESSION-V02_20261204_235115.md';rp.write_text(report,encoding='utf-8')
print(json.dumps({'report':str(rp),'plot':str(plot),'paired_fp16':f16,'paired_top8':top8,'paired_top4':top4,'paired_fp32_vs_top2':v1},indent=2))
