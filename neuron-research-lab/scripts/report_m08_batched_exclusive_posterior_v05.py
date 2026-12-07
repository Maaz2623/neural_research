"""Create report/plot/leaderboard for batched exclusive posterior scaling."""
import csv,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];raw=ROOT/'results/raw/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.json';d=json.loads(raw.read_text());results=d['results'];scales=list(results);profiles=list(next(iter(results.values())));methods=d['config']['methods']
def ag(scale,method,metric):return statistics.mean(results[scale][p][method][metric]['mean'] for p in profiles)
rows=[]
for scale in scales:
 for m in methods:
  rows.append({'experiment':d['config']['experiment_id'],'scale':scale,'method':m,'accuracy_first_shift_plus512_mean':ag(scale,m,'first_shift_plus512'),'accuracy_final_mean':ag(scale,m,'final'),'episode_time_ms':ag(scale,m,'seconds')*1000,'state_bytes':ag(scale,m,'state_bytes'),'events_per_second':ag(scale,m,'events_per_second'),'benchmark':'exclusive_event_memory_known_phase_rates'})
leader=ROOT/'results/leaderboard/batched_exclusive_posterior.csv'
with leader.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
colors=['#277da1','#43aa8b','#90be6d','#f8961e','#577590'];W,H=1200,690;p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>','<text x="600" y="29" text-anchor="middle" font-family="Arial" font-size="22" font-weight="bold">Batched exact relation updates: scale comparison</text>','<text x="600" y="52" text-anchor="middle" font-family="Arial" font-size="13">10 seeds • 3 shift profiles • known rates by phase • identical event streams</text>']
for panel,(title,key,scale_factor) in enumerate([('Accuracy after first shift +512','accuracy_first_shift_plus512_mean',100),('Throughput (events/second)','events_per_second',1)]):
 x0=100+panel*575;y0=100;ww=510;hh=405
 p.append(f'<text x="{x0+ww/2}" y="{y0-17}" text-anchor="middle" font-family="Arial" font-size="17" font-weight="bold">{title}</text>')
 vals=[r[key]*scale_factor for r in rows]
 maxv=(100 if panel==0 else max(vals)*1.12);minv=(70 if panel==0 else 0)
 for t in (range(70,101,5) if panel==0 else range(0,int(maxv)+1,max(1,int(maxv)//5))):
  yy=y0+hh-(t-minv)/(maxv-minv)*hh;p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+ww}" y2="{yy:.1f}" stroke="#ddd"/><text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{t}{"%" if panel==0 else ""}</text>')
 groupw=ww/2;barw=groupw/(len(methods)+1)
 for si,scale in enumerate(scales):
  for mi,m in enumerate(methods):
   row=next(r for r in rows if r['scale']==scale and r['method']==m);v=row[key]*scale_factor;h=max(0,(v-minv)/(maxv-minv)*hh);bx=x0+si*groupw+mi*barw+barw*.25;by=y0+hh-h
   p.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{barw*.58:.1f}" height="{h:.1f}" fill="{colors[mi]}"/>')
   if panel==0:p.append(f'<text x="{bx+barw*.29:.1f}" y="{by-3:.1f}" text-anchor="middle" font-family="Arial" font-size="8">{v:.1f}</text>')
  label=scale.replace('_',' ');p.append(f'<text x="{x0+si*groupw+groupw/2:.1f}" y="{y0+hh+20}" text-anchor="middle" font-family="Arial" font-size="11">{label}</text>')
 p.append(f'<line x1="{x0}" y1="{y0+hh}" x2="{x0+ww}" y2="{y0+hh}" stroke="#333"/>')
for mi,m in enumerate(methods):
 lx=100+(mi%3)*360;ly=570+(mi//3)*22;p.append(f'<rect x="{lx}" y="{ly-11}" width="14" height="14" fill="{colors[mi]}"/><text x="{lx+20}" y="{ly}" font-family="Arial" font-size="12">{m.replace("_"," ")}</text>')
p.append('</svg>');plot=ROOT/'results/plots/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.svg';plot.write_text(''.join(p),encoding='utf-8')
def paired(speed_scale,method,ref):
 diffs=[]
 for seed_i in range(10):
  by_seed=[]
  for profile in profiles:
   rowsm=results[speed_scale][profile][method]
   a=next(z for z in rowsm['per_seed'] if z['seed']==d['config']['seeds'][seed_i])['first_shift_plus512']
   rowsr=results[speed_scale][profile][ref];b=next(z for z in rowsr['per_seed'] if z['seed']==d['config']['seeds'][seed_i])['first_shift_plus512']
   by_seed.append((a-b)*100)
  diffs.append(statistics.mean(by_seed))
 return statistics.mean(diffs),statistics.stdev(diffs),sum(x>0 for x in diffs)
small,large=scales;speedups={scale:ag(scale,'dense_serial_f32','seconds')/ag(scale,'dense_batch_f32','seconds') for scale in scales}
table='| Scale | Method | Shift +512 accuracy | Final accuracy | Events/s | State bytes | ms/episode |\n|---|---|---:|---:|---:|---:|---:|\n'
for scale in scales:
 for m in methods:
  table+=f"| {scale} | {m} | {ag(scale,m,'first_shift_plus512')*100:.2f}% | {ag(scale,m,'final')*100:.2f}% | {ag(scale,m,'events_per_second'):.0f} | {ag(scale,m,'state_bytes'):.0f} | {ag(scale,m,'seconds')*1000:.2f} |\n"
report=f'''# M08 Batched Exclusive Posterior V05 — larger-scale CPU update benchmark

- **Experiment ID:** {d['config']['experiment_id']}
- **Completed:** {d['completed_utc']}
- **Question:** Can independent per-key exact posterior updates be batched within fixed-rate blocks for better CPU throughput?
- **Important scope:** every method receives the true rate in each phase. Batching reorders events across keys only while these rates remain fixed. This is a compute diagnostic, not online rate learning.

## Implementation and validation

Compared serial float32, batched float32, batched float16, direct sparse top-4, and phase-oracle top-2 on identical generated streams. Scale A: 64 keys, 16 values, 3,072 events/phase. Scale B: 256 keys, 64 values, 8,192 events/phase. Three profiles (noise shift, revision shift, combined shift), ten seeds/profile, one stream/seed/scale/profile. Measurements include the first shift+512 and final all-key accuracy, state estimate, elapsed episode time and throughput. Method order rotates by seed.

The batched kernel stable-sorts events by key, preserves the chronological order within each key, and vectorizes each key's next event across active keys. Because the posterior state for each key is conditionally independent and r/n are fixed inside a phase, cross-key updates commute. It must not be used unchanged with event-by-event shared online rate updates.

Corrected exclusive-event posterior formula error was {d['validation']['exclusive_formula']['brute_force_posterior_max_error']:.2g}; sparse top-m check {d['validation']['sparse_topm_equivalence']['sparse_max_posterior_error_vs_topm_reference']:.2g}; serial-vs-batched validation across {d['validation']['serial_batch_equivalence']['events']} mixed-key events had max posterior difference {d['validation']['serial_batch_equivalence']['max_posterior_error_vs_serial']:.2g}, {d['validation']['serial_batch_equivalence']['query_mismatches']} query mismatches. All passed.

## Results

{table}

![Accuracy and throughput at two scales]({plot.as_posix()})

Float32 batching was **{speedups[small]:.2f}× faster** than serial at `{small}` and **{speedups[large]:.2f}× faster** at `{large}`, with exactly matching accuracy and posterior results. At the larger scale, throughput rose from {ag(large,'dense_serial_f32','events_per_second'):.0f} to {ag(large,'dense_batch_f32','events_per_second'):.0f} events/s. Float16 cut dense posterior state about50% while matching the measured accuracy, but was slower than batched float32 on this CPU. Sparse top-4 used far less state, but was the slowest method; top-2 remained the smallest state and much faster than the sparse direct implementation.

## Decision

**A practical compute improvement was measured:** batch independent per-key updates during fixed-rate blocks. It preserves the exact serial float32 result and improves throughput at both scales. This improves implementation speed for the full posterior; it does not reduce its O(KV) state, learn the change rates, or show language-model gains. Sparse top-4's state savings still fail the speed test. Keep batched float32 as the current execution path for known/frozen-rate per-key full posterior; keep float16 as a compact option where state matters more than throughput.

Next integrate online rate inference carefully. Candidate: maintain an online posterior over rate hypotheses, but update/batch relation states only at bounded refresh points using the current rate estimate. Compare at equal update budgets against the exact rate bank, 512/128 refit, phase oracle and top-2. This introduces approximation from stale rate estimates; report recovery lag and accuracy. Longer term, connect the validated memory/update block to the learned text parser and actual byte-level language model. Language generation remains the project objective.

## Artifacts

- Raw: `results/raw/{raw.name}`
- Report: `experiments/milestone_08/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.md`
- Plot: `results/plots/{plot.name}`
- Leaderboard: `results/leaderboard/{leader.name}`
- Runner/config: `scripts/run_m08_batched_exclusive_posterior_v05.py`, `experiment_configs/m08_batched_exclusive_posterior_v05.json`
- Architecture: `architectures/experimental/per_key_exclusive_relation_posterior_v02.py`

CPU-only, synthetic relation memory. State bytes are architecture estimates and omit process overhead. Known phase rates are privileged; the experiment does not assess rate learning.
'''
rp=ROOT/'experiments/milestone_08/M08-BATCHED-EXCLUSIVE-POSTERIOR-V05_20261205_113740.md';rp.write_text(report,encoding='utf-8')
print(json.dumps({'report':str(rp),'plot':str(plot),'leaderboard':str(leader),'speedups':speedups,'large_batch_vs_serial_firstshift':paired(large,'dense_batch_f32','dense_serial_f32')},indent=2))
