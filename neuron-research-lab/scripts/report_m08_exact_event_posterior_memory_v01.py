"""Write the report and SVG for the exact event-posterior experiment."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
raw=ROOT/'results/raw/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204_125152.json'
d=json.loads(raw.read_text(encoding='utf-8'))
methods=list(d['config']['methods'])
labels={'last_write':'Last-write','brn_known_rate_v10':'Sparse BRN V10 (known rates)','brn_online_rate_v11':'Sparse BRN V11 (online rate)','event_confirm_threshold_2':'Event confirm (2)','exact_event_posterior_v01':'Exact posterior'}
colors=['#333333','#2166ac','#67a9cf','#b2182b','#1b7837']
profiles=list(d['summary']);W,H=1120,570;L,R,T,B=90,35,62,115;PW=W-L-R;PH=H-T-B
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<text x="560" y="29" text-anchor="middle" font-family="Arial" font-size="21" font-weight="bold">Exact event posterior vs relational-memory baselines</text>','<text x="560" y="51" text-anchor="middle" font-family="Arial" font-size="13" fill="#555">Mean held-out recall accuracy ± SD · 5 fresh seeds · paired generated streams</text>']
for tick in range(20,101,10):
 y=T+PH*(100-tick)/80
 svg += [f'<line x1="{L}" y1="{y:.1f}" x2="{L+PW}" y2="{y:.1f}" stroke="#ddd"/>',f'<text x="{L-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>']
svg += [f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T+PH}" stroke="#333"/>',f'<line x1="{L}" y1="{T+PH}" x2="{L+PW}" y2="{T+PH}" stroke="#333"/>']
for pi,p in enumerate(profiles):
 x=L+PW*(pi+.5)/len(profiles)
 svg.append(f'<text x="{x:.1f}" y="{T+PH+18}" text-anchor="middle" font-family="Arial" font-size="11">{p.replace("_"," ")}</text>')
 for mi,m in enumerate(methods):
  a=d['summary'][p][m]['accuracy'];y=T+PH*(100-a['mean']*100)/80;err=PH*a['sd']*100/80;xx=x+(mi-2)*12
  svg += [f'<line x1="{xx}" y1="{y-err:.1f}" x2="{xx}" y2="{y+err:.1f}" stroke="{colors[mi]}" stroke-width="2"/>',f'<circle cx="{xx}" cy="{y:.1f}" r="4" fill="{colors[mi]}"/>']
for mi,m in enumerate(methods):
 x=L+(mi%3)*335;y=H-35+(mi//3)*18
 svg += [f'<line x1="{x}" y1="{y-4}" x2="{x+20}" y2="{y-4}" stroke="{colors[mi]}" stroke-width="3"/>',f'<text x="{x+27}" y="{y}" font-family="Arial" font-size="12">{labels[m]}</text>']
svg.append('</svg>')
plot=ROOT/'results/plots/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.svg';plot.write_text('\n'.join(svg),encoding='utf-8')
criterion=d['criterion_check']
def metric(p,m):
 x=d['summary'][p][m];a=x['accuracy'];return f"{a['mean']*100:.2f}% ± {a['sd']*100:.2f} pp"
rows=[]
for p in profiles:
 rows.append('| '+p.replace('_',' ')+' | '+' | '.join(metric(p,m) for m in methods)+' |')
gain=d['paired']['high_noise_balanced_revision']['exact_event_posterior_v01_minus_brn_known_rate_v10']
slow=d['paired']['high_noise_slow_revision']['exact_event_posterior_v01_minus_brn_known_rate_v10']
lines=['# M08 — Exact event-posterior memory V0.1','',f"**Completed:** {d['completed_utc']}  ",'**Milestone:** 3 — Continuous learning / changing relationships  ','**Status:** Predeclared balanced-noise criterion failed; exact update retained for further study.','',
'## Question and design','',
'Does exact Bayesian filtering under the synthetic generator improve recall over a sparse top-two BRN approximation? Each key has a latent value. At each observation, that value changes with probability r to a uniformly chosen different value; the emitted symbol is then corrupted with probability n to a uniformly chosen different symbol. The exact candidate keeps the full categorical posterior for each key.', '',
'Transition and emission are applied as separate operations:', '',
'`q_t(z) = (1-r) p_{t-1}(z) + r/(V-1) * sum_{u != z} p_{t-1}(u)`  ',
'`p_t(z) ∝ q_t(z) * [1-n if z=y_t else n/(V-1)]`', '',
'The first observation uses a uniform latent prior and the same noise emission model. This differs from the previous one-candidate likelihood rule: evidence is accumulated over every possible latent value, not only one pending alternative.', '',
'We compared on the same generated streams: last-write; sparse BRN V10 with known rates; sparse BRN V11 with online noise-rate adjustment; two-hit event confirmation; and the exact posterior. Five profiles, five fresh seeds, 40 episodes per seed/profile, 64 keys, 16 values, and 512 updates per episode.', '',
'## Results','',
'| Profile | Last-write | BRN V10 known rates | BRN V11 online rate | Two-hit event | Exact posterior |','|---|---:|---:|---:|---:|---:|',*rows,'',
'![Accuracy comparison across five profiles](../../results/plots/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.svg)','',
'## Predeclared criterion','',
f"The criterion required at least +2 pp over known-rate sparse BRN on high-noise/balanced-revision streams, positive paired gains on 4/5 seeds, and no more than a 1 pp regression on low-noise/balanced streams. **It failed.** High-noise/balanced gain was {gain['mean']*100:.2f} pp, positive on {sum(x>0 for x in gain['per_seed'])}/5 seeds. Low-noise guard gain was {criterion['guard_profile_gain']*100:.2f} pp.", '',
f"A useful secondary signal appeared on high-noise/slow-revision streams: exact posterior gained {slow['mean']*100:.2f} pp over known-rate BRN, positive on {sum(x>0 for x in slow['per_seed'])}/5 seeds. That profile was not the primary success criterion, so treat it as a hypothesis for follow-up rather than a confirmed general advantage.", '',
'## Cost and interpretation','',
'The exact posterior uses 4,297 B estimated state, compared with 1,250 B for sparse BRN and 8,150 B for last-write. Its update time was about 3.0 ms/episode, versus about 2.0 ms for known-rate sparse BRN and 0.26 ms for last-write. Exact full-state filtering therefore costs more memory and time than BRN here. It is not a win on all dimensions.', '',
'The modest balanced-profile gain and larger slow-revision signal suggest the top-two posterior is not uniformly losing information, but approximate transition/emission handling may matter when revisions are less frequent. This experiment evaluates a synthetic key-value memory task only. It does not compare RNN/GRU/LSTM/Transformer sequence learning and provides no language-generation evidence. The rates are supplied from the generator, so this is an oracle-parameter filter.', '',
'## Research decision and next experiment','',
'Keep exact event posterior as a reference implementation and do not replace sparse BRN yet. Next test the slow-revision/high-noise result on a fresh seed block and independently validate predictions against a small exact dynamic-programming reference. Then sweep value count and key revisit frequency to locate where full posterior accuracy justifies its O(V) state and update cost. If the slow-revision gain fails fresh confirmation, preserve it as a task-specific negative result. Do not move to text until the memory finding is reproducible and the compute tradeoff is clear.', '',
'## Reproduction','',
'- Config: `experiment_configs/m08_exact_event_posterior_memory_v01.json`',
'- Runner: `scripts/run_m08_exact_event_posterior_memory_v01.py`',
'- Raw results: `results/raw/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204_125152.json`',
'- Architecture: `architectures/experimental/exact_event_posterior_memory_v01.py`',
'- Plot: `results/plots/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.svg`']
report=ROOT/'experiments/milestone_03/M08-EXACT-EVENT-POSTERIOR-MEMORY-V01_20261204.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'report':report.as_posix(),'plot':plot.as_posix(),'criterion_check':criterion},indent=2))
