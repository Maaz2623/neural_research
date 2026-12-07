"""Create the dated report and SVG for the M08 revision-evidence run."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
raw=ROOT/'results/raw/M08-REVISION-EVIDENCE-MEMORY-V01_20261204_124445.json'
d=json.loads(raw.read_text(encoding='utf-8'))
names={
 'last_write':'Last-write','brn_sparse_v11':'Sparse BRN V11',
 'event_confirm_threshold_2':'Event confirm (2)','adaptive_event_v09':'Adaptive event V09',
 'revision_evidence_odds_1':'Evidence odds 1','revision_evidence_odds_3':'Evidence odds 3',
 'revision_evidence_odds_10':'Evidence odds 10'}
profiles=list(d['summary'])
methods=list(names)
colors=['#333333','#2166ac','#b2182b','#4d9221','#762a83','#e08214','#008837']
width,height=1100,590
left,right,top,bottom=90,35,60,120
pw=width-left-right;ph=height-top-bottom
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
 '<rect width="100%" height="100%" fill="white"/>',
 '<text x="550" y="30" text-anchor="middle" font-family="Arial" font-size="21" font-weight="bold">M08 per-key revision evidence: held-out recall accuracy</text>',
 '<text x="550" y="52" text-anchor="middle" font-family="Arial" font-size="13" fill="#555">Mean ± SD across 5 seeds · identical episodes within each profile</text>']
for tick in range(20,101,10):
 y=top+ph*(100-tick)/80
 svg.extend([f'<line x1="{left}" y1="{y:.1f}" x2="{left+pw}" y2="{y:.1f}" stroke="#ddd"/>',f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>'])
svg.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#333"/><line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#333"/>')
for pi,p in enumerate(profiles):
 x=left+pw*(pi+.5)/len(profiles)
 svg.append(f'<text x="{x:.1f}" y="{top+ph+18}" text-anchor="middle" font-family="Arial" font-size="11">{p.replace("_"," ")}</text>')
 for mi,m in enumerate(methods):
  a=d['summary'][p][m]['accuracy'];mean=a['mean']*100;sd=a['sd']*100
  y=top+ph*(100-mean)/80;dy=ph*sd/80
  # small horizontal offsets preserve all seven series within each profile
  xx=x+(mi-3)*10
  svg.append(f'<line x1="{xx}" y1="{y-dy:.1f}" x2="{xx}" y2="{y+dy:.1f}" stroke="{colors[mi]}" stroke-width="2"/><circle cx="{xx}" cy="{y:.1f}" r="4" fill="{colors[mi]}"/>')
svg.append(f'<text x="{left+pw/2:.1f}" y="{height-66}" text-anchor="middle" font-family="Arial" font-size="13">Stream profile</text>')
for mi,m in enumerate(methods):
 x=left+(mi%4)*250;y=height-35+(mi//4)*18
 svg.extend([f'<line x1="{x}" y1="{y-4}" x2="{x+20}" y2="{y-4}" stroke="{colors[mi]}" stroke-width="3"/>',f'<text x="{x+27}" y="{y}" font-family="Arial" font-size="12">{names[m]}</text>'])
svg.append('</svg>')
plot=ROOT/'results/plots/M08-REVISION-EVIDENCE-MEMORY-V01_20261204.svg'
plot.write_text('\n'.join(svg),encoding='utf-8')
criterion=d['criterion_check'];target=criterion['predeclared'];pname=target['profile'];candidate=target['candidate'];fixed=target['baseline'];brn=target['target_baseline']
gain_pp=criterion['candidate_minus_fixed_mean']*100
wins=criterion['positive_paired_seeds']
gap_pp=abs(criterion['candidate_minus_brn_mean'])*100
def pct(profile,method):
 a=d['summary'][profile][method]['accuracy'];return f"{a['mean']*100:.2f}% ± {a['sd']*100:.2f} pp"
lines=['# M08 — Per-key revision evidence memory V0.1','',f"**Completed:** {d['completed_utc']}  ",'**Milestone:** 3 — Continuous learning / changing relationships  ','**Status:** Predeclared criterion failed; retain as a negative result.','',
'## Research question','', 'Can per-key likelihood evidence distinguish a persistent relationship revision from transient corruption more effectively than fixed support counting, while approaching sparse BRN accuracy?', '',
'## Hypothesis and method','', 'The candidate stores a stable value and a provisional alternative. A candidate starts with prior log odds `log(p_revision / p_noise)`. Repeated observations matching that alternative add a log likelihood ratio; observations returning to the stable value subtract evidence. The stable value changes when posterior odds cross a configurable threshold (1, 3, or 10). Evidence expires after the configured window.', '',
'The stream generator, keys, values, and episode splits were shared across methods. Five profiles varied revision/noise rates; each used 5 seeds × 40 episodes per seed/profile, 64 keys, 16 values, and 512 updates per episode. Methods: last-write, sparse BRN V11, fixed event confirmation at 2, adaptive event V09, and this rule at three odds thresholds. Exact config and environment metadata are in the raw JSON.', '',
'## Results', '', '| Profile | Last-write | Sparse BRN | Fixed confirm 2 | Adaptive V09 | Odds 1 | Odds 3 | Odds 10 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
for p in profiles:
 vals=[pct(p,m) for m in methods]
 lines.append('| '+p.replace('_',' ')+' | '+' | '.join(vals)+' |')
lines += ['', '![Per-profile accuracy comparison](../../results/plots/M08-REVISION-EVIDENCE-MEMORY-V01_20261204.svg)', '',
'## Predeclared decision','', f"Criterion: at `{pname}`, odds-3 must beat fixed confirmation by at least 5 pp, be within 5 pp of sparse BRN, and show positive paired gain in at least 4/5 seeds. **Failed.** Odds-3 was {pct(pname,candidate)}; fixed confirmation was {pct(pname,fixed)}; sparse BRN was {pct(pname,brn)}. Paired mean gain over fixed confirmation was {gain_pp:.2f} pp, with {wins}/5 positive seeds. Odds-3 trailed BRN by {gap_pp:.2f} pp.", '',
'## What happened','',
'Odds 1 and 3 matched the fixed two-observation rule across all five profile means. Raising the threshold to 10 delayed acceptance and reduced accuracy in four profiles, sharply in frequent-revision conditions. In high-noise balanced revision, odds-3 scored 47.53%, below last-write at 60.87% and sparse BRN at 63.65%. In high-noise slow revision, odds-3 scored 70.34%, above last-write at 59.76% but below sparse BRN at 75.56%.', '',
'## Interpretation and limitations','',
'The threshold sweep did not show that a likelihood ratio improves the stable/provisional representation: low thresholds collapse to the existing confirmation behavior, while a high threshold increases stale-memory errors. The model receives the profile’s true revision and noise rates; this is an oracle-prior experiment, not an online rate-estimation result. The task is synthetic, has one relation type, and evaluates final recall. State estimates are Python-side estimates; measured update timings are microbenchmarks and may include interpreter overhead.', '',
'No established neural baseline was trained in this experiment, so there is no RNN/GRU/LSTM comparison and no evidence of beating neural sequence models. This experiment measures associative memory rules only.', '',
'## Reproducibility','',
'- Config: `experiment_configs/m08_revision_evidence_memory_v01.json`',
'- Runner: `scripts/run_m08_revision_evidence_memory_v01.py`',
'- Raw result: `results/raw/M08-REVISION-EVIDENCE-MEMORY-V01_20261204_124445.json`',
'- Architecture: `architectures/experimental/revision_evidence_memory_v01.py`',
'- SVG: `results/plots/M08-REVISION-EVIDENCE-MEMORY-V01_20261204.svg`', '',
'## Decision and next experiment','',
'Keep the implementation and preserve this negative result. The result suggests the prior likelihood formulation is not yet using evidence efficiently: repeated candidate evidence effectively implements the same two-hit gate, while reversion evidence is too weak to repair the delay. Next isolate an event-history diagnostic by candidate age and revisit gap, verify the likelihood terms against the generator analytically, then evaluate a calibrated sequential probability ratio with priors estimated only from training streams. Preserve fixed confirmation, last-write, and sparse BRN as controls. Do not tune and confirm on the same seeds.']
report=ROOT/'experiments/milestone_03/M08-REVISION-EVIDENCE-MEMORY-V01_20261204.md'
report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'report':report.as_posix(),'plot':plot.as_posix(),'criterion':criterion},indent=2))
