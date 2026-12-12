import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
AP=argparse.ArgumentParser();AP.add_argument('--raw',required=True);AP.add_argument('--out');ARGS=AP.parse_args()
RAW=Path(ARGS.raw);RAW=RAW if RAW.is_absolute() else ROOT/RAW
D=json.loads(RAW.read_text(encoding='utf-8'))
OUT=Path(ARGS.out) if ARGS.out else ROOT/'results/plots'/f'{RAW.stem}.svg';OUT=OUT if OUT.is_absolute() else ROOT/OUT
SC=list(D['summary']);LAB=['Low change\nindependent noise','Base change\nindependent noise','High change\nindependent noise','Base change\nrecurring noise','Base change\ntwo-source collusion']
ALL=['last_write','brn_v06_oracle','edrn_v05_provenance','edrn_v06_reputation','edrn_v07_blind','edrn_v04_hard','edrn_v07_trusted_gate','edrn_v08_compact_gate','edrn_v09_outcome_gate','edrn_v10_order_invariant','edrn_v11_per_fact']
LABELS={'last_write':'Last-write','brn_v06_oracle':'BRN V0.6 oracle','edrn_v05_provenance':'EDRN V0.5 provenance','edrn_v06_reputation':'EDRN V0.6 reputation','edrn_v07_blind':'EDRN V0.7 blind','edrn_v04_hard':'EDRN V0.4 hard','edrn_v07_trusted_gate':'EDRN V0.7 trust gate','edrn_v08_compact_gate':'EDRN V0.8 compact gate','edrn_v09_outcome_gate':'EDRN V0.9 outcome gate','edrn_v10_order_invariant':'EDRN V1.0 order-invariant','edrn_v11_per_fact':'EDRN V1.1 per-fact age'}
COLORS={'last_write':'#8794a1','brn_v06_oracle':'#26799f','edrn_v05_provenance':'#9a6cb1','edrn_v06_reputation':'#659565','edrn_v07_blind':'#334b78','edrn_v04_hard':'#d47d46','edrn_v07_trusted_gate':'#be5555','edrn_v08_compact_gate':'#1a8f83','edrn_v09_outcome_gate':'#c59424','edrn_v10_order_invariant':'#274c77','edrn_v11_per_fact':'#ba4263'}
MS=[m for m in ALL if m in D['summary'][SC[0]]];NAMES=[LABELS[m] for m in MS];C=[COLORS[m] for m in MS]
W,H=1470,650;L,T,B=82,70,485;PW=650;GAP=80
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="#fff"/>','<style>text{font-family:Arial,sans-serif;fill:#26343c}.title{font-size:20px;font-weight:bold}.sub{font-size:14px;font-weight:bold}.small{font-size:11px}</style>',f'<text x="80" y="32" class="title">{D["experiment_id"]}: source-aware memory comparison</text>']
for pi,(metric,title,top) in enumerate([('accuracy','MAP accuracy',1.0),('brier','Multiclass Brier (lower is better)',2.0)]):
 x0=L+pi*(PW+GAP);x1=x0+PW;parts.append(f'<text x="{x0}" y="57" class="sub">{title}</text>')
 for i in range(6):
  v=top*i/5;y=B-v/top*(B-T);parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e6eaed"/><text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" class="small">{v:.1f}</text>')
 group=PW/len(SC);bw=group/(len(MS)+1)
 for ci,sc in enumerate(SC):
  gx=x0+ci*group
  for mi,(m,c) in enumerate(zip(MS,C)):
   q=D['summary'][sc][m]['all'][metric];v=q['mean'];sd=q['sd'];x=gx+(mi+.5)*bw;y=B-v/top*(B-T);h=B-y
   parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw*.72:.1f}" height="{h:.1f}" fill="{c}"/>')
   ey=B-min(top,v+sd)/top*(B-T);ey2=B-max(0,v-sd)/top*(B-T);cx=x+bw*.36
   parts.append(f'<line x1="{cx:.1f}" y1="{ey:.1f}" x2="{cx:.1f}" y2="{ey2:.1f}" stroke="#222"/>')
  for li,line in enumerate(LAB[ci].split('\n')):parts.append(f'<text x="{gx+group/2:.1f}" y="{B+18+li*14}" text-anchor="middle" class="small">{line}</text>')
for i,(name,c) in enumerate(zip(NAMES,C)):
 x=88+(i%3)*435;y=548+(i//3)*23;parts.append(f'<rect x="{x}" y="{y-11}" width="13" height="13" fill="{c}"/><text x="{x+20}" y="{y}" class="small">{name}</text>')
parts.append('<text x="80" y="620" class="small">Mean ± SD across five seeds; late scores average stages 4–6 within each seed. Source IDs are supplied metadata.</text>');parts.append('</svg>')
OUT.write_text('\n'.join(parts),encoding='utf-8');print(OUT)
