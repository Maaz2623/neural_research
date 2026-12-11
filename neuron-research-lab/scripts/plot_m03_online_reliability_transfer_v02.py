import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--raw',default=str(ROOT/'results/raw/M03-ONLINE-RELIABILITY-TRANSFER-V02_V01.json'));ap.add_argument('--out');args=ap.parse_args()
RAW=Path(args.raw);RAW=RAW if RAW.is_absolute() else ROOT/RAW
D=json.loads(RAW.read_text(encoding='utf-8'))
OUT=Path(args.out) if args.out else ROOT/'results/plots'/f'{RAW.stem}.svg';OUT=OUT if OUT.is_absolute() else ROOT/OUT
SC=['low_revision_independent_noise','base_revision_independent_noise','high_revision_independent_noise','base_revision_recurring_noise']
LAB=['Low change / independent','Base change / independent','High change / independent','Base change / recurring']
MS=['last_write','brn_v06_rate_oracle','brn_v07_online_noise_grid','brn_v08_score_noise','aem_v09','edrn_v07_fixed']
NAMES=['Last-write','BRN V0.6 oracle','BRN V0.7 online grid','BRN V0.8 score update','AEM V0.9','EDRN V0.7 fixed']
C=['#8794a1','#26799f','#d47d46','#a36597','#659565','#334b78']
W,H=1500,650;L,T,B=80,70,490;PW=660;GAP=100
s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="#fff"/>','<style>text{font-family:Arial,sans-serif;fill:#26343c}.title{font-size:20px;font-weight:bold}.sub{font-size:14px;font-weight:bold}.small{font-size:11px}</style>','<text x="80" y="32" class="title">Adaptive-memory transfer to V0.7 prior-shift streams</text>']
for pi,(metric,title,topval) in enumerate([('accuracy','MAP accuracy',1.),('brier','Multiclass Brier (lower is better)',1.7)]):
 x0=L+pi*(PW+GAP);x1=x0+PW;s.append(f'<text x="{x0}" y="57" class="sub">{title}</text>')
 for ti in range(6):
  v=topval*ti/5;y=B-v/topval*(B-T);s.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e6eaed"/><text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" class="small">{v:.1f}</text>')
 group=PW/len(SC);bw=group/(len(MS)+1)
 for ci,sc in enumerate(SC):
  gx=x0+ci*group
  for mi,(m,c) in enumerate(zip(MS,C)):
   q=D['summary'][sc][m]['all'][metric];v=q['mean'];sd=q['sd'];x=gx+(mi+.5)*bw;y=B-v/topval*(B-T);hh=B-y
   s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw*.72:.1f}" height="{hh:.1f}" fill="{c}"/>')
   ey=B-min(topval,v+sd)/topval*(B-T);ey2=B-max(0,v-sd)/topval*(B-T);cx=x+bw*.36
   s.append(f'<line x1="{cx:.1f}" y1="{ey:.1f}" x2="{cx:.1f}" y2="{ey2:.1f}" stroke="#222"/>')
  s.append(f'<text x="{gx+group/2:.1f}" y="{B+19}" text-anchor="middle" class="small">{LAB[ci]}</text>')
for i,(name,c) in enumerate(zip(NAMES,C)):
 x=90+(i%3)*440;y=555+(i//3)*23;s.append(f'<rect x="{x}" y="{y-11}" width="13" height="13" fill="{c}"/><text x="{x+20}" y="{y}" class="small">{name}</text>')
s.append('<text x="80" y="625" class="small">Mean ± SD across five fresh seeds; late metrics average tasks 4–6 within each seed. Adaptive BRNs receive the true revision hazard.</text>');s.append('</svg>')
OUT.write_text('\n'.join(s),encoding='utf-8');print(OUT)
