import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];d=json.loads((ROOT/'results/raw/M03-TWO-HYPOTHESIS-POSTERIOR-V01_V01.json').read_text(encoding='utf-8'));conds=list(d['summary']);models=['edrn_v04_hard','brn_v06_full_posterior','edrn_v07_two_hypothesis'];colors=['#64748b','#10b981','#2563eb'];labels=['EDRN V0.4 hard','BRN V0.6 posterior','EDRN V0.7 two-value'];W,H=960,500;left,right,top,bottom=85,35,62,105;ch=H-top-bottom;cw=W-left-right;gw=cw/len(conds);bw=34;maxy=1.4;bars=[]
for ci,cond in enumerate(conds):
 center=left+gw*(ci+.5)
 for mi,model in enumerate(models):
  xval=d['summary'][cond][model]['all']['brier'];v=xval['mean'];sd=xval['sd'];x=center+(mi-1)*(bw+8)-bw/2;y=top+ch*(1-v/maxy);eh=ch*sd/maxy
  bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{ch*v/maxy:.1f}" fill="{colors[mi]}"/><line x1="{x+bw/2:.1f}" x2="{x+bw/2:.1f}" y1="{y-eh:.1f}" y2="{y+eh:.1f}" stroke="#222"/><text x="{x+bw/2:.1f}" y="{y-7:.1f}" text-anchor="middle" font-size="9">{v:.2f}</text>')
 bars.append(f'<text x="{center:.1f}" y="{H-bottom+24}" text-anchor="middle" font-size="11">{cond.replace("_"," ")}</text>')
grid=''.join(f'<line x1="{left}" x2="{W-right}" y1="{top+ch*(1-v/maxy):.1f}" y2="{top+ch*(1-v/maxy):.1f}" stroke="#e5e7eb"/><text x="{left-10}" y="{top+ch*(1-v/maxy)+4:.1f}" text-anchor="end" font-size="11">{v:.1f}</text>' for v in (0,.2,.4,.6,.8,1.,1.2,1.4))
legend=''.join(f'<rect x="{left+i*190}" y="{H-28}" width="13" height="13" fill="{colors[i]}"/><text x="{left+i*190+19}" y="{H-17}" font-size="11">{labels[i]}</text>' for i in range(3))
svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="28" text-anchor="middle" font-size="18">Forecast quality under shifting revision evidence</text><text x="18" y="{top+ch/2}" text-anchor="middle" font-size="12" transform="rotate(-90 18 {top+ch/2})">Multiclass Brier score (lower is better)</text>{grid}{"".join(bars)}{legend}</svg>'
out=ROOT/'results/plots/M03-TWO-HYPOTHESIS-POSTERIOR-V01_V01.svg';out.write_text(svg,encoding='utf-8');print(out)
