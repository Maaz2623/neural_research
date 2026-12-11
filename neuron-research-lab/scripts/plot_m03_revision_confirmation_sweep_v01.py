import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];data=json.loads((ROOT/'results/raw/M03-REVISION-CONFIRMATION-SWEEP-V01_V01.json').read_text(encoding='utf-8'));summary=data['summary'];conditions=list(summary);models=['edrn_v04_packed','last_write','mlp_replay'];colors=['#2563eb','#64748b','#d97706'];labels=['EDRN','Last write','Replay MLP'];W,H=920,470;left,right,top,bottom=85,30,60,110;ch=H-top-bottom;cw=W-left-right;gw=cw/len(conditions);bw=28;bars=[]
for ci,condition in enumerate(conditions):
 center=left+gw*(ci+.5)
 for mi,model in enumerate(models):
  value=summary[condition][model]['accuracy']['mean'];x=center+(mi-1)*(bw+7)-bw/2;y=top+ch*(1-value)
  bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{ch*value:.1f}" fill="{colors[mi]}"/><text x="{x+bw/2:.1f}" y="{y-7:.1f}" text-anchor="middle" font-size="10">{value:.2f}</text>')
 bars.append(f'<text x="{center:.1f}" y="{H-bottom+25}" text-anchor="middle" font-size="11">{condition.replace("_"," ")}</text>')
grid=''.join(f'<line x1="{left}" x2="{W-right}" y1="{top+ch*(1-v):.1f}" y2="{top+ch*(1-v):.1f}" stroke="#e5e7eb"/><text x="{left-10}" y="{top+ch*(1-v)+4:.1f}" text-anchor="end" font-size="11">{v:.1f}</text>' for v in (0,.25,.5,.75,1.))
legend=''.join(f'<rect x="{left+i*165}" y="{H-28}" width="13" height="13" fill="{colors[i]}"/><text x="{left+i*165+19}" y="{H-17}" font-size="11">{labels[i]}</text>' for i in range(len(models)))
svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="28" text-anchor="middle" font-size="18">Late-stage accuracy under revision evidence schedules</text><text x="20" y="{top+ch/2}" text-anchor="middle" font-size="12" transform="rotate(-90 20 {top+ch/2})">Accuracy</text>{grid}{"".join(bars)}{legend}</svg>'
out=ROOT/'results/plots/M03-REVISION-CONFIRMATION-SWEEP-V01_V01.svg';out.write_text(svg,encoding='utf-8');print(out)
