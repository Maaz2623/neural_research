"""Create a compact dependency-free SVG heatmap from the robustness sweep."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
d=json.loads((ROOT/'results/raw/M03-SOURCE-GATED-ROBUSTNESS-V01_V01.json').read_text(encoding='utf-8'))
models=list(d['summary']); groups=list(next(iter(d['summary'].values()))['by_slice'])
labels={'last_write':'Last-write','temporal_v12_skip_missing':'TVM V1.2*','edrn_v11':'EDRN V1.1','sgtm_v02_missing_fallback':'SGTM V0.2'}
W,H=1000,410;x0,y0=300,115;cw,ch=125,53
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="410" viewBox="0 0 1000 410">','<rect width="100%" height="100%" fill="#fff"/>',
'<text x="38" y="45" font-family="Arial,sans-serif" font-size="24" font-weight="bold" fill="#17212b">SGTM robustness: accuracy by failure mode</text>',
'<text x="38" y="73" font-family="Arial,sans-serif" font-size="14" fill="#526273">Five seeds · 40 keys · each cell is mean exact fact accuracy</text>']
short=['Stale trusted pair','Unknown-source collusion','Trusted-source collusion','Missing-time stale pair','New-source churn']
for j,g in enumerate(groups):
 svg.append(f'<text x="{x0+j*cw+cw/2}" y="{y0-18}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#344454">{short[j]}</text>')
for i,m in enumerate(models):
 y=y0+i*ch
 svg.append(f'<text x="{x0-15}" y="{y+31}" text-anchor="end" font-family="Arial,sans-serif" font-size="14" fill="#253342">{labels[m]}</text>')
 for j,g in enumerate(groups):
  val=d['summary'][m]['by_slice'][g]['mean'];color='#d06458' if val<.25 else ('#e6bb67' if val<.75 else '#4f9a78')
  x=x0+j*cw
  svg.append(f'<rect x="{x}" y="{y}" width="{cw-5}" height="{ch-5}" rx="4" fill="{color}"/>')
  svg.append(f'<text x="{x+(cw-5)/2}" y="{y+31}" text-anchor="middle" font-family="Arial,sans-serif" font-size="17" font-weight="bold" fill="#fff">{val:.2f}</text>')
svg.append('<text x="38" y="365" font-family="Arial,sans-serif" font-size="12" fill="#526273">* TVM V1.2 skips missing-date claims; its aggregate excludes that unsupported slice.</text>')
svg.append('<text x="38" y="386" font-family="Arial,sans-serif" font-size="12" fill="#526273">Green ≥ 0.75 · amber 0.25–0.74 · red &lt; 0.25. Synthetic structured metadata only.</text>')
svg.append('</svg>')
out=ROOT/'results/plots/M03-SOURCE-GATED-ROBUSTNESS-V01_V01.svg';out.parent.mkdir(parents=True,exist_ok=True);out.write_text('\n'.join(svg),encoding='utf-8');print(out)
