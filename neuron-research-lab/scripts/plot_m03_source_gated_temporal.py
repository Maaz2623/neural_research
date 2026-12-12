"""Render the independent larger-scale SGTM replication as a dependency-free SVG."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/raw/M03-SOURCE-GATED-TEMPORAL-V03_V02.json'
OUT=ROOT/'results/plots/M03-SOURCE-GATED-TEMPORAL-V03_V02.svg'
data=json.loads(SRC.read_text(encoding='utf-8'))
names=['last_write','temporal_v12','edrn_v11','source_gated_temporal_v03']
colors=['#8794a5','#4c78a8','#f2a541','#27866e']
summary=data['summary']; W,H=900,500; left,top,chart_w,chart_h=95,95,730,260
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       '<rect width="100%" height="100%" fill="#ffffff"/>',
       '<text x="48" y="42" font-family="Arial,sans-serif" font-size="24" font-weight="bold" fill="#17212b">SGTM fresh scale replication</text>',
       '<text x="48" y="68" font-family="Arial,sans-serif" font-size="14" fill="#526273">M03 · 5 seeds · 48 keys · 32 values · mixed synthetic stress stream</text>']
for tick in (0,.25,.5,.75,1):
 y=top+chart_h*(1-tick)
 parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+chart_w}" y2="{y:.1f}" stroke="#dce2e8"/>')
 parts.append(f'<text x="{left-14}" y="{y+5:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="13" fill="#526273">{tick:.2f}</text>')
parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+chart_h}" stroke="#526273"/>')
parts.append(f'<line x1="{left}" y1="{top+chart_h}" x2="{left+chart_w}" y2="{top+chart_h}" stroke="#526273"/>')
barw=112; gap=58; start=left+23
for i,name in enumerate(names):
 m=summary[name]; x=start+i*(barw+gap); acc=m['accuracy']['mean']; h=acc*chart_h; y=top+chart_h-h
 parts.append(f'<rect x="{x}" y="{y:.1f}" width="{barw}" height="{h:.1f}" rx="5" fill="{colors[i]}"/>')
 parts.append(f'<text x="{x+barw/2}" y="{y-10:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" font-weight="bold" fill="#17212b">{acc:.2f} ± {m["accuracy"]["sd"]:.2f}</text>')
 label=name.replace('_',' ')
 parts.append(f'<text x="{x+barw/2}" y="{top+chart_h+25}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13" fill="#253342">{label}</text>')
 parts.append(f'<text x="{x+barw/2}" y="{top+chart_h+48}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#526273">{m["state_bytes_estimate"]["mean"]:.0f} B · {m["elapsed_seconds"]["mean"]*1000:.2f} ms</text>')
parts.append(f'<text x="{left}" y="{H-24}" font-family="Arial,sans-serif" font-size="12" fill="#526273">Labels below bars: estimated state and measured stream/query wall time (CPU Python microbenchmark).</text>')
parts.append('</svg>')
OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text('\n'.join(parts),encoding='utf-8')
print(OUT)
