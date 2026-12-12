import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--raw', required=True)
args = ap.parse_args()
raw = Path(args.raw)
raw = raw if raw.is_absolute() else ROOT / raw
d = json.loads(raw.read_text(encoding='utf-8'))
models = list(d['summary'][next(iter(d['summary']))])
models = [m for m in models if isinstance(d['summary'][next(iter(d['summary']))][m], dict) and 'source1_after_shift' in d['summary'][next(iter(d['summary']))][m]]
labels = {'edrn_v08_gate':'V0.8 compact gate','edrn_v09_outcome_gate':'V0.9 outcome gate','edrn_v10_order_invariant':'V1.0 order-invariant','last_write':'Last-write','edrn_v05_provenance':'V0.5 provenance','edrn_v06_reputation':'V0.6 reputation'}
colors = ['#8393a3','#bb7828','#2c7a67','#8c69a9','#2b78a0','#587b42','#ab4b4b','#394f78','#254f87','#777']
W,H=1180,620; left,top,bottom=75,80,460; pw=480; gap=85
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;fill:#26343c}.title{font-size:20px;font-weight:bold}.sub{font-size:14px;font-weight:bold}.small{font-size:11px}</style>',f'<text x="70" y="32" class="title">{d["experiment_id"]}: corrupted-key accuracy</text>']
for pi,shift in enumerate(d['summary']):
 x0=left+pi*(pw+gap);x1=x0+pw
 parts.append(f'<text x="{x0}" y="58" class="sub">Reliability reversal at stage {shift}</text>')
 for tick in range(6):
  v=tick/5;y=bottom-v*(bottom-top);parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e6eaed"/><text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" class="small">{v:.1f}</text>')
 n=len(models);group=pw/n
 for i,m in enumerate(models):
  x=x0+i*group+group*.18;vals=[]
  for metric,dx in [('source1_after_shift',0),('source2_correction',group*.30)]:
   q=d['summary'][shift][m].get(metric,{}).get('accuracy',{}).get('mean',0);vals.append(q)
   y=bottom-q*(bottom-top);parts.append(f'<rect x="{x+dx:.1f}" y="{y:.1f}" width="{group*.25:.1f}" height="{bottom-y:.1f}" fill="{colors[i%len(colors)]}" opacity="{0.65 if dx==0 else 1}"/>')
  parts.append(f'<text x="{x+group*.26:.1f}" y="{bottom+16}" text-anchor="middle" class="small">{labels.get(m,m)}</text>')
parts.append('<text x="70" y="550" class="small">Solid bars: after source 1; lighter bars: after source 2 correction. Five fresh seeds per shift. Source IDs are explicit metadata.</text>')
parts.append('</svg>')
out=ROOT/'results/plots'/f'{raw.stem}.svg';out.write_text('\n'.join(parts),encoding='utf-8');print(out)
