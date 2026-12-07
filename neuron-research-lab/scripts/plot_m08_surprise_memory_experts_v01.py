"""Plot the M08 surprise expert comparison from its saved raw result."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'results/raw/M08-SURPRISE-MEMORY-EXPERTS-V01_20261204_172646.json'
OUT=ROOT/'results/plots/M08-SURPRISE-MEMORY-EXPERTS-V01_20261204.svg'
d=json.loads(RAW.read_text(encoding='utf-8')); conditions=list(d['summary'])
methods=[('collapsed_bank_995','Collapsed','#bb5262'),('surprise_experts_2','2 experts','#7252a3'),('surprise_experts_4','4 experts','#8b759d'),('top2_window_512_128','Window','#3978a8'),('full_exact_bank_995','Full bank','#e39a37')]
W,H=1160,710; out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="#fbfaf7"/>','<style>text{font-family:Arial,sans-serif;fill:#242729}.small{font-size:12px}.label{font-size:13px}.title{font-size:23px;font-weight:700}.sub{font-size:14px;fill:#555}</style>','<text x="45" y="42" class="title">Event-triggered memory experts: branches did not improve recovery</text>','<text x="45" y="67" class="sub">Checkpoint 1,536 (+512 after shift); 6 conditions; 10 fresh seeds; macro-averaged accuracy</text>']
x0,y0,cw,ch=88,118,1010,340;lo,hi=55,85;Y=lambda v:y0+ch-(v-lo)/(hi-lo)*ch
for tick in range(lo,hi+1,5):
 yy=Y(tick);out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+cw}" y2="{yy:.1f}" stroke="#d9d8d2"/>');out.append(f'<text x="{x0-12}" y="{yy+4:.1f}" text-anchor="end" class="small">{tick}%</text>')
groupw=cw/len(conditions);barw=20;gap=3
for ci,c in enumerate(conditions):
 center=x0+groupw*(ci+.5)
 for mi,(m,name,color) in enumerate(methods):
  v=d['summary'][c][m]['1536']['accuracy']['mean']*100;bx=center-(len(methods)*(barw+gap)-gap)/2+mi*(barw+gap);by=Y(v)
  out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{barw}" height="{y0+ch-by:.1f}" fill="{color}" rx="2"/>')
  out.append(f'<text x="{bx+barw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" class="small">{v:.1f}</text>')
 label=c.replace('__',' / ').replace('zipf_alpha_1_5','Zipf 1.5').replace('uniform','Uniform').replace('_off_grid','')
 out.append(f'<text x="{center:.1f}" y="{y0+ch+21}" text-anchor="middle" class="small">{label}</text>')
out.append(f'<text x="25" y="{y0+ch/2}" transform="rotate(-90 25 {y0+ch/2})" text-anchor="middle" class="label">All-key accuracy</text>')
for i,(_,name,color) in enumerate(methods):
 x=82+i*205;out.append(f'<rect x="{x}" y="500" width="14" height="14" fill="{color}"/><text x="{x+20}" y="512" class="label">{name}</text>')
out.append('<text x="82" y="554" class="label" font-weight="700">Mean runtime and estimated state per 3,072-event episode</text>')
resources=['top2_frozen','collapsed_bank_995','surprise_experts_2','surprise_experts_4','top2_window_512_128','full_exact_bank_995'];names=['Frozen top-2','Collapsed','2 experts','4 experts','Window','Full bank']
maxms=max(sum(d['summary'][c][m]['median_seconds_per_episode'] for c in conditions)/len(conditions)*1000 for m in resources);maxb=max(sum(d['summary'][c][m]['state_bytes_mean'] for c in conditions)/len(conditions) for m in resources)
for i,(m,name) in enumerate(zip(resources,names)):
 yy=573+i*19;ms=sum(d['summary'][c][m]['median_seconds_per_episode'] for c in conditions)/len(conditions)*1000;b=sum(d['summary'][c][m]['state_bytes_mean'] for c in conditions)/len(conditions)
 out.append(f'<text x="82" y="{yy+10}" class="small">{name}</text><rect x="205" y="{yy}" width="{ms/maxms*330:.1f}" height="11" fill="#577e9e"/><text x="{211+ms/maxms*330:.1f}" y="{yy+10}" class="small">{ms:.1f} ms</text><rect x="650" y="{yy}" width="{b/maxb*300:.1f}" height="11" fill="#8b759d"/><text x="{656+b/maxb*300:.1f}" y="{yy+10}" class="small">{b:,.0f} B</text>')
out.append('<text x="205" y="700" class="small">Runtime</text><text x="650" y="700" class="small">State estimate</text></svg>')
OUT.write_text('\n'.join(out),encoding='utf-8');print(OUT)
