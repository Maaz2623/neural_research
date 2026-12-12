import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
d=json.loads((ROOT/'results/raw/M03-TEMPORAL-VALIDITY-CUE-V01_V01.json').read_text(encoding='utf-8'))
names=list(d['summary']);W,H=900,390;L,T,B=80,55,290;group=740/len(names);bw=55
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;fill:#26343c}.title{font-size:18px;font-weight:bold}.small{font-size:11px}</style>','<text x="65" y="30" class="title">Accuracy with an explicit validity-time cue</text>']
for t in range(6):
 v=t/5;y=B-v*(B-T);parts.append(f'<line x1="{L}" y1="{y}" x2="{L+740}" y2="{y}" stroke="#e6eaed"/><text x="{L-8}" y="{y+4}" text-anchor="end" class="small">{v:.1f}</text>')
for i,n in enumerate(names):
 x=L+i*group+group/2-bw;valid=d['summary'][n]['valid_new_revision']['accuracy_mean'];stale=d['summary'][n]['stale_false_confirmation']['accuracy_mean']
 for j,(v,c) in enumerate(((valid,'#3975a8'),(stale,'#d48131'))):
  y=B-v*(B-T);parts.append(f'<rect x="{x+j*(bw+8)}" y="{y}" width="{bw}" height="{B-y}" fill="{c}"/>')
 parts.append(f'<text x="{L+i*group+group/2}" y="{B+17}" text-anchor="middle" class="small">{n}</text>')
parts.extend(['<rect x="250" y="340" width="14" height="14" fill="#3975a8"/><text x="270" y="352" class="small">Valid delayed revision</text>','<rect x="450" y="340" width="14" height="14" fill="#d48131"/><text x="470" y="352" class="small">Stale false confirmation</text>','<text x="65" y="380" class="small">Five seeds. V1.2 uses the visible, assumed truthful validity timestamp; other routes ignore it.</text>','</svg>'])
out=ROOT/'results/plots/M03-TEMPORAL-VALIDITY-CUE-V01_V01.svg';out.write_text('\n'.join(parts),encoding='utf-8');print(out)
