import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
d=json.loads((ROOT/'results/raw/M03-STALE-CONFIRMATION-IDENTIFIABILITY-V01_V01.json').read_text(encoding='utf-8'))
names=list(d['summary']);W,H=1050,410;L,T,B=80,55,300;PW=890;group=PW/len(names);bw=36
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;fill:#26343c}.title{font-size:18px;font-weight:bold}.small{font-size:11px}</style>','<text x="70" y="28" class="title">Same observed stream, opposite hidden truth labels</text>']
for t in range(6):
 v=t/5;y=B-v*(B-T);parts.append(f'<line x1="{L}" y1="{y}" x2="{L+PW}" y2="{y}" stroke="#e6eaed"/><text x="{L-8}" y="{y+4}" text-anchor="end" class="small">{v:.1f}</text>')
for i,n in enumerate(names):
 x=L+i*group+group/2-bw;valid=d['summary'][n]['valid_world_accuracy'];stale=d['summary'][n]['stale_world_accuracy']
 for j,(v,c) in enumerate(((valid,'#3975a8'),(stale,'#d48131'))):
  y=B-v*(B-T);parts.append(f'<rect x="{x+j*(bw+4)}" y="{y}" width="{bw}" height="{B-y}" fill="{c}"/>')
 parts.append(f'<text x="{x+bw+2}" y="{B+16}" text-anchor="middle" class="small">{n}</text>')
parts.extend(['<rect x="320" y="350" width="14" height="14" fill="#3975a8"/><text x="340" y="362" class="small">Candidate is valid</text>','<rect x="505" y="350" width="14" height="14" fill="#d48131"/><text x="525" y="362" class="small">Candidate is stale</text>','<text x="70" y="397" class="small">Each model predicts identically in both paired worlds. With equal prior probability, the accuracy ceiling is 0.5.</text>','</svg>'])
out=ROOT/'results/plots/M03-STALE-CONFIRMATION-IDENTIFIABILITY-V01_V01.svg';out.write_text('\n'.join(parts),encoding='utf-8');print(out)
