"""Create the V24 accuracy comparison graph from the stored raw run."""
import json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
raw=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/raw/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.json'
data=json.loads(raw.read_text(encoding='utf-8'))
names=['RNN','GRU','LSTM','Sparse BRN','Score BRN','Last-write']
keys=['rnn','gru','lstm','sparse_online','score_online','last_write']
colors=['#77766f','#54799d','#8a6fb0','#16805e','#167c80','#cf7a42']
vals=[data['summary'][k]['accuracy']['mean'] for k in keys]
errs=[data['summary'][k]['accuracy']['std'] for k in keys]
W,H=1000,480;L,R,T,B=78,30,64,110;PW,PH=W-L-R,H-T-B
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
 '<rect width="100%" height="100%" fill="#fbfaf7"/>',
 '<text x="500" y="29" text-anchor="middle" font-family="Arial" font-size="19" font-weight="bold">Noisy relational recall: recurrent baselines vs online memories</text>',
 '<text x="500" y="49" text-anchor="middle" font-family="Arial" font-size="12" fill="#555">V22 held-out episodes · mean accuracy across 5 paired seeds · error bars = ±1 SD</text>']
for tick in range(0,101,20):
 y=T+PH*(1-tick/100);parts.append(f'<line x1="{L}" y1="{y}" x2="{W-R}" y2="{y}" stroke="#ddd"/>')
 parts.append(f'<text x="{L-10}" y="{y+4}" text-anchor="end" font-family="Arial" font-size="12">{tick}%</text>')
gap=22;bw=(PW-gap*(len(names)-1))/len(names)
for i,(name,val,err,color) in enumerate(zip(names,vals,errs,colors)):
 x=L+i*(bw+gap);y=T+PH*(1-val);eh=PH*err
 parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{T+PH-y:.1f}" rx="4" fill="{color}"/>')
 parts.append(f'<line x1="{x+bw/2:.1f}" y1="{y-eh:.1f}" x2="{x+bw/2:.1f}" y2="{y+eh:.1f}" stroke="#222" stroke-width="2"/><line x1="{x+bw/2-6:.1f}" y1="{y-eh:.1f}" x2="{x+bw/2+6:.1f}" y2="{y-eh:.1f}" stroke="#222"/><line x1="{x+bw/2-6:.1f}" y1="{y+eh:.1f}" x2="{x+bw/2+6:.1f}" y2="{y+eh:.1f}" stroke="#222"/>')
 parts.append(f'<text x="{x+bw/2:.1f}" y="{y-10:.1f}" text-anchor="middle" font-family="Arial" font-size="12" font-weight="bold">{val*100:.2f}%</text>')
 parts.append(f'<text x="{x+bw/2:.1f}" y="{H-76}" text-anchor="middle" font-family="Arial" font-size="11">{name}</text>')
 conf= data['config']; detail={'RNN':f"{data['summary']['rnn']['parameters']['mean']:.0f} params",'GRU':f"{data['summary']['gru']['parameters']['mean']:.0f} params",'LSTM':f"{data['summary']['lstm']['parameters']['mean']:.0f} params",'Sparse BRN':'2,370 B state','Score BRN':'37,217 B state','Last-write':'17,936 B state'}[name]
 parts.append(f'<text x="{x+bw/2:.1f}" y="{H-57}" text-anchor="middle" font-family="Arial" font-size="10" fill="#555">{detail}</text>')
chance=1/64;y=T+PH*(1-chance)
parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" stroke="#b33" stroke-width="1.5" stroke-dasharray="6 5"/><text x="{W-R-2}" y="{y-6:.1f}" text-anchor="end" font-family="Arial" font-size="10" fill="#922">random guess (1/64)</text>')
parts.append('<text x="500" y="451" text-anchor="middle" font-family="Arial" font-size="11" fill="#555">Neural parameter bytes and online memory-state bytes are different resources; values are labeled separately.</text></svg>')
out=ROOT/'results/plots/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.svg'
out.write_text('\n'.join(parts),encoding='utf-8');print(out.relative_to(ROOT))
