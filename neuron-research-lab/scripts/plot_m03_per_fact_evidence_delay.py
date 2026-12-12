import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--raw',required=True);a=ap.parse_args();raw=Path(a.raw);raw=raw if raw.is_absolute() else ROOT/raw;d=json.loads(raw.read_text(encoding='utf-8'))
delays=list(d['summary']);models=['last_write','edrn_v05','edrn_v08','edrn_v10_512','edrn_v10_2048','edrn_v11_per_fact'];labels={'last_write':'Last-write','edrn_v05':'V0.5 provenance','edrn_v08':'V0.8 trust gate','edrn_v10_512':'V1.0, window 512','edrn_v10_2048':'V1.0, window 2048','edrn_v11_per_fact':'V1.1 per-fact age'};colors=['#8795a1','#9a6cb1','#1a8f83','#be5555','#d08a32','#285d90']
W,H=1200,690;L,T,B=85,75,500;PW=470;GAP=110
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;fill:#25343c}.title{font-size:20px;font-weight:bold}.sub{font-size:14px;font-weight:bold}.small{font-size:11px}</style>',f'<text x="70" y="32" class="title">{d["experiment_id"]}: delayed-update accuracy</text>']
for pi,(metric,title) in enumerate([('revision_accuracy','Final revision accuracy'),('prequential','Immediate accuracy after revision reports')]):
 x0=L+pi*(PW+GAP);x1=x0+PW;parts.append(f'<text x="{x0}" y="55" class="sub">{title}</text>')
 for tick in range(6):
  v=tick/5;y=B-v*(B-T);parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e6eaed"/><text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" class="small">{v:.1f}</text>')
 for mi,m in enumerate(models):
  pts=[]
  for di,delay in enumerate(delays):
   x=x0+di*PW/(len(delays)-1);q=d['summary'][delay][m][metric]
   val=q['mean'] if metric!='prequential' else q['true_revision_report']['mean'];y=B-val*(B-T);pts.append((x,y,val))
  parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts)}" fill="none" stroke="{colors[mi]}" stroke-width="2.5"/>')
  for x,y,val in pts:parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[mi]}"/><text x="{x:.1f}" y="{y-8:.1f}" text-anchor="middle" class="small">{val:.2f}</text>')
 for di,delay in enumerate(delays):
  x=x0+di*PW/(len(delays)-1);parts.append(f'<text x="{x:.1f}" y="{B+20}" text-anchor="middle" class="small">{delay} unrelated events</text>')
for i,m in enumerate(models):
 x=85+(i%3)*370;y=575+(i//3)*22;parts.append(f'<line x1="{x}" y1="{y-4}" x2="{x+20}" y2="{y-4}" stroke="{colors[i]}" stroke-width="3"/><text x="{x+27}" y="{y}" class="small">{labels[m]}</text>')
parts.append('<text x="75" y="650" class="small">Five seeds per delay. Final score averages stages 2–4. Immediate score is prequential; lower can mean safer waiting or delayed adaptation.</text>');parts.append('</svg>')
out=ROOT/'results/plots'/f'{raw.stem}.svg';out.write_text('\n'.join(parts),encoding='utf-8');print(out)
