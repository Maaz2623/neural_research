"""Render a V29 NLL and memory-accuracy SVG from raw JSON."""
from __future__ import annotations
import argparse, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LABELS={'gru_only':'GRU','additive_full_target':'Add full','delta_full_target':'Delta full','additive_residual_target':'Add resid.','delta_residual_target':'Delta resid.','diagonal_residual_target':'Diag resid.','full_covariance_residual_target':'Full cov. resid.'}
COLORS=['#596f86','#c7a33e','#d1854d','#5c9a82','#b26f91','#8a9e63','#9a718f']
def panel(parts,x0,title,routes,means,sds,lo,hi):
    top,bottom,height=115,390,275
    parts.append(f'<text x="{x0+325}" y="86" text-anchor="middle" class="panel">{title}</text>')
    for i in range(6):
        value=lo+(hi-lo)*i/5;y=bottom-(value-lo)/(hi-lo)*height
        parts.append(f'<line x1="{x0+55}" y1="{y:.1f}" x2="{x0+625}" y2="{y:.1f}" stroke="#e3e0db"/><text x="{x0+47}" y="{y+4:.1f}" text-anchor="end" class="axis">{value:.2f}</text>')
    step=570/len(routes)
    for i,route in enumerate(routes):
        x=x0+55+(i+.5)*step;v=means[i];sd=sds[i];y=bottom-(v-lo)/(hi-lo)*height;y1=bottom-(min(hi,v+sd)-lo)/(hi-lo)*height;y2=bottom-(max(lo,v-sd)-lo)/(hi-lo)*height;c=COLORS[i%len(COLORS)]
        parts.append(f'<rect x="{x-17:.1f}" y="{y:.1f}" width="34" height="{bottom-y:.1f}" fill="{c}" rx="2"/><line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="#24313a" stroke-width="2"/><text x="{x:.1f}" y="{bottom+18}" text-anchor="middle" class="small">{LABELS.get(route,route)}</text><text x="{x:.1f}" y="{y-7:.1f}" text-anchor="middle" class="value">{v:.3f}</text>')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path);args=ap.parse_args();raw=args.raw.resolve() if args.raw else max((ROOT/'results/raw').glob('M02-FAST-WEIGHT-RESIDUAL-MEMORY-V29_*.json'),key=lambda p:p.stat().st_mtime);data=json.loads(raw.read_text(encoding='utf-8'));summary=data['summary'];methods=data['config']['methods'];routes=['gru_only']+methods
    nll=[summary['gru_only']['test_nll_mean']]+[summary[m]['test_nll_mean'] for m in methods];nllsd=[summary['gru_only']['test_nll_sd']]+[summary[m]['test_nll_sd'] for m in methods]
    acc=[summary['gru_only']['test_accuracy_mean']]+[summary[m]['memory_only_accuracy_mean'] for m in methods];accsd=[summary['gru_only']['test_accuracy_sd']]+[summary[m]['memory_only_accuracy_sd'] for m in methods]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="510" viewBox="0 0 1400 510">','<rect width="100%" height="100%" fill="#fbfaf7"/>','<style>text{font-family:Arial,sans-serif;fill:#25313a}.title{font-size:21px;font-weight:bold}.sub{font-size:12px;fill:#58636d}.panel{font-size:15px;font-weight:bold}.axis{font-size:10px}.small{font-size:9px}.value{font-size:9px;font-weight:bold}</style>','<text x="700" y="32" text-anchor="middle" class="title">Out-of-sample residual memory on byte-GRU states</text>','<text x="700" y="53" text-anchor="middle" class="sub">Five seeds · held-out final 10% · memory fitted on a separate text block</text>']
    lo=min(v-e for v,e in zip(nll,nllsd))-.01;hi=max(v+e for v,e in zip(nll,nllsd))+.01
    panel(parts,30,'Test NLL · calibrated routes',routes,nll,nllsd,lo,hi);panel(parts,710,'Standalone memory accuracy · diagnostic',routes,acc,accsd,0,max(acc)+max(accsd)+.03)
    parts+=['<text x="700" y="477" text-anchor="middle" class="small">Every calibrated route chose α = 0 on all seeds, so fused NLL equals GRU-only exactly.</text>','</svg>']
    dest=ROOT/f"results/plots/{data['experiment_id']}_{data['timestamp']}.svg";dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text('\n'.join(parts),encoding='utf-8')
    report=ROOT/f"experiments/milestone_08/{data['experiment_id']}_{data['timestamp']}.md"
    if report.exists():
        body=report.read_text(encoding='utf-8');image=f"![Held-out loss and standalone memory accuracy](../../results/plots/{dest.name})"
        if image not in body:report.write_text(body+'\n\n'+image+'\n',encoding='utf-8')
    print(dest)
if __name__=='__main__':main()
