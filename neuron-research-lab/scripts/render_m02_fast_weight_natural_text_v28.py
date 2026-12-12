"""Render a compact SVG summary from a V28 raw result JSON."""
from __future__ import annotations
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = ['#596f86', '#d1854d', '#5c9a82', '#a36c94', '#c7a33e']
LABELS = {'gru_only':'GRU', 'additive_fast_weight':'Additive', 'delta_rule':'Delta', 'diagonal_preconditioned_delta':'Diagonal', 'full_covariance_preconditioned_delta':'Full cov.'}

def panel(parts, x0, metric, title, routes, values, errors, colors, lo, hi, unit=''):
    top, bottom, height = 116, 390, 274
    parts.append(f'<text x="{x0+240}" y="87" text-anchor="middle" class="panel">{title}</text>')
    for tick_i in range(6):
        value = lo + (hi-lo)*tick_i/5
        y = bottom - (value-lo)/(hi-lo)*height
        parts.append(f'<line x1="{x0+54}" y1="{y:.1f}" x2="{x0+470}" y2="{y:.1f}" stroke="#e3e0db"/><text x="{x0+45}" y="{y+4:.1f}" text-anchor="end" class="axis">{value:.2f}{unit}</text>')
    step = 416/max(1,len(routes))
    for i, route in enumerate(routes):
        x = x0+54+(i+0.5)*step
        value, error = values[i], errors[i]
        y = bottom-(value-lo)/(hi-lo)*height
        y1 = bottom-(min(hi,value+error)-lo)/(hi-lo)*height
        y2 = bottom-(max(lo,value-error)-lo)/(hi-lo)*height
        color = colors[i%len(colors)]
        parts.append(f'<rect x="{x-18:.1f}" y="{y:.1f}" width="36" height="{bottom-y:.1f}" fill="{color}" rx="2"/><line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="#26343d" stroke-width="2"/><line x1="{x-5:.1f}" y1="{y1:.1f}" x2="{x+5:.1f}" y2="{y1:.1f}" stroke="#26343d"/><line x1="{x-5:.1f}" y1="{y2:.1f}" x2="{x+5:.1f}" y2="{y2:.1f}" stroke="#26343d"/><text x="{x:.1f}" y="{bottom+18}" text-anchor="middle" class="small">{LABELS.get(route,route)}</text>')
        parts.append(f'<text x="{x:.1f}" y="{y-8:.1f}" text-anchor="middle" class="value">{value:.3f}</text>')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path);args=ap.parse_args()
    raw=args.raw.resolve() if args.raw else max((ROOT/'results/raw').glob('M02-FAST-WEIGHT-NATURAL-TEXT-V28_*.json'),key=lambda p:p.stat().st_mtime)
    data=json.loads(raw.read_text(encoding='utf-8'));summary=data['summary'];methods=data['config']['methods'];routes=['gru_only']+methods
    short=['GRU','Additive','Delta','Diagonal','Full cov.'];colors=COLORS
    nll=[summary['gru_only']['test_nll_mean']]+[summary[m]['test_nll_mean'] for m in methods]
    nll_sd=[summary['gru_only']['test_nll_sd']]+[summary[m]['test_nll_sd'] for m in methods]
    acc=[summary['gru_only']['test_accuracy_mean']]+[summary[m]['memory_only_accuracy_mean'] for m in methods]
    acc_sd=[summary['gru_only']['test_accuracy_sd']]+[summary[m]['memory_only_accuracy_sd'] for m in methods]
    all_colors=colors[:len(routes)]
    nll_lo=min(v-e for v,e in zip(nll,nll_sd))-.01;nll_hi=max(v+e for v,e in zip(nll,nll_sd))+.01
    acc_lo=0;acc_hi=max(acc)+max(acc_sd)+.02
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="510" viewBox="0 0 1180 510">','<rect width="100%" height="100%" fill="#fbfaf7"/>','<style>text{font-family:Arial,sans-serif;fill:#25313a}.title{font-size:21px;font-weight:bold}.sub{font-size:12px;fill:#58636d}.panel{font-size:15px;font-weight:bold}.axis{font-size:10px}.small{font-size:10px}.value{font-size:10px;font-weight:bold}</style>','<text x="590" y="33" text-anchor="middle" class="title">Fast-weight memory on frozen byte-GRU states</text>','<text x="590" y="55" text-anchor="middle" class="sub">Five seeds · Tiny Shakespeare · final 10% chronological tail · bars show mean ± seed SD</text>']
    panel(parts,54,'test_nll','Held-out NLL · lower is better',routes,nll,nll_sd,all_colors,nll_lo,nll_hi,'')
    panel(parts,628,'memory_only_accuracy','Standalone memory accuracy · GRU shown for reference',routes,acc,acc_sd,all_colors,acc_lo,acc_hi,'%')
    parts += ['<text x="590" y="480" text-anchor="middle" class="small">The calibrated fusion chose α = 0 for every route and seed, so fused test NLL equals the GRU baseline exactly.</text>','</svg>']
    out=ROOT/f"results/plots/{data['experiment_id']}_{data['timestamp']}.svg";out.parent.mkdir(parents=True,exist_ok=True);out.write_text('\n'.join(parts),encoding='utf-8')
    report=ROOT/f"experiments/milestone_08/{data['experiment_id']}_{data['timestamp']}.md"
    if report.exists():
        body=report.read_text(encoding='utf-8')
        image=f"![Held-out loss and standalone memory accuracy](../../results/plots/{out.name})"
        if image not in body:report.write_text(body+'\n\n'+image+'\n',encoding='utf-8')
    print(out)

if __name__=='__main__':main()
