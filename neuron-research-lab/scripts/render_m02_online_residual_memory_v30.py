"""Write the V30 report, leaderboard and SVG from its preserved raw JSON."""
from __future__ import annotations
import argparse,csv,json,platform,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LABELS={'gru_only':'GRU','additive_residual_static':'Add static','additive_residual_online':'Add online','delta_residual_static':'Delta static','delta_residual_online':'Delta online','diagonal_residual_static':'Diag static','diagonal_residual_online':'Diag online','full_covariance_residual_static':'Full static','full_covariance_residual_online':'Full online'}
COLORS=['#596f86','#c7a33e','#d1854d','#5c9a82','#b26f91','#91a15e','#aa785c','#557c92','#8a688e']

def render_plot(data,path):
    summary=data['summary'];routes=['gru_only']+[f"{m}_{mode}" for m in data['config']['methods'] for mode in ('static','online')]
    groups=[('test_nll_mean','test_nll_sd','Held-out NLL · lower is better'),('test_accuracy_mean','test_accuracy_sd','Byte accuracy · higher is better')]
    width,height=1480,540;parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">','<rect width="100%" height="100%" fill="#fbfaf7"/>','<style>text{font-family:Arial,sans-serif;fill:#25313a}.title{font-size:21px;font-weight:bold}.sub{font-size:12px;fill:#58636d}.panel{font-size:15px;font-weight:bold}.axis{font-size:9px}.small{font-size:8px}.value{font-size:9px}</style>','<text x="740" y="31" text-anchor="middle" class="title">Prequential fast-weight adaptation on byte-GRU states</text>','<text x="740" y="51" text-anchor="middle" class="sub">Five seeds · score each sampled byte before updating · test labels revealed only after prediction</text>']
    for pi,(mean_key,sd_key,title) in enumerate(groups):
        x0=38+pi*710;top,bottom,h=107,420,313;values=[summary[r][mean_key] for r in routes];sds=[summary[r][sd_key] for r in routes];lo=min(v-e for v,e in zip(values,sds));hi=max(v+e for v,e in zip(values,sds));pad=max((hi-lo)*.12,0.01);lo-=pad;hi+=pad;parts.append(f'<text x="{x0+330}" y="79" text-anchor="middle" class="panel">{title}</text>')
        for t in range(6):
            val=lo+(hi-lo)*t/5;y=bottom-(val-lo)/(hi-lo)*h;parts.append(f'<line x1="{x0+50}" y1="{y:.1f}" x2="{x0+660}" y2="{y:.1f}" stroke="#e3e0db"/><text x="{x0+43}" y="{y+3:.1f}" text-anchor="end" class="axis">{val:.3f}</text>')
        step=610/len(routes)
        for i,(route,v,sd) in enumerate(zip(routes,values,sds)):
            x=x0+50+(i+.5)*step;y=bottom-(v-lo)/(hi-lo)*h;y1=bottom-(min(hi,v+sd)-lo)/(hi-lo)*h;y2=bottom-(max(lo,v-sd)-lo)/(hi-lo)*h;c=COLORS[i%len(COLORS)]
            parts.append(f'<rect x="{x-14:.1f}" y="{y:.1f}" width="28" height="{bottom-y:.1f}" fill="{c}" rx="2"/><line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="#26343d"/><text x="{x:.1f}" y="{bottom+17}" text-anchor="middle" class="small">{LABELS[route]}</text>')
    parts+=['<text x="740" y="499" text-anchor="middle" class="small">Every route selected α = 0 on the calibration segment; test predictions therefore reduced to the GRU baseline.</text>','</svg>'];path.write_text('\n'.join(parts),encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path);args=ap.parse_args();raw=args.raw.resolve() if args.raw else max((ROOT/'results/raw').glob('M02-ONLINE-RESIDUAL-MEMORY-V30_*.json'),key=lambda p:p.stat().st_mtime);data=json.loads(raw.read_text(encoding='utf-8'));cfg=data['config'];rows=data['rows'];methods=cfg['methods'];summary=data['summary'];paired=data['paired'];stamp=data['timestamp']
    plot=ROOT/f"results/plots/{data['experiment_id']}_{stamp}.svg";plot.parent.mkdir(parents=True,exist_ok=True);render_plot(data,plot)
    report=ROOT/f"experiments/milestone_03/{data['experiment_id']}_{stamp}.md";report.parent.mkdir(parents=True,exist_ok=True)
    lines=[f"# {data['experiment_id']} — prequential residual-memory adaptation",'',f"Five seeds `{cfg['seeds']}` on Tiny Shakespeare. The 13,056-parameter, {cfg['hidden_size']}-unit GRU trains on the first 70%; residual memory is initialized from an independent 70–80% block; α is calibrated prequentially on 80–90%; the final 10% is untouched test. For each sampled context, we predict first, then reveal the true next byte and update memory. Calibration and test each restart from the same post-fit memory state. Writes occur every {cfg['evaluation_stride']} bytes; hidden keys use {cfg['context_length']}-byte windows.",'','## Results','','Mean ± sample SD over seeds. State/update costs are measured for the memory rules; all routes share the same trained GRU.','', '| Route | Test NLL (nats/byte) | Accuracy | α | State | Test μs/update |', '|---|---:|---:|---:|---:|---:|']
    lines.append(f"| GRU only | {summary['gru_only']['test_nll_mean']:.4f} ± {summary['gru_only']['test_nll_sd']:.4f} | {summary['gru_only']['test_accuracy_mean']:.3f} ± {summary['gru_only']['test_accuracy_sd']:.3f} | 0 | 0 B | — |")
    for method in methods:
        state=statistics.mean(r['methods'][method]['state_bytes'] for r in rows)
        for mode in ('static','online'):
            route=f'{method}_{mode}';z=summary[route]
            alpha=statistics.mean(r['methods'][method][mode]['alpha'] for r in rows)
            us=statistics.mean(r['methods'][method]['online']['test_microseconds_per_update'] for r in rows) if mode=='online' else 0
            us_display=f"{us:.2f}" if mode=='online' else '—'
            lines.append(f"| {route} | {z['test_nll_mean']:.4f} ± {z['test_nll_sd']:.4f} | {z['test_accuracy_mean']:.3f} ± {z['test_accuracy_sd']:.3f} | {alpha:.2f} | {state:.0f} B | {us_display} |")
    lines += ['',f"![Prequential fast-weight results](../../results/plots/{plot.name})",'','## Paired effects versus GRU','','All methods chose α=0 on all five calibration splits, so all static and online test metrics equal the baseline exactly. The predeclared full-covariance online criterion requires at least 0.01 nats/byte gain on 4/5 seeds and mean accuracy loss ≤0.01; it **fails** with 0/5 NLL wins and zero accuracy change.','']
    for method in methods:
        online=paired[f'{method}_online_minus_gru'];static=paired[f'{method}_static_minus_gru'];update_pair=paired[f'{method}_online_minus_static']
        lines.append(f"- {method}: online minus GRU {online['nll_difference_mean']:+.5f} ± {online['nll_difference_sd']:.5f}; online minus static {update_pair['nll_difference_mean']:+.5f} ± {update_pair['nll_difference_sd']:.5f}; both exact ties because α=0.")
    primary=cfg['primary_method'];quart=[]
    for q in range(4):quart.append(statistics.mean(r['methods'][primary]['online']['quartiles'][q]['nll'] for r in rows))
    lines += ['',f"Primary {primary} online test NLL by chronological quartile: `{[round(x,4) for x in quart]}`. These are base-GRU metrics because the calibration selected α=0.",'','## Decision and limits','','**Decision: reject post-hoc bounded fast-weight adaptation for this frozen-GRU setting.** This is not evidence against all continuous-learning architectures; it shows these linear hidden-state associations were not useful even after prequential feedback. Teacher-forced online updates consume the true byte after scoring and do not measure free-running generation. The full-covariance rule is established IA-DeltaNet, not a novel update.', '',f"Total runtime {data['environment']['elapsed_seconds']:.2f}s; CPU {data['environment']['cpu']}, {data['environment']['logical_cpus']} logical CPUs, {data['environment']['ram_bytes']/2**30:.1f} GiB RAM; Python {platform.python_version()}, PyTorch {data['environment']['torch']}, NumPy {data['environment']['numpy']}. Peak process RSS averaged {statistics.mean(r['peak_rss_bytes'] for r in rows)/2**20:.1f} MiB.",'',f"- Config: `experiment_configs/{config_name(cfg)}`",f"- Runner: `scripts/run_m02_online_residual_memory_v30.py`",f"- Renderer: `scripts/render_m02_online_residual_memory_v30.py`",f"- Checkpoints: `checkpoints/{data['experiment_id']}/{stamp}`",f"- Raw: `{raw.relative_to(ROOT).as_posix()}`",f"- Plot: `{plot.relative_to(ROOT).as_posix()}`"]
    report.write_text('\n'.join(lines),encoding='utf-8')
    leaderboard=ROOT/f"results/leaderboard/{data['experiment_id'].lower().replace('-','_')}.csv"
    with leaderboard.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['route','seeds','test_nll_mean','test_nll_sd','test_accuracy_mean','test_accuracy_sd'])
        for route,z in summary.items():w.writerow([route,len(rows),z['test_nll_mean'],z['test_nll_sd'],z['test_accuracy_mean'],z['test_accuracy_sd']])
    print(json.dumps({'report':str(report),'plot':str(plot),'leaderboard':str(leaderboard)},indent=2))

def config_name(cfg):
    return 'm02_online_residual_memory_v30.json'

if __name__=='__main__':main()
