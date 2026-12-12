"""Test label-free target-feature normalization with frozen retrieval gates."""
from __future__ import annotations
import csv,gc,json,platform,statistics,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np,psutil,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import run_natural_text_nll_gate_transfer_v25 as v25

DIRECTIONS=(('frankenstein','shakespeare'),('shakespeare','frankenstein'))

def compare(pack,gate,source_mu,source_sd,target_mu,target_sd,scalar,cfg):
    source_norm,_=v25.score(pack,gate,source_mu,source_sd,scalar,cfg)
    target_norm,_=v25.score(pack,gate,target_mu,target_sd,scalar,cfg)
    result={name:source_norm[name] for name in ('gru_only','fixed_0.93','transferred_scalar')}
    result['source_normalized_gate']=source_norm['transferred_feature_gate']
    result['target_normalized_gate']=target_norm['transferred_feature_gate']
    return result

def summarize(runs,direction,split):
    entries=[r[split][direction] for r in runs];routes=list(entries[0]['results']);summary={}
    for route in routes:
        vals=[e['results'][route]['nll'] for e in entries];acc=[e['results'][route]['accuracy'] for e in entries];alpha=[e['results'][route]['mean_alpha'] for e in entries]
        summary[route]={'nll_mean':statistics.mean(vals),'nll_sd':statistics.stdev(vals),'accuracy_mean':statistics.mean(acc),'accuracy_sd':statistics.stdev(acc),'alpha_mean':statistics.mean(alpha),'alpha_sd':statistics.stdev(alpha)}
    refs={'target_norm_minus_source_norm':'source_normalized_gate','target_norm_minus_fixed':'fixed_0.93','target_norm_minus_scalar':'transferred_scalar'};paired={}
    for name,ref in refs.items():
        delta=[e['results']['target_normalized_gate']['nll']-e['results'][ref]['nll'] for e in entries]
        paired[name]={'mean':statistics.mean(delta),'sd':statistics.stdev(delta),'per_seed':delta,'wins':sum(x<0 for x in delta),'threshold_wins':sum(x<=-0.005 for x in delta)}
    return summary,paired

def draw(out,path):
    W,H=1200,515;top,bottom=112,400;groups={'frankenstein_to_shakespeare':[150,245,340,435,530],'shakespeare_to_frankenstein':[680,775,870,965,1060]};routes=['gru_only','fixed_0.93','transferred_scalar','source_normalized_gate','target_normalized_gate'];labels=['GRU','Fixed .93','Scalar','Source norm','Target norm'];colors=['#9aa6b2','#557b9f','#7da89b','#8b78a8','#d38347'];maxnll=3.5;y=lambda v:bottom-v/maxnll*(bottom-top);parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="#fbfaf7"/>','<style>text{font-family:Arial,sans-serif;fill:#25313a}.title{font-size:21px;font-weight:bold}.sub{font-size:13px;fill:#58636d}.axis{font-size:10px}.small{font-size:9px}</style>','<text x="600" y="34" text-anchor="middle" class="title">Target-statistic normalization for a frozen retrieval gate</text>','<text x="600" y="57" text-anchor="middle" class="sub">Five seeds · gate weights trained on source calibration labels; target scaling uses only unlabeled features</text>']
    for di,direction in enumerate(groups):
        xs=groups[direction];title=direction.replace('_to_',' → ');parts.append(f'<text x="{sum(xs)/5}" y="84" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>')
        for tick in range(4):
            yy=y(tick);parts.append(f'<line x1="{xs[0]-48}" y1="{yy:.1f}" x2="{xs[-1]+42}" y2="{yy:.1f}" stroke="#e0dfda"/>')
            if di==0:parts.append(f'<text x="{xs[0]-55}" y="{yy+4:.1f}" text-anchor="end" class="axis">{tick}</text>')
        for route,label,color,x in zip(routes,labels,colors,xs):
            vals=[r['target_test'][direction]['results'][route]['nll'] for r in out['runs']];m=statistics.mean(vals);sd=statistics.stdev(vals);yy=y(m)
            parts.append(f'<rect x="{x-18}" y="{yy:.1f}" width="36" height="{bottom-yy:.1f}" rx="2" fill="{color}"/><line x1="{x}" y1="{y(m+sd):.1f}" x2="{x}" y2="{y(m-sd):.1f}" stroke="#24313a" stroke-width="1.4"/>')
            for i,v in enumerate(vals):parts.append(f'<circle cx="{x+(i-2)*4}" cy="{y(v):.1f}" r="2.5" fill="#17232a"/>')
            parts.append(f'<text x="{x}" y="{bottom+18}" text-anchor="middle" class="axis">{label}</text><text x="{x}" y="{yy-7:.1f}" text-anchor="middle" class="small">{m:.3f}</text>')
    parts+=['<text x="580" y="464" text-anchor="middle" class="small">Bars show mean ± seed SD; dots show seeds. Lower NLL is better.</text>','</svg>'];path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(parts),encoding='utf-8')

def main():
    cfg=json.loads((ROOT/'experiment_configs/natural_text_target_norm_nll_gate_v26.json').read_text(encoding='utf-8'));torch.set_num_threads(cfg['cpu_threads']);start=time.perf_counter();runs=[]
    for seed in cfg['seeds']:
        domains={name:v25.prepare_domain(name,ROOT/path,seed,cfg) for name,path in cfg['corpora'].items()};row={'seed':seed,'domains':{},'source_test':{},'target_test':{},'timing':{},'memory':{}}
        for name,d in domains.items():row['domains'][name]={k:d[k] for k in ('byte_count','train_bytes','calibration_bytes','test_bytes','parameters','timing','memory')}
        for source_name,target_name in DIRECTIONS:
            gate,source_mu,source_sd,scalar,gate_s,scalar_s=v25.fit_adaptors(domains[source_name]['cal'],seed+len(source_name),cfg)
            target_cal_feats=domains[target_name]['cal'][0]  # Labels are deliberately unused below.
            target_mu=target_cal_feats.mean(0);target_sd=target_cal_feats.std(0).clamp_min(1e-5)
            source_scores,_=v25.score(domains[source_name]['test'],gate,source_mu,source_sd,scalar,cfg)
            direction=f'{source_name}_to_{target_name}';test_scores=compare(domains[target_name]['test'],gate,source_mu,source_sd,target_mu,target_sd,scalar,cfg)
            source_feature_shift=float(((target_mu-source_mu)/source_sd).mean().abs())
            source_feature_scale_ratio=float((target_sd/source_sd).mean())
            row['source_test'][direction]={'results':{'source_normalized_gate':source_scores['transferred_feature_gate'],'target_normalized_gate':source_scores['transferred_feature_gate'],'transferred_scalar':source_scores['transferred_scalar'],'fixed_0.93':source_scores['fixed_0.93']}}
            row['target_test'][direction]={'results':test_scores,'target_normalization':{'feature_mean_from_unlabeled_positions':len(target_cal_feats),'mean_abs_standardized_mean_shift':source_feature_shift,'mean_target_to_source_scale_ratio':source_feature_scale_ratio},'gate_fit_seconds':gate_s,'scalar_fit_seconds':scalar_s}
        row['timing']={n:d['timing'] for n,d in domains.items()};row['memory']={n:d['memory'] for n,d in domains.items()};runs.append(row);print(json.dumps({'seed':seed,'target_test':row['target_test']}),flush=True);del domains;gc.collect()
    directions=[f'{a}_to_{b}' for a,b in DIRECTIONS];summary={};paired={}
    for split in ('source_test','target_test'):
        summary[split]={};paired[split]={}
        for direction in directions:summary[split][direction],paired[split][direction]=summarize(runs,direction,split)
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':__import__('os').cpu_count(),'ram_bytes':psutil.virtual_memory().total,'device':'cpu','process_rss_end_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-start},'runs':runs,'summary':summary,'paired':paired,'limitations':['Target feature scaling uses unlabeled input distributions from the target calibration segment; this is unsupervised transductive adaptation, not zero-shot frozen normalization.','Two related English book corpora only; test positions sampled every third byte and temporally correlated.','Teacher-forced NLL does not establish free-generation quality.','The adaptive gate is established prior work and is not a novel neuron architecture.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8');plot=ROOT/f"results/plots/{cfg['experiment_id']}_{stamp}.svg";draw(out,plot)
    fparam=cfg['gate_width']*len(cfg['features'])+cfg['gate_width']+cfg['gate_width']+1
    fr= runs[0]['domains']['frankenstein'];sh=runs[0]['domains']['shakespeare']
    lines=[f"# {cfg['experiment_id']} — unlabeled target normalization",'',f"Five fresh seeds `{cfg['seeds']}`. Gate weights are fit on source-corpus calibration labels and frozen. Compare source-trained feature normalization with mean/scale estimated from target calibration features only (no target labels), fixed α=.93, and a source-calibrated scalar. Seven de-duplicated features: `{cfg['features']}`. The gate has {fparam} parameters.",'','This tests test-time covariate adaptation, not zero-shot transfer. Adaptive likelihood-trained retrieval gates are known prior work; see [related work](../../docs/retrieval_fusion_related_work.md).',f"The GRU uses hidden size {cfg['hidden_size']}, {cfg['steps']} AdamW updates, batch {cfg['batch_size']}, context {cfg['context_length']}, learning rate {cfg['learning_rate']}; each source gate and scalar use {cfg['gate_steps']} calibration NLL steps (gate width {cfg['gate_width']}, learning rate {cfg['gate_lr']}). The order-4 compact byte index is built from the source/target training prefix only.",f"Chronological splits are 80/10/10. Frankenstein: {fr['byte_count']:,} bytes, {fr['train_bytes']:,} train, {fr['calibration_bytes']:,} calibration, {fr['test_bytes']:,} test. Shakespeare: {sh['byte_count']:,} bytes, {sh['train_bytes']:,} train, {sh['calibration_bytes']:,} calibration, {sh['test_bytes']:,} test. Calibration and test sample every third byte; target scaling reads only target calibration features and never target labels.",'']
    for direction in directions:
        z=summary['target_test'][direction];p=paired['target_test'][direction];lines += [f"## Target test: {direction.replace('_to_',' → ')}",'', '| Route | NLL mean ± SD | Accuracy mean ± SD | Mean α |','|---|---:|---:|---:|']
        for route in ('gru_only','fixed_0.93','transferred_scalar','source_normalized_gate','target_normalized_gate'):
            q=z[route];lines.append(f"| {route} | {q['nll_mean']:.5f} ± {q['nll_sd']:.5f} | {q['accuracy_mean']:.4f} ± {q['accuracy_sd']:.4f} | {q['alpha_mean']:.3f} ± {q['alpha_sd']:.3f} |")
        norm=[r['target_test'][direction]['target_normalization'] for r in runs]
        lines += ['',f"- Target-normalized gate minus source-normalized gate: {p['target_norm_minus_source_norm']['mean']:+.5f} ± {p['target_norm_minus_source_norm']['sd']:.5f} nats/byte; ≥.005 gain on {p['target_norm_minus_source_norm']['threshold_wins']}/5 seeds.",f"- Target-normalized gate minus fixed: {p['target_norm_minus_fixed']['mean']:+.5f} ± {p['target_norm_minus_fixed']['sd']:.5f}; ≥.005 gain on {p['target_norm_minus_fixed']['threshold_wins']}/5.",f"- Target-normalized gate minus scalar: {p['target_norm_minus_scalar']['mean']:+.5f} ± {p['target_norm_minus_scalar']['sd']:.5f}; ≥.005 gain on {p['target_norm_minus_scalar']['threshold_wins']}/5.",f"- Mean absolute standardized feature-mean shift: {statistics.mean(x['mean_abs_standardized_mean_shift'] for x in norm):.3f}; target/source feature-scale ratio: {statistics.mean(x['mean_target_to_source_scale_ratio'] for x in norm):.3f}.",'']
    primary=cfg['primary_direction'];primary_p=paired['target_test'][primary];reverse=next(d for d in directions if d!=primary);reverse_p=paired['target_test'][reverse]
    primary_pass=all(primary_p[k]['threshold_wins']>=4 for k in ('target_norm_minus_source_norm','target_norm_minus_fixed','target_norm_minus_scalar'))
    observed=(f"**Observed:** the compound criterion {'passes' if primary_pass else 'fails'} in {primary}. Target-normalized gating improves ≥.005 over the source-normalized gate on {primary_p['target_norm_minus_source_norm']['threshold_wins']}/5 seeds, while beating fixed/scalar on {primary_p['target_norm_minus_fixed']['threshold_wins']}/5 and {primary_p['target_norm_minus_scalar']['threshold_wins']}/5. In the reverse direction, it improves over source normalization on {reverse_p['target_norm_minus_source_norm']['threshold_wins']}/5 seeds; it still beats the fixed/scalar controls on {reverse_p['target_norm_minus_fixed']['threshold_wins']}/5 and {reverse_p['target_norm_minus_scalar']['threshold_wins']}/5. Target normalization may stabilize the weak transfer direction, but does not meet the predeclared requirement to reliably beat source normalization.")
    lines += [f"![Target normalization transfer results](../../{plot.relative_to(ROOT).as_posix()})",'','## Compute and environment','']
    for name in cfg['corpora']:
        vals=[r['domains'][name]['timing'] for r in runs];mem=[r['domains'][name]['memory'] for r in runs]
        for key in ('index_build_seconds','gru_training_seconds','calibration_inference_seconds','test_inference_seconds'):
            x=[v[key] for v in vals];lines.append(f"- {name} {key}: {statistics.mean(x):.2f} ± {statistics.stdev(x):.2f}s/seed.")
        lines.append(f"- {name} index payload estimate {statistics.mean(m['index_estimated_bytes'] for m in mem):,.0f} B; post-build RSS delta {statistics.mean(m['index_rss_delta_bytes'] for m in mem):,.0f} ± {statistics.stdev(m['index_rss_delta_bytes'] for m in mem):,.0f} B.")
    lines += ['',f"Elapsed {out['environment']['elapsed_seconds']:.1f}s; CPU {out['environment']['cpu']}, {out['environment']['logical_cpus']} logical CPUs, {out['environment']['ram_bytes']/2**30:.1f} GiB RAM; Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}. GRU+index inference time is reported above; gate-forward latency is not separately timed.",'','## Decision','',observed,'',f"Primary direction `{cfg['primary_direction']}` passes only if target normalization improves by ≥.005 nats/byte over source normalization, fixed mix, and scalar on at least four of five seeds. The reverse direction is retained as a control. Target feature statistics are computed on target calibration inputs only; labels are never read for this step. This remains a retrieval sidecar evaluation, not a new language-generation architecture.",'',f"- Config: `experiment_configs/natural_text_target_norm_nll_gate_v26.json`",f"- Runner: `scripts/run_natural_text_target_norm_nll_gate_v26.py`",f"- Raw: `{raw.relative_to(ROOT).as_posix()}`",f"- Plot: `{plot.relative_to(ROOT).as_posix()}`",'']
    report=ROOT/f"experiments/milestone_08/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8');lb=ROOT/'results/leaderboard/natural_text_target_norm_gate_v26.csv';lb.parent.mkdir(parents=True,exist_ok=True)
    with lb.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['split','direction','route','seeds','nll_mean','nll_sd','accuracy_mean','accuracy_sd','alpha_mean'])
        for split in ('source_test','target_test'):
            for direction,z in summary[split].items():
                for route,q in z.items():w.writerow([split,direction,route,len(runs),q['nll_mean'],q['nll_sd'],q['accuracy_mean'],q['accuracy_sd'],q['alpha_mean']])
    print(json.dumps({'raw':str(raw),'report':str(report),'plot':str(plot),'leaderboard':str(lb),'summary':summary['target_test'],'paired':paired['target_test']},indent=2))

if __name__=='__main__':main()
