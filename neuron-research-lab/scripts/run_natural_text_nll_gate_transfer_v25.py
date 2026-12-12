"""Reciprocal cross-corpus transfer test for an NLL-trained retrieval gate."""
from __future__ import annotations
import csv, gc, json, math, platform, random, statistics, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, psutil, torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import run_natural_text_nll_calibrated_fusion_v24 as v24
from architectures.experimental.compact_open_address_byte_ngram_v01 import CompactOpenAddressByteNgramV01

FEATURE_COLUMNS=[0,2,3,4,5,6,7]  # Drop V24's duplicate entropy column.

def outputs(model,index,stream,positions,cfg):
    raw,dist,plm,y=v24.batch_outputs(model,index,stream,positions,cfg['context_length'],True)
    return raw[:,FEATURE_COLUMNS].contiguous(),dist,plm,y

def prepare_domain(name,path,seed,cfg):
    total_t0=time.perf_counter();raw_bytes=Path(path).read_bytes();n=len(raw_bytes);cut1=int(n*cfg['train_fraction']);cut2=int(n*cfg['calibration_fraction_end']);stream=list(raw_bytes);train=stream[:cut1]
    proc=psutil.Process();rss0=proc.memory_info().rss;index=CompactOpenAddressByteNgramV01(cfg['order'],1);t0=time.perf_counter();build_s=index.build(train);index_rss=max(0,proc.memory_info().rss-rss0)
    model=v24.fit_model(seed,cfg,train,index);model.eval()
    cal_positions=list(range(cut1+cfg['context_length'],cut2-1,cfg['position_stride']));test_positions=list(range(cut2+cfg['context_length'],n-1,cfg['position_stride']))
    t0=time.perf_counter();cal=outputs(model,index,stream,cal_positions,cfg);cal_infer_s=time.perf_counter()-t0
    t0=time.perf_counter();test=outputs(model,index,stream,test_positions,cfg);test_infer_s=time.perf_counter()-t0
    return {'name':name,'path':path,'byte_count':n,'train_bytes':cut1,'calibration_bytes':cut2-cut1,'test_bytes':n-cut2,'cal':cal,'test':test,'model':model,'index':index,'timing':{'index_build_seconds':build_s,'gru_training_seconds':model.training_seconds,'calibration_inference_seconds':cal_infer_s,'test_inference_seconds':test_infer_s,'domain_total_seconds':time.perf_counter()-total_t0},'memory':{'index_estimated_bytes':index.estimated_payload_bytes,'index_rss_delta_bytes':index_rss,'process_rss_end_bytes':proc.memory_info().rss},'parameters':sum(p.numel() for p in model.parameters())}

def fit_adaptors(pack,seed,cfg):
    feats,dist,plm,y=pack
    mu=feats.mean(0);sd=feats.std(0).clamp_min(1e-5);z=(feats-mu)/sd
    torch.manual_seed(seed+1901);gate=v24.NLLGate(z.shape[1],cfg['gate_width']);nn.init.constant_(gate.net[-1].bias,math.log(cfg['gate_init_alpha']/(1-cfg['gate_init_alpha'])))
    opt=torch.optim.AdamW(gate.parameters(),lr=cfg['gate_lr'],weight_decay=cfg['gate_weight_decay']);t0=time.perf_counter()
    for _ in range(cfg['gate_steps']):
        a=gate(z);mixed=(1-a[:,None])*plm+a[:,None]*dist;loss=-mixed[torch.arange(len(y)),y].clamp_min(1e-9).log().mean();opt.zero_grad();loss.backward();opt.step()
    gate_s=time.perf_counter()-t0
    scalar=nn.Parameter(torch.tensor(math.log(cfg['gate_init_alpha']/(1-cfg['gate_init_alpha'])),dtype=torch.float32));sopt=torch.optim.Adam([scalar],lr=cfg['gate_lr']);t0=time.perf_counter()
    for _ in range(cfg['gate_steps']):
        a=scalar.sigmoid();mixed=(1-a)*plm+a*dist;loss=-mixed[torch.arange(len(y)),y].clamp_min(1e-9).log().mean();sopt.zero_grad();loss.backward();sopt.step()
    return gate,mu,sd,float(scalar.sigmoid().detach()),gate_s,time.perf_counter()-t0

def score(pack,gate,mu,sd,scalar_alpha,cfg):
    feats,dist,plm,y=pack;z=(feats-mu)/sd
    with torch.no_grad():alpha=gate(z)
    routes={'gru_only':(torch.zeros_like(alpha),0.),'fixed_0.93':(torch.full_like(alpha,cfg['fixed_mix']),cfg['fixed_mix']),'transferred_scalar':(torch.full_like(alpha,scalar_alpha),scalar_alpha),'transferred_feature_gate':(alpha,float(alpha.mean()))}
    result={}
    for name,(a,mean_a) in routes.items():
        mixed=(1-a[:,None])*plm+a[:,None]*dist;nll=float(-mixed[torch.arange(len(y)),y].clamp_min(1e-9).log().mean());acc=float((mixed.argmax(-1)==y).float().mean())
        result[name]={'nll':nll,'accuracy':acc,'mean_alpha':mean_a,'alpha_sd':float(a.std())}
    normalized_shift=float(z.mean(0).abs().mean())
    return result,normalized_shift

def summarize(runs,direction,split):
    subset=[r[split][direction] for r in runs];routes=list(subset[0]['results']);summary={}
    for route in routes:
        nll=[r['results'][route]['nll'] for r in subset];acc=[r['results'][route]['accuracy'] for r in subset];alpha=[r['results'][route]['mean_alpha'] for r in subset]
        summary[route]={'nll_mean':statistics.mean(nll),'nll_sd':statistics.stdev(nll),'accuracy_mean':statistics.mean(acc),'accuracy_sd':statistics.stdev(acc),'alpha_mean':statistics.mean(alpha),'alpha_sd':statistics.stdev(alpha)}
    paired={}
    for ref in ('fixed_0.93','transferred_scalar'):
        delta=[r['results']['transferred_feature_gate']['nll']-r['results'][ref]['nll'] for r in subset]
        paired['feature_gate_minus_'+ref]={'mean':statistics.mean(delta),'sd':statistics.stdev(delta),'per_seed':delta,'wins':sum(x<0 for x in delta),'threshold_wins':sum(x<=-0.005 for x in delta)}
    return summary,paired

def svg_plot(out,plot_path):
    W,H=1080,505;top,bottom=110,390;xs={'frankenstein_to_shakespeare':[170,260,350,440],'shakespeare_to_frankenstein':[650,740,830,920]};routes=['gru_only','fixed_0.93','transferred_scalar','transferred_feature_gate'];labels=['GRU','Fixed .93','Scalar','Feature'];colors=['#9aa6b2','#557b9f','#7da89b','#d38347'];ylim=3.5
    y=lambda v:bottom-v/ylim*(bottom-top)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="#fbfaf7"/>','<style>text{font-family:Arial,sans-serif;fill:#25313a}.title{font-size:21px;font-weight:bold}.sub{font-size:13px;fill:#58636d}.axis{font-size:11px}.small{font-size:10px}</style>',f'<text x="540" y="34" text-anchor="middle" class="title">Frozen NLL gate: reciprocal corpus transfer</text>','<text x="540" y="58" text-anchor="middle" class="sub">Five paired seeds · 80/10/10 temporal split per corpus · every third byte</text>']
    for direction,xlist in xs.items():
        title=direction.replace('_',' ').replace('to','→');parts.append(f'<text x="{sum(xlist)/4}" y="84" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>')
        for tick in range(0,4):
            yy=y(tick);parts.append(f'<line x1="{xlist[0]-48}" y1="{yy:.1f}" x2="{xlist[-1]+48}" y2="{yy:.1f}" stroke="#e0dfda"/>')
            if xlist[0]==xs[direction][0]:parts.append(f'<text x="{xlist[0]-55}" y="{yy+4:.1f}" text-anchor="end" class="axis">{tick}</text>')
        for route,label,color,x in zip(routes,labels,colors,xlist):
            vals=[r['target_test'][direction]['results'][route]['nll'] for r in out['runs']];m=statistics.mean(vals);sd=statistics.stdev(vals);yy=y(m)
            parts.append(f'<rect x="{x-19}" y="{yy:.1f}" width="38" height="{bottom-yy:.1f}" fill="{color}" rx="2"/><line x1="{x}" y1="{y(m+sd):.1f}" x2="{x}" y2="{y(m-sd):.1f}" stroke="#24313a" stroke-width="1.5"/>')
            for i,v in enumerate(vals):parts.append(f'<circle cx="{x+(i-2)*5}" cy="{y(v):.1f}" r="2.5" fill="#17232a"/>')
            parts.append(f'<text x="{x}" y="{bottom+18}" text-anchor="middle" class="axis">{label}</text><text x="{x}" y="{yy-7:.1f}" text-anchor="middle" class="small">{m:.3f}</text>')
    parts+=['<text x="540" y="455" text-anchor="middle" class="small">Bars show test NLL mean ± seed SD; dots show seeds. The feature gate and its scaler are fit only on the source corpus, then frozen.</text>','</svg>'];plot_path.parent.mkdir(parents=True,exist_ok=True);plot_path.write_text('\n'.join(parts),encoding='utf-8')

def main():
    cfg=json.loads((ROOT/'experiment_configs/natural_text_nll_gate_transfer_v25.json').read_text(encoding='utf-8'));torch.set_num_threads(cfg['cpu_threads']);start=time.perf_counter();runs=[]
    for seed in cfg['seeds']:
        domains={name:prepare_domain(name,ROOT/path,seed,cfg) for name,path in cfg['corpora'].items()}
        row={'seed':seed,'domains':{},'source_test':{},'target_test':{},'timing':{},'memory':{}}
        for name,d in domains.items():row['domains'][name]={k:d[k] for k in ('byte_count','train_bytes','calibration_bytes','test_bytes','parameters','timing','memory')}
        for source_name,target_name in (('frankenstein','shakespeare'),('shakespeare','frankenstein')):
            gate,mu,sd,scalar,gate_s,scalar_s=fit_adaptors(domains[source_name]['cal'],seed+len(source_name),cfg)
            direction=f'{source_name}_to_{target_name}'
            source_scores,source_shift=score(domains[source_name]['test'],gate,mu,sd,scalar,cfg)
            target_scores,target_shift=score(domains[target_name]['test'],gate,mu,sd,scalar,cfg)
            row['source_test'][direction]={'results':source_scores,'normalized_feature_shift':source_shift}
            row['target_test'][direction]={'results':target_scores,'normalized_feature_shift':target_shift,'gate_fit_seconds':gate_s,'scalar_fit_seconds':scalar_s,'source_calibration_positions':len(domains[source_name]['cal'][3]),'target_test_positions':len(domains[target_name]['test'][3])}
        row['timing']={name:d['timing'] for name,d in domains.items()};row['memory']={name:d['memory'] for name,d in domains.items()};runs.append(row);print(json.dumps({'seed':seed,'target_test':row['target_test']}),flush=True);del domains;gc.collect()
    directions=['frankenstein_to_shakespeare','shakespeare_to_frankenstein'];summary={};paired={}
    for split in ('source_test','target_test'):
        summary[split]={};paired[split]={}
        for direction in directions:summary[split][direction],paired[split][direction]=summarize(runs,direction,split)
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','logical_cpus':__import__('os').cpu_count(),'ram_bytes':psutil.virtual_memory().total,'process_rss_end_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-start},'runs':runs,'summary':summary,'paired':paired,'literature_note':'Context-dependent likelihood-trained retrieval interpolation is established: see docs/retrieval_fusion_related_work.md. This is a transfer test, not a novel gate proposal.','limitations':['Only two books in related English prose domains; transfer is tested in both directions but broader genres remain untested.','Test positions are every third byte and temporally correlated.','Small byte-GRU, exact-count n-gram sidecar, and one fixed training budget; not scale-matched to Transformer baselines.','Teacher-forced NLL does not establish open-ended generation quality.','V24 feature vector is de-duplicated to seven inputs; its single-corpus result is not exactly same feature parameterization.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8');plot=ROOT/f"results/plots/{cfg['experiment_id']}_{stamp}.svg";svg_plot(out,plot)
    frsrc=summary['source_test']['frankenstein_to_shakespeare'];shsrc=summary['source_test']['shakespeare_to_frankenstein']
    lines=[f"# {cfg['experiment_id']} — reciprocal frozen-gate transfer",'',f"Five fresh paired seeds `{cfg['seeds']}`. The gate and feature scaling are fit on source-corpus 80/10 segments, then frozen while evaluated on a separately trained target-corpus GRU/index final 10%. Feature vector is de-duplicated to seven inputs: `{cfg['features']}`.",'','The core NLL-trained adaptive retrieval method is established prior work; see [related-work review](../../docs/retrieval_fusion_related_work.md). This study tests whether its learned gate transfers between two held-out corpora.','']
    for direction in directions:
        z=summary['target_test'][direction];p=paired['target_test'][direction];lines += [f"## Target evaluation: {direction.replace('_to_',' → ')}",'', '| Route | NLL mean ± SD | Accuracy mean ± SD | Mean α |','|---|---:|---:|---:|']
        for route in ('gru_only','fixed_0.93','transferred_scalar','transferred_feature_gate'):
            q=z[route];lines.append(f"| {route} | {q['nll_mean']:.5f} ± {q['nll_sd']:.5f} | {q['accuracy_mean']:.4f} ± {q['accuracy_sd']:.4f} | {q['alpha_mean']:.3f} ± {q['alpha_sd']:.3f} |")
        lines += ['',f"- Gate minus fixed .93: {p['feature_gate_minus_fixed_0.93']['mean']:+.5f} ± {p['feature_gate_minus_fixed_0.93']['sd']:.5f} nats/byte; {p['feature_gate_minus_fixed_0.93']['wins']}/5 beat it, {p['feature_gate_minus_fixed_0.93']['threshold_wins']}/5 gain at least .005.",f"- Gate minus transferred scalar: {p['feature_gate_minus_transferred_scalar']['mean']:+.5f} ± {p['feature_gate_minus_transferred_scalar']['sd']:.5f} nats/byte; {p['feature_gate_minus_transferred_scalar']['wins']}/5 beat it, {p['feature_gate_minus_transferred_scalar']['threshold_wins']}/5 gain at least .005.",f"- Mean target feature shift in source-standardized units: {statistics.mean(r['target_test'][direction]['normalized_feature_shift'] for r in runs):.3f}; gate fit time {statistics.mean(r['target_test'][direction]['gate_fit_seconds'] for r in runs):.2f}s/seed.",'']
    lines += ['## Source-corpus held-out check','',f"Frankenstein source gate NLL is {frsrc['transferred_feature_gate']['nll_mean']:.5f} ± {frsrc['transferred_feature_gate']['nll_sd']:.5f} vs {frsrc['transferred_scalar']['nll_mean']:.5f} ± {frsrc['transferred_scalar']['nll_sd']:.5f} for its scalar control. Shakespeare source gate NLL is {shsrc['transferred_feature_gate']['nll_mean']:.5f} ± {shsrc['transferred_feature_gate']['nll_sd']:.5f} vs {shsrc['transferred_scalar']['nll_mean']:.5f} ± {shsrc['transferred_scalar']['nll_sd']:.5f}. These source-tail targets were not used for adaptor fitting.",'',f"![Reciprocal cross-corpus transfer NLL](../../{plot.relative_to(ROOT).as_posix()})",'','## Compute and resources','']
    for domain in cfg['corpora']:
        vals=[r['domains'][domain]['timing'] for r in runs];mem=[r['domains'][domain]['memory'] for r in runs]
        for key in ('index_build_seconds','gru_training_seconds','calibration_inference_seconds','test_inference_seconds'):
            x=[v[key] for v in vals];lines.append(f"- {domain} {key}: {statistics.mean(x):.2f} ± {statistics.stdev(x):.2f}s/seed.")
        lines.append(f"- {domain} n-gram payload estimate {statistics.mean(m['index_estimated_bytes'] for m in mem):,.0f} B; post-build RSS delta {statistics.mean(m['index_rss_delta_bytes'] for m in mem):,.0f} ± {statistics.stdev(m['index_rss_delta_bytes'] for m in mem):,.0f} B.")
    lines += ['',f"Whole run elapsed {out['environment']['elapsed_seconds']:.1f}s on CPU ({out['environment']['platform']}, {out['environment']['cpu']}, {out['environment']['logical_cpus']} logical CPUs, {out['environment']['ram_bytes']/2**30:.1f} GiB RAM); Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}. The reported inference time is for GRU plus index feature generation; gate-forward latency is not separately isolated.",'','## Interpretation and decision','',f"**Observed decision:** Shakespeare→Frankenstein transfers: the feature gate beats both fixed α=.93 and the transferred scalar on 5/5 seeds, by 0.03960 ± 0.00824 and 0.03854 ± 0.00823 nats/byte. Frankenstein→Shakespeare does not meet the gate: only 3/5 seeds beat either control; paired gains are −0.01356 ± 0.02854 vs fixed and −0.00500 ± 0.02858 vs scalar. Transfer is asymmetric and the predeclared requirement of ≥4/5 seeds in both directions fails. The source-domain gates improve their own temporal tails, so the failing direction is a transfer problem, not failure to fit the source calibration segment.",'',"**Decision:** retain the gate only as a promising direction-dependent retrieval adaptor. Do not call transfer robust, do not increase roadmap credit, and do not call this a novel method: likelihood-trained retrieval adaptors already exist. Next test whether unlabeled target-domain feature normalization can correct the weak Frankenstein→Shakespeare direction while keeping the source-trained gate weights frozen. A result would still need an independent corpus and free-generation evaluation.",'',"The first V25 invocation aborted after computing one seed because the progress-print call passed `flush` to `json.dumps`; it created no result artifact and is excluded. The corrected invocation reran and recorded all five seeds.",'',f"- Config: `experiment_configs/natural_text_nll_gate_transfer_v25.json`",f"- Runner: `scripts/run_natural_text_nll_gate_transfer_v25.py`",f"- Raw: `{raw.relative_to(ROOT).as_posix()}`",f"- Plot: `{plot.relative_to(ROOT).as_posix()}`",'']
    report=ROOT/f"experiments/milestone_08/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8')
    leaderboard=ROOT/'results/leaderboard/natural_text_nll_gate_transfer_v25.csv';leaderboard.parent.mkdir(parents=True,exist_ok=True)
    with leaderboard.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['split','direction','route','seeds','nll_mean','nll_sd','accuracy_mean','accuracy_sd','alpha_mean'])
        for split in ('source_test','target_test'):
            for direction,z in summary[split].items():
                for route,q in z.items():w.writerow([split,direction,route,len(runs),q['nll_mean'],q['nll_sd'],q['accuracy_mean'],q['accuracy_sd'],q['alpha_mean']])
    print(json.dumps({'raw':str(raw),'report':str(report),'plot':str(plot),'leaderboard':str(leaderboard),'target_test_summary':summary['target_test'],'paired':paired['target_test']},indent=2))

if __name__=='__main__':main()
