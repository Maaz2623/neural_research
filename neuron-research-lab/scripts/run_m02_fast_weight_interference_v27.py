"""Controlled online-associative-memory interference and revision experiment."""
from __future__ import annotations
import argparse,csv,gc,json,platform,statistics,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np,psutil

ROOT=Path(__file__).resolve().parents[1]

def make_keys(seed,rho,nkeys,dim):
    rng=np.random.default_rng(seed);common=rng.normal(size=(1,dim));private=rng.normal(size=(nkeys,dim))
    keys=np.sqrt(rho)*common+np.sqrt(1-rho)*private;keys/=np.maximum(np.linalg.norm(keys,axis=1,keepdims=True),1e-12)
    tri=np.triu_indices(nkeys,1);mean_cos=float((keys@keys.T)[tri].mean());return rng,keys.astype(np.float32),mean_cos

def make_stream(rng,cfg):
    n=cfg['key_count'];rev_n=cfg['revision_count'];rev_keys=np.sort(rng.choice(n,size=rev_n,replace=False));unchanged=np.asarray([i for i in range(n) if i not in set(rev_keys)],dtype=np.int64)
    target=np.arange(n,dtype=np.int64);target[rev_keys]=n+np.arange(rev_n,dtype=np.int64)
    init=list(rng.permutation(n));stable=rng.choice(n,size=cfg['stable_distractor_updates'],replace=True,p=np.full(n,1/n)).tolist()
    rev_prob=np.full(rev_n,1/rev_n);unprob=np.arange(1,len(unchanged)+1,dtype=np.float64)**(-cfg['zipf_exponent']);unprob/=unprob.sum()
    revision=[]
    for _ in range(cfg['revision_updates']):
        key=int(rng.choice(rev_keys) if rng.random()<cfg['revision_key_probability'] else rng.choice(unchanged,p=unprob))
        revision.append(key)
    post=rng.choice(unchanged,size=cfg['post_revision_distractor_updates'],replace=True,p=unprob).tolist()
    return init+stable+revision+post,target,rev_keys,unchanged

def run_method(method,keys,events,target,rev_keys,unchanged,cfg):
    dk=cfg['key_dim'];dv=cfg['key_count']+cfg['revision_count'];M=np.zeros((dv,dk),dtype=np.float32);exact=np.arange(cfg['key_count'],dtype=np.int64)
    pdiag=np.ones(dk,dtype=np.float32);pinv=np.eye(dk,dtype=np.float32);beta=cfg['write_strength'];eps=1e-12;t0=time.perf_counter()
    for kid in events:
        k=keys[kid];value=int(target[kid])
        if method=='exact_dictionary_upper_bound':exact[kid]=value;continue
        v=np.zeros(dv,dtype=np.float32);v[value]=1.
        if method=='additive_fast_weight':M+=beta*np.outer(v,k)
        else:
            pred=M@k;e=v-pred
            if method=='delta_rule':direction=k
            elif method=='diagonal_preconditioned_delta':
                pk=pdiag*k;denom=max(float(k@pk),eps);direction=pk/denom
                pdiag=pdiag/(1.+pdiag*(k*k))
            elif method=='full_covariance_preconditioned_delta':
                pk=pinv@k;denom=max(float(k@pk),eps);direction=pk/denom
                pinv-=np.outer(pk,pk)/(1.+float(k@pk))
            else:raise ValueError(method)
            M+=beta*np.outer(e,direction)
    elapsed=time.perf_counter()-t0
    if method=='exact_dictionary_upper_bound':predicted=exact
    else:predicted=np.argmax(M@keys.T,axis=0)
    correct=predicted==target;rev_acc=float(correct[rev_keys].mean());ret_acc=float(correct[unchanged].mean());overall=float(correct.mean())
    if method in ('additive_fast_weight','delta_rule'):state_bytes=M.nbytes
    elif method=='diagonal_preconditioned_delta':state_bytes=M.nbytes+pdiag.nbytes
    elif method=='full_covariance_preconditioned_delta':state_bytes=M.nbytes+pinv.nbytes
    else:state_bytes=exact.nbytes
    return {'overall_accuracy':overall,'revision_accuracy':rev_acc,'unchanged_retention_accuracy':ret_acc,'state_bytes':int(state_bytes),'update_seconds':elapsed,'update_microseconds':elapsed*1e6/len(events),'event_count':len(events)}

def mean_sd(xs):return statistics.mean(xs),statistics.stdev(xs)

def aggregate(rows,cfg):
    methods=cfg['methods'];profiles=cfg['correlation_levels'];summary={};paired={};metrics=('overall_accuracy','revision_accuracy','unchanged_retention_accuracy','state_bytes','update_microseconds')
    for rho in profiles:
        summary[str(rho)]={};paired[str(rho)]={}
        for method in methods:
            part=[r for r in rows if r['correlation']==rho and r['method']==method];summary[str(rho)][method]={}
            for metric in metrics:
                m,sd=mean_sd([r[metric] for r in part]);summary[str(rho)][method][metric+'_mean']=m;summary[str(rho)][method][metric+'_sd']=sd
        base={r['seed']:r for r in rows if r['correlation']==rho and r['method']=='delta_rule'}
        for method in ('diagonal_preconditioned_delta','full_covariance_preconditioned_delta','additive_fast_weight'):
            candidate={r['seed']:r for r in rows if r['correlation']==rho and r['method']==method}
            retention=[candidate[s]['unchanged_retention_accuracy']-base[s]['unchanged_retention_accuracy'] for s in base]
            revision=[candidate[s]['revision_accuracy']-base[s]['revision_accuracy'] for s in base]
            paired[str(rho)][method+'_minus_delta']={'retention_mean':statistics.mean(retention),'retention_sd':statistics.stdev(retention),'retention_per_seed':retention,'retention_wins':sum(x>0 for x in retention),'retention_threshold_wins':sum(x>=cfg['min_retention_gain'] for x in retention),'revision_mean':statistics.mean(revision),'revision_per_seed':revision,'revision_noninferior_seeds':sum(x>=-cfg['revision_noninferiority_margin'] for x in revision)}
    decisions={}
    for method in ('diagonal_preconditioned_delta','full_covariance_preconditioned_delta'):
        passing=[]
        for rho in profiles:
            p=paired[str(rho)][method+'_minus_delta'];passing.append(p['retention_threshold_wins']>=4 and p['revision_noninferior_seeds']>=4)
        decisions[method]={'profiles_passed':sum(passing),'profile_pass':passing,'overall_pass':sum(passing)>=2}
    rule=cfg.get('replication_rule')
    if rule:
        method=rule['candidate'];profile_results=[]
        for rho in profiles:
            p=paired[str(rho)][method+'_minus_delta']
            wins=sum(x>=rule['minimum_revision_gain'] for x in p['revision_per_seed'])
            retained=sum(x>=-rule['retention_noninferiority_margin'] for x in p['retention_per_seed'])
            profile_results.append({'correlation':rho,'revision_threshold_wins':wins,'retention_noninferior_seeds':retained,'pass':wins>=rule['minimum_seed_wins_per_profile'] and retained>=rule['minimum_seed_wins_per_profile']})
        decisions['fresh_seed_replication']={'profiles_passed':sum(x['pass'] for x in profile_results),'profile_results':profile_results,'overall_pass':sum(x['pass'] for x in profile_results)>=rule['minimum_profiles_pass']}
    return summary,paired,decisions

def render_svg(data,path):
    methods=data['config']['methods'];profiles=data['config']['correlation_levels'];colors=['#929eaa','#527b9e','#df8b48','#4e9b83','#b36c86'];labels=['Additive','Delta','Diagonal','Full cov.','Dictionary'];W,H=1180,620;top,bottom=118,465;panels=[('unchanged_retention_accuracy','Unchanged-key retention'),('revision_accuracy','Revised-key accuracy')];cfg=data['config'];parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="#fbfaf7"/>','<style>text{font-family:Arial,sans-serif;fill:#25313a}.title{font-size:21px;font-weight:bold}.sub{font-size:13px;fill:#58636d}.axis{font-size:10px}.small{font-size:9px}</style>','<text x="590" y="34" text-anchor="middle" class="title">Online key-value memory under correlation, revisions and distractors</text>',f'<text x="590" y="57" text-anchor="middle" class="sub">Five seeds per profile · {cfg["key_count"]} keys · {cfg["revision_count"]} revised · {cfg["post_revision_distractor_updates"]} post-revision distractor writes</text>']
    for panel_idx,(metric,title) in enumerate(panels):
        x0=76+panel_idx*570;parts.append(f'<text x="{x0+242}" y="87" text-anchor="middle" font-size="14" font-weight="bold">{title}</text>')
        for tick in (0,.25,.5,.75,1.):
            yy=bottom-tick*(bottom-top);parts.append(f'<line x1="{x0+30}" y1="{yy:.1f}" x2="{x0+550}" y2="{yy:.1f}" stroke="#e2e0dc"/><text x="{x0+22}" y="{yy+4:.1f}" text-anchor="end" class="axis">{tick:.0%}</text>')
        for pi,rho in enumerate(profiles):
            gx=x0+88+pi*160;parts.append(f'<text x="{gx+35}" y="{bottom+25}" text-anchor="middle" class="axis">key corr. {rho:.2f}</text>')
            for mi,(method,color,label) in enumerate(zip(methods,colors,labels)):
                z=data['summary'][str(rho)][method];m=z[metric+'_mean'];sd=z[metric+'_sd'];x=gx+mi*15;yy=bottom-m*(bottom-top)
                parts.append(f'<rect x="{x}" y="{yy:.1f}" width="12" height="{bottom-yy:.1f}" fill="{color}"/><line x1="{x+6}" y1="{bottom-(m+sd)*(bottom-top):.1f}" x2="{x+6}" y2="{bottom-(m-sd)*(bottom-top):.1f}" stroke="#24313a"/>')
    for i,(color,label) in enumerate(zip(colors,labels)):
        x=300+i*120;parts.append(f'<rect x="{x}" y="530" width="13" height="13" fill="{color}"/><text x="{x+19}" y="541" class="axis">{label}</text>')
    parts+=['<text x="590" y="584" text-anchor="middle" class="small">Bars show mean ± seed SD. Exact dictionary is an accuracy ceiling with symbolic IDs, not an equal-memory learned model.</text>','</svg>'];path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(parts),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=ROOT/'experiment_configs/m02_fast_weight_interference_v27.json');args=parser.parse_args();args.config=args.config.resolve() if args.config.is_absolute() else (ROOT/args.config).resolve()
    cfg=json.loads(args.config.read_text(encoding='utf-8'));rows=[];start=time.perf_counter()
    for rho in cfg['correlation_levels']:
        for seed in cfg['seeds']:
            rng,keys,mean_cos=make_keys(seed+int(rho*1000),rho,cfg['key_count'],cfg['key_dim']);events,target,rev_keys,unchanged=make_stream(rng,cfg)
            for method in cfg['methods']:
                result=run_method(method,keys,events,target,rev_keys,unchanged,cfg);rows.append({'seed':seed,'correlation':rho,'mean_pairwise_key_cosine':mean_cos,'revision_key_ids':rev_keys.tolist(),'method':method,**result})
            print(json.dumps({'seed':seed,'correlation':rho,'mean_key_cosine':mean_cos,'methods':{r['method']:{'retention':r['unchanged_retention_accuracy'],'revision':r['revision_accuracy'],'update_us':r['update_microseconds']} for r in rows if r['seed']==seed and r['correlation']==rho}}),flush=True)
            gc.collect()
    summary,paired,decisions=aggregate(rows,cfg);stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':__import__('os').cpu_count(),'ram_bytes':psutil.virtual_memory().total,'device':'cpu','elapsed_seconds':time.perf_counter()-start},'rows':rows,'summary':summary,'paired':paired,'decisions':decisions,'limitations':['Keys are supplied directly; there is no learned key encoder or language parser.','Keys are synthetic normalized vectors with a controlled common component.','The exact dictionary upper bound receives symbolic key IDs and is not equal-memory.','This is an online memory-update experiment, not language modeling.','Only five seeds per correlation level; no optimization or training of the update rules is performed.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8');plot=ROOT/f"results/plots/{cfg['experiment_id']}_{stamp}.svg";render_svg(out,plot)
    lines=[f"# {cfg['experiment_id']} — online memory interference",'',f"Date {stamp}; Milestone 2/6. Five seeds `{cfg['seeds']}` at key correlation levels `{cfg['correlation_levels']}`. {cfg['key_count']} normalized keys, dimension {cfg['key_dim']}, value dimension {cfg['key_count']+cfg['revision_count']}. Initialize all keys, apply {cfg['stable_distractor_updates']} stable updates, revise {cfg['revision_count']} randomly selected keys through {cfg['revision_updates']} mixed writes, then apply {cfg['post_revision_distractor_updates']} unrelated-key updates before recall.",'','## Hypothesis and rules','',"Hypothesis: delta-rule correction reduces overwrite compared with additive fast weights, but writes along the current key can still disturb correlated old keys. A covariance-preconditioned write direction should reduce that interference while preserving the current-key correction.",'',f"Methods share the same key/value stream and the same {cfg['key_count']+cfg['revision_count']}×{cfg['key_dim']} fast-weight matrix: additive M←M+βvkᵀ; delta e=v−Mk, M←M+βekᵀ; diagonal preconditioned direction u=D⁻¹k/(kᵀD⁻¹k); full covariance direction u=C⁻¹k/(kᵀC⁻¹k); both covariance rules write M←M+βeuᵀ and update their inverse covariance with Sherman–Morrison. β={cfg['write_strength']} and covariance ridge={cfg['covariance_ridge']}. Exact dictionary is an upper-bound control with a {cfg['key_count']}-byte ID-to-value table, not an equal-memory model.",'','## Results','','Mean ± sample SD over five seeds. Report revision accuracy and unchanged-key retention separately.','']
    for rho in cfg['correlation_levels']:
        lines += [f"### Key correlation {rho:.2f}",'','| Method | Overall | Revised keys | Unchanged retention | State bytes | Update μs/event |','|---|---:|---:|---:|---:|---:|']
        for method in cfg['methods']:
            z=summary[str(rho)][method];lines.append(f"| {method} | {z['overall_accuracy_mean']:.3f} ± {z['overall_accuracy_sd']:.3f} | {z['revision_accuracy_mean']:.3f} ± {z['revision_accuracy_sd']:.3f} | {z['unchanged_retention_accuracy_mean']:.3f} ± {z['unchanged_retention_accuracy_sd']:.3f} | {z['state_bytes_mean']:.0f} | {z['update_microseconds_mean']:.2f} ± {z['update_microseconds_sd']:.2f} |")
        for method in ('diagonal_preconditioned_delta','full_covariance_preconditioned_delta'):
            p=paired[str(rho)][method+'_minus_delta'];lines.append(f"\n- {method} vs delta unchanged-retention gain: {p['retention_mean']:+.3f} ± {p['retention_sd']:.3f}; ≥{cfg['min_retention_gain']:.0%} gain {p['retention_threshold_wins']}/5 seeds; revision noninferior within {cfg['revision_noninferiority_margin']:.0%} on {p['revision_noninferior_seeds']}/5.")
        lines.append('')
    verdict='; '.join(f"{method}: {decisions[method]['profiles_passed']}/3 profiles pass" for method in ('diagonal_preconditioned_delta','full_covariance_preconditioned_delta'))
    capacity_note=(f"This configuration has {cfg['key_count']} arbitrary keys in {cfg['key_dim']} input dimensions. This is an undercomplete regime for a compact linear fast-weight readout, so recall failures may conflate interference and representation capacity; treat it as a stress pilot." if cfg['key_count'] > cfg['key_dim'] else f"This uses {cfg['key_count']} keys in {cfg['key_dim']} dimensions, a rank-feasible screening regime. It does not establish performance on learned or language-derived keys.")
    lines += [f"![Retention and revision accuracy across key-overlap regimes](../../{plot.relative_to(ROOT).as_posix()})",'','## Capacity interpretation','',capacity_note,'','## Efficiency and environment','',f"The matrix state is {cfg['key_count']+cfg['revision_count']}×{cfg['key_dim']} FP32 = {(cfg['key_count']+cfg['revision_count'])*cfg['key_dim']*4:,} B. Diagonal covariance adds {cfg['key_dim']*4} B; full covariance adds {cfg['key_dim']**2*4:,} B. Update time is measured on the same CPU event stream; exact dictionary time measures lookup-table assignments.",f"Total runtime {out['environment']['elapsed_seconds']:.2f}s; CPU {out['environment']['cpu']}, {out['environment']['logical_cpus']} logical CPUs, {out['environment']['ram_bytes']/2**30:.1f} GiB RAM; Python {sys.version.split()[0]}, NumPy {np.__version__}.",'','## Decision','',f"Predeclared result: {verdict}. Keep a preconditioned rule only if it gains ≥5 pp in unchanged-key retention on 4/5 seeds across at least 2/3 profiles, without >2 pp revision loss. The exact dictionary is a symbolic upper bound. If a method passes, replicate on fresh seeds and then expose the primitive to a byte-sequence prediction task; otherwise reject the added covariance state.",'',f"- Config: `{args.config.relative_to(ROOT).as_posix()}`",f"- Runner: `scripts/run_m02_fast_weight_interference_v27.py`",f"- Raw: `{raw.relative_to(ROOT).as_posix()}`",f"- Plot: `{plot.relative_to(ROOT).as_posix()}`",'']
    if cfg.get('replication_rule'):
        r=cfg['replication_rule'];decision=decisions['fresh_seed_replication'];confirm_note=f"Confirm full-covariance delta only if it gains at least {r['minimum_revision_gain']:.0%} revised-key accuracy on {r['minimum_seed_wins_per_profile']}/{len(cfg['seeds'])} fresh seeds in at least {r['minimum_profiles_pass']}/{len(cfg['correlation_levels'])} correlation profiles, while unchanged-key retention is no worse than −{r['retention_noninferiority_margin']:.0%} on that many seeds. Result: {decision['profiles_passed']}/{len(cfg['correlation_levels'])} profiles passed; overall pass={decision['overall_pass']}. This secondary criterion tests the exploratory revision-accuracy signal; the original retention-gain criterion remains reported separately."
        lines += ['','## Fresh-seed confirmation rule','',confirm_note]
    report=ROOT/f"experiments/milestone_02/{cfg['experiment_id']}_{stamp}.md";report.parent.mkdir(parents=True,exist_ok=True);report.write_text('\n'.join(lines),encoding='utf-8');lb=ROOT/f"results/leaderboard/{cfg['experiment_id'].lower().replace('-','_')}.csv";lb.parent.mkdir(parents=True,exist_ok=True)
    with lb.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['correlation','method','seeds','overall_mean','overall_sd','revision_mean','revision_sd','unchanged_retention_mean','unchanged_retention_sd','state_bytes_mean','update_microseconds_mean','update_microseconds_sd'])
        for rho in cfg['correlation_levels']:
            for method in cfg['methods']:
                z=summary[str(rho)][method];w.writerow([rho,method,len(cfg['seeds']),z['overall_accuracy_mean'],z['overall_accuracy_sd'],z['revision_accuracy_mean'],z['revision_accuracy_sd'],z['unchanged_retention_accuracy_mean'],z['unchanged_retention_accuracy_sd'],z['state_bytes_mean'],z['update_microseconds_mean'],z['update_microseconds_sd']])
    print(json.dumps({'raw':str(raw),'report':str(report),'plot':str(plot),'leaderboard':str(lb),'decisions':decisions},indent=2))

if __name__=='__main__':main()
