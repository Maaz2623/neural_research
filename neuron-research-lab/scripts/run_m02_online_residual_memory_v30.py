"""Prequential test-time residual-memory adaptation for a byte GRU."""
from __future__ import annotations
import argparse, csv, json, platform, statistics, subprocess, sys, time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import numpy as np
import psutil
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import run_m02_fast_weight_residual_memory_v29 as common


def new_state(hidden_size):
    return {'memory':np.zeros((256,hidden_size),dtype=np.float32),'diagonal_inv':np.ones(hidden_size,dtype=np.float32),'covariance_inv':np.eye(hidden_size,dtype=np.float32)}


def update(method,state,key,residual):
    memory=state['memory']
    if method.startswith('additive_'):
        memory+=np.outer(residual,key)
        return
    error=residual-memory@key
    if method.startswith('delta_'):
        direction=key
    elif method.startswith('diagonal_'):
        p=state['diagonal_inv'];pk=p*key;denom=max(float(key@pk),1e-12);direction=pk/denom
        state['diagonal_inv']=p/(1.+p*key*key)
    elif method.startswith('full_covariance_'):
        p=state['covariance_inv'];pk=p@key;denom=max(float(key@pk),1e-12);direction=pk/denom
        state['covariance_inv']=p-np.outer(pk,pk)/(1.+float(key@pk))
    else:raise ValueError(method)
    memory+=np.outer(error,direction)


def fit_initial(method,keys,residuals):
    state=new_state(keys.shape[1]);start=time.perf_counter()
    for key,residual in zip(keys,residuals):update(method,state,key,residual)
    elapsed=time.perf_counter()-start
    state_bytes=state['memory'].nbytes
    if method.startswith('diagonal_'):state_bytes+=state['diagonal_inv'].nbytes
    if method.startswith('full_covariance_'):state_bytes+=state['covariance_inv'].nbytes
    return state,state_bytes,elapsed


def prequential_trace(method,initial_state,keys,probabilities,targets):
    state=deepcopy(initial_state);traces=np.empty((len(targets),256),dtype=np.float32);start=time.perf_counter()
    for i,(key,prob,target) in enumerate(zip(keys,probabilities,targets)):
        raw=state['memory']@key;scale=max(float(raw.std()),1e-5);traces[i]=(raw-raw.mean())/scale
        residual=-prob.copy();residual[int(target)]+=1.0
        update(method,state,key,residual)
    return traces,time.perf_counter()-start


def state_trace(method,state,keys):
    return common.standardize_memory_logits(state['memory'],keys)


def run_seed(raw,cfg,seed):
    n=len(raw);train_end=int(n*cfg['gru_train_fraction']);memory_start=int(n*cfg['memory_fit_start_fraction']);memory_end=int(n*cfg['memory_fit_end_fraction']);cal_end=int(n*cfg['calibration_fraction_end'])
    train=torch.tensor(list(raw[:train_end]),dtype=torch.long);process=psutil.Process();rss0=process.memory_info().rss
    model,train_seconds,peak=common.fit_gru(train,cfg,seed)
    write_positions=np.arange(max(cfg['context_length']-1,memory_start),memory_end-1,cfg['memory_update_stride'],dtype=np.int64)
    cal_targets=np.arange(memory_end,cal_end,cfg['evaluation_stride'],dtype=np.int64);test_targets=np.arange(cal_end,n,cfg['evaluation_stride'],dtype=np.int64)
    t0=time.perf_counter()
    write_hidden=common.collect_hidden(model,raw,write_positions,cfg['context_length'],cfg['feature_batch_size'])
    cal_hidden=common.collect_hidden(model,raw,cal_targets-1,cfg['context_length'],cfg['feature_batch_size'])
    test_hidden=common.collect_hidden(model,raw,test_targets-1,cfg['context_length'],cfg['feature_batch_size'])
    hidden_seconds=time.perf_counter()-t0
    write_keys=common.normalize_keys(write_hidden);cal_keys=common.normalize_keys(cal_hidden);test_keys=common.normalize_keys(test_hidden)
    write_ids=np.frombuffer(raw,dtype=np.uint8)[write_positions+1].astype(np.int64)
    cal_y=np.frombuffer(raw,dtype=np.uint8)[cal_targets].astype(np.int64);test_y=np.frombuffer(raw,dtype=np.uint8)[test_targets].astype(np.int64)
    write_base=common.model_logits(model,write_hidden,cfg['inference_chunk_size']);cal_base=common.model_logits(model,cal_hidden,cfg['inference_chunk_size']);test_base=common.model_logits(model,test_hidden,cfg['inference_chunk_size'])
    def probabilities(logits):
        z=logits-logits.max(axis=1,keepdims=True);p=np.exp(z);return p/p.sum(axis=1,keepdims=True)
    write_prob=probabilities(write_base);cal_prob=probabilities(cal_base);test_prob=probabilities(test_base)
    write_oh=np.zeros_like(write_prob);write_oh[np.arange(len(write_ids)),write_ids]=1.;write_residual=write_oh-write_prob
    cal_base_nll,_=common.score_logits(cal_base,cal_y);test_base_nll,test_base_acc=common.score_logits(test_base,test_y)
    row={'seed':seed,'gru_train_bytes':train_end,'memory_fit_bytes':memory_end-memory_start,'memory_fit_writes':len(write_ids),'calibration_targets':len(cal_y),'test_targets':len(test_y),'gru_parameters':common.parameter_count(model),'gru_training_seconds':train_seconds,'hidden_extraction_seconds':hidden_seconds,'peak_rss_bytes':max(peak,process.memory_info().rss),'gru_only':{'calibration_nll':cal_base_nll,'test_nll':test_base_nll,'test_accuracy':test_base_acc},'methods':{}}
    for method in cfg['methods']:
        state,state_bytes,fit_seconds=fit_initial(method,write_keys,write_residual)
        # Calibration and test each start from identical memory-fit state.
        cal_static=state_trace(method,state,cal_keys);test_static=state_trace(method,state,test_keys)
        cal_static_nll,alpha_static,_=common.fit_alpha(cal_base,cal_static,cal_y,cfg['alpha_grid'])
        test_static_nll,test_static_acc=common.score_logits(test_base+alpha_static*test_static,test_y)
        cal_online,cal_update_s=prequential_trace(method,state,cal_keys,cal_prob,cal_y)
        cal_online_nll,alpha_online,_=common.fit_alpha(cal_base,cal_online,cal_y,cfg['alpha_grid'])
        online_start=time.perf_counter()
        test_online,test_update_s=prequential_trace(method,state,test_keys,test_prob,test_y)
        test_online_nll,test_online_acc=common.score_logits(test_base+alpha_online*test_online,test_y)
        quartiles=[]
        for idx in np.array_split(np.arange(len(test_y)),4):
            qnll,qacc=common.score_logits(test_base[idx]+alpha_online*test_online[idx],test_y[idx]);quartiles.append({'nll':qnll,'accuracy':qacc})
        row['methods'][method]={'state_bytes':state_bytes,'initial_fit_seconds':fit_seconds,'static':{'calibration_nll':cal_static_nll,'alpha':alpha_static,'test_nll':test_static_nll,'test_accuracy':test_static_acc},'online':{'calibration_nll':cal_online_nll,'alpha':alpha_online,'test_nll':test_online_nll,'test_accuracy':test_online_acc,'quartiles':quartiles,'calibration_update_seconds':cal_update_s,'test_update_seconds':test_update_s,'test_microseconds_per_update':test_update_s*1e6/max(1,len(test_y))}}
        row['methods'][method]['online']['wall_seconds_including_scoring']=time.perf_counter()-online_start
    return row,model


def summarize(rows,cfg):
    routes=['gru_only']+[f'{m}_{mode}' for m in cfg['methods'] for mode in ('static','online')];summary={};paired={}
    for route in routes:
        if route=='gru_only':vals=[r['gru_only']['test_nll'] for r in rows];acc=[r['gru_only']['test_accuracy'] for r in rows]
        else:
            method,mode=route.rsplit('_',1);vals=[r['methods'][method][mode]['test_nll'] for r in rows];acc=[r['methods'][method][mode]['test_accuracy'] for r in rows]
        summary[route]={'test_nll_mean':statistics.mean(vals),'test_nll_sd':statistics.stdev(vals),'test_accuracy_mean':statistics.mean(acc),'test_accuracy_sd':statistics.stdev(acc)}
        if route!='gru_only':
            diffs=[r['methods'][method][mode]['test_nll']-r['gru_only']['test_nll'] for r in rows]
            paired[route+'_minus_gru']={'nll_difference_mean':statistics.mean(diffs),'nll_difference_sd':statistics.stdev(diffs),'per_seed':diffs,'wins':sum(x<0 for x in diffs)}
    for method in cfg['methods']:
        diffs=[r['methods'][method]['online']['test_nll']-r['methods'][method]['static']['test_nll'] for r in rows]
        paired[method+'_online_minus_static']={'nll_difference_mean':statistics.mean(diffs),'nll_difference_sd':statistics.stdev(diffs),'per_seed':diffs,'wins':sum(x<0 for x in diffs)}
    return summary,paired


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,default=ROOT/'experiment_configs/m02_online_residual_memory_v30.json');args=ap.parse_args();config_path=args.config.resolve() if args.config.is_absolute() else (ROOT/args.config).resolve();cfg=json.loads(config_path.read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);dataset=ROOT/cfg['dataset'];raw_bytes=dataset.read_bytes();start=time.perf_counter();stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');rows=[]
    checkpoint_dir=ROOT/'checkpoints'/cfg['experiment_id']/stamp;checkpoint_dir.mkdir(parents=True,exist_ok=True)
    for seed in cfg['seeds']:
        row,model=run_seed(raw_bytes,cfg,seed);torch.save({'model':model.state_dict(),'seed':seed,'config':cfg},checkpoint_dir/f'gru_seed_{seed}.pt');rows.append(row);print(json.dumps(row),flush=True)
    summary,paired=summarize(rows,cfg)
    out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'dataset':{'path':dataset.relative_to(ROOT).as_posix(),'bytes':len(raw_bytes),'split':'chronological 70/10/10/10; calibration and test memory reset to the post-fit state'},'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':__import__('os').cpu_count(),'ram_bytes':psutil.virtual_memory().total,'device':'cpu','elapsed_seconds':time.perf_counter()-start},'rows':rows,'summary':summary,'paired':paired,'limitations':['Prequential updates use the observed true next byte after scoring; this measures online adaptation, not free-running generation.', 'Only sampled positions receive writes; bytes between evaluation positions are not inserted.', 'The GRU is frozen, the dataset is one small literary corpus, and only five seeds are used.', 'The full-covariance update is established IA-DeltaNet, not a new algorithm.']}
    raw_path=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw_path.parent.mkdir(parents=True,exist_ok=True);raw_path.write_text(json.dumps(out,indent=2),encoding='utf-8')
    report=ROOT/f"experiments/milestone_03/{cfg['experiment_id']}_{stamp}.md";report.parent.mkdir(parents=True,exist_ok=True)
    lines=[f"# {cfg['experiment_id']} — prequential residual-memory adaptation",'',f"Five seeds `{cfg['seeds']}` on Tiny Shakespeare. GRU trains on first 70%; memory is initialized with out-of-sample residuals from 70–80%; scalar calibration runs prequentially on 80–90%; final 10% is test. On each sampled context, score first, then reveal the actual next byte and update the fixed-size fast state. Calibration and test begin from identical post-fit memory; test never inherits calibration labels.",'','## Results','','Mean ± sample SD across seeds. Test NLL includes sequential online writes at the specified stride.','', '| Route | Test NLL | Test accuracy |', '|---|---:|---:|']
    for route,z in summary.items():lines.append(f"| {route} | {z['test_nll_mean']:.4f} ± {z['test_nll_sd']:.4f} | {z['test_accuracy_mean']:.3f} ± {z['test_accuracy_sd']:.3f} |")
    lines+=['','## Paired effects','']
    for route,p in paired.items():lines.append(f"- {route}: {p['nll_difference_mean']:+.5f} ± {p['nll_difference_sd']:.5f} nats/byte; {p['wins']}/5 seeds improve; per-seed `{[round(v,5) for v in p['per_seed']]}`.")
    lines+=['','## Interpretation and costs','',f"Predeclared primary candidate: {cfg['primary_method']} online. It must improve final NLL by at least {cfg['minimum_nll_gain']:.3f} nats/byte on at least {cfg['minimum_seed_wins']}/5 seeds without mean accuracy loss above {cfg['maximum_accuracy_loss']:.3f}. The method is existing IA-DeltaNet; only its prequential byte-LM integration is being tested.",'','Memory-update costs and per-quartile test results are in the raw JSON. Test-time updates consume the true next byte after each scored position, so the experiment supports claims about continual adaptation only, not generated-text quality.',f"Total runtime {out['environment']['elapsed_seconds']:.2f}s; CPU {out['environment']['cpu']}, {out['environment']['logical_cpus']} logical CPUs, {out['environment']['ram_bytes']/2**30:.1f} GiB RAM; Python {platform.python_version()}, PyTorch {torch.__version__}, NumPy {np.__version__}.",'',f"- Config: `{config_path.relative_to(ROOT).as_posix()}`",f"- Checkpoints: `{checkpoint_dir.relative_to(ROOT).as_posix()}`",f"- Raw: `{raw_path.relative_to(ROOT).as_posix()}`"]
    report.write_text('\n'.join(lines),encoding='utf-8');leaderboard=ROOT/f"results/leaderboard/{cfg['experiment_id'].lower().replace('-','_')}.csv"
    with leaderboard.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['route','seeds','test_nll_mean','test_nll_sd','test_accuracy_mean','test_accuracy_sd'])
        for route,z in summary.items():w.writerow([route,len(rows),z['test_nll_mean'],z['test_nll_sd'],z['test_accuracy_mean'],z['test_accuracy_sd']])
    print(json.dumps({'raw':str(raw_path),'report':str(report),'leaderboard':str(leaderboard),'summary':summary,'paired':paired},indent=2))
    subprocess.run([sys.executable,str(ROOT/'scripts/render_m02_online_residual_memory_v30.py'),'--raw',str(raw_path)],check=True)

if __name__=='__main__':main()
