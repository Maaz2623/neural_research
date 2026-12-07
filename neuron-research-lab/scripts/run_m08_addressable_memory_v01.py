"""Matched offline-learning comparison: GRU state vs addressable recurrent slots."""
from __future__ import annotations
import argparse, csv, importlib.util, json, platform, random, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from architectures.experimental.addressable_gru_memory_v01 import AddressableGRUMemory

spec=importlib.util.spec_from_file_location('probe_v02',ROOT/'scripts/run_m08_recurrent_probe_v02.py')
bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)

def logits_for(model,system,events,parts):
    if system=='gru':
        hidden=model.encode(events)
        mem=None
    else:
        mem=model(events)
        hidden=None
    losses=[];correct=total=0
    for i,labels in enumerate(parts):
        pos,keys,targets=labels[-1]
        if system=='gru':
            pred=model.answer(hidden[i,pos].expand(len(keys),-1),keys)
        else:
            pred=model.answer(mem[i:i+1],keys[None])[0]
        losses.append(nn.functional.cross_entropy(pred,targets))
        correct+=int((pred.argmax(-1)==targets).sum());total+=len(targets)
    return torch.stack(losses).mean(),correct,total

def evaluate(model,system,data,validation_queries=None):
    model.eval();correct=total=0; t0=time.perf_counter()
    with torch.no_grad():
        for start in range(0,len(data),4):
            rows=data[start:start+4];events=torch.stack([r[0] for r in rows]);parts=[r[1] for r in rows]
            for p in parts:
                if validation_queries is not None:
                    pos,q,y=p[-1];p[-1]=(pos,q[:validation_queries],y[:validation_queries])
            _,c,n=logits_for(model,system,events,parts);correct+=c;total+=n
    return correct/max(total,1),time.perf_counter()-t0

def fit(cfg,seed,system,train,valid):
    torch.manual_seed(seed+77000);np.random.seed(seed+77000);random.seed(seed+77000)
    if system=='gru':
        model=bench.QueryGRU({'contexts':cfg['contexts'],'subjects':cfg['subjects'],'relations':cfg['relations'],
                              'values':cfg['values'],'embedding_size':cfg['embedding_size'],'hidden_size':cfg['gru_hidden_size']})
    else:
        model=AddressableGRUMemory(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],
                                  cfg['embedding_size'],cfg['addressable_slot_size'])
    params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    order_rng=random.Random(seed+99000);best=-1;best_state=None;history=[];start=time.perf_counter()
    for epoch in range(cfg['epochs']):
        model.train();indices=list(range(len(train)));order_rng.shuffle(indices);losses=[]
        for j in range(0,len(indices),cfg['batch_size']):
            rows=[train[k] for k in indices[j:j+cfg['batch_size']]]
            events=torch.stack([r[0] for r in rows]);parts=[r[1] for r in rows]
            opt.zero_grad(set_to_none=True)
            loss,_,_=logits_for(model,system,events,parts)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        val,_=evaluate(model,system,valid,cfg['validation_queries_per_episode'])
        history.append({'train_loss':float(np.mean(losses)),'validation_accuracy':val})
        if val>best:
            best=val;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);elapsed=time.perf_counter()-start
    state_bytes=(cfg['gru_hidden_size']*4 if system=='gru' else model.episode_state_bytes())
    return model,{'parameters':params,'training_seconds':elapsed,'state_bytes':state_bytes,'history':history}

def evaluate_test(cfg,models,seed):
    rows=[];reference_seen=set()
    for ep in range(cfg['test_episodes']):
        events,snapshots=bench.generate(cfg,seed+200000,ep);truth=snapshots[cfg['updates_per_episode']]
        rng=random.Random(seed*71000+ep);queries=rng.sample(list(truth),cfg['test_queries_per_episode']);targets=[truth[q] for q in queries]
        event_tensor=torch.tensor(events,dtype=torch.long);q_tensor=torch.tensor(queries,dtype=torch.long);y_tensor=torch.tensor(targets)
        for system,(model,meta) in models.items():
            model.eval();t0=time.perf_counter()
            with torch.no_grad():
                if system=='gru':
                    h=model.encode(event_tensor[None])[0]
                    pred=model.answer(h[-1].expand(len(queries),-1),q_tensor).argmax(-1).tolist()
                else:
                    memory=model(event_tensor[None]);pred=model.answer(memory,q_tensor[None])[0].argmax(-1).tolist()
            sec=time.perf_counter()-t0
            rows.append({'seed':seed,'episode':ep,'system':system,'accuracy':float(np.mean(np.array(pred)==targets)),
                         'inference_seconds':sec,'parameters':meta['parameters'],'state_bytes':meta['state_bytes'],
                         'training_seconds':meta['training_seconds']})
        if ep not in reference_seen:
            controls=bench.memory_eval(cfg,events,queries)
            for system,x in controls.items():
                acc=float(np.mean(np.asarray(x['predictions'])==np.asarray(targets)))
                rows.append({'seed':seed,'episode':ep,'system':system,'accuracy':acc,'inference_seconds':x['seconds'],
                    'parameters':0,'state_bytes':x['state_bytes'],'training_seconds':0})
            reference_seen.add(ep)
    return rows

def mean_sd(xs):return {'mean':float(np.mean(xs)),'sd':float(np.std(xs,ddof=1)),'per_seed':list(map(float,xs))}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='experiment_configs/m08_addressable_memory_v01.json')
    cfg=json.loads((ROOT/parser.parse_args().config).read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['torch_threads'])
    result={'config':cfg,'started_utc':datetime.now(timezone.utc).isoformat(),
      'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','logical_cpus':8},
      'training':[],'episodes':[],'seed_pairs':[]}
    for seed in cfg['seeds']:
        train=bench.make_data({'contexts':cfg['contexts'],'subjects':cfg['subjects'],'relations':cfg['relations'],'values':cfg['values'],
             'train_episodes':cfg['train_episodes'],'validation_episodes':cfg['validation_episodes'],'updates_per_episode':cfg['updates_per_episode'],
             'revision_probability':cfg['revision_probability'],'noise_rates':cfg['noise_rates'],'switch_fraction':cfg['switch_fraction'],
             'probe_fractions':[1.0],'train_queries_per_snapshot':cfg['training_queries_per_episode']},[seed],0,'terminal')
        valid=bench.make_data({'contexts':cfg['contexts'],'subjects':cfg['subjects'],'relations':cfg['relations'],'values':cfg['values'],
             'train_episodes':cfg['train_episodes'],'validation_episodes':cfg['validation_episodes'],'updates_per_episode':cfg['updates_per_episode'],
             'revision_probability':cfg['revision_probability'],'noise_rates':cfg['noise_rates'],'switch_fraction':cfg['switch_fraction'],
             'probe_fractions':[1.0],'train_queries_per_snapshot':cfg['training_queries_per_episode']},[seed],100000,'terminal')
        models={}
        for system in ('gru','addressable'):
            model,meta=fit(cfg,seed,system,train,valid);models[system]=(model,meta)
            result['training'].append({'seed':seed,'system':system,**meta})
        before=len(result['episodes']);result['episodes'].extend(evaluate_test(cfg,models,seed))
        rows=result['episodes'][before:]
        per={s:float(np.mean([x['accuracy'] for x in rows if x['system']==s])) for s in ('gru','addressable')}
        result['seed_pairs'].append({'seed':seed,'addressable_minus_gru':per['addressable']-per['gru'],**per})
    systems=('gru','addressable','last_write','sparse_brn','score_online');summary={}
    for system in systems:
        per=[]
        for seed in cfg['seeds']:
            rr=[x for x in result['episodes'] if x['seed']==seed and x['system']==system]
            per.append(float(np.mean([x['accuracy'] for x in rr])))
        rr=[x for x in result['training'] if x['system']==system]
        summary[system]={**mean_sd(per),'parameters':rr[0]['parameters'] if rr else 0,
            'training_seconds_mean':float(np.mean([x['training_seconds'] for x in rr])) if rr else 0,
            'state_bytes_mean':float(np.mean([x['state_bytes'] for x in result['episodes'] if x['system']==system])),
            'inference_seconds_mean':float(np.mean([x['inference_seconds'] for x in result['episodes'] if x['system']==system]))}
    result['summary']=summary
    result['paired']={}
    for comparator in ('gru','sparse_brn','last_write','score_online'):
        diffs=[]
        for seed in cfg['seeds']:
            a=float(np.mean([x['accuracy'] for x in result['episodes'] if x['seed']==seed and x['system']=='addressable']))
            b=float(np.mean([x['accuracy'] for x in result['episodes'] if x['seed']==seed and x['system']==comparator]))
            diffs.append(a-b)
        result['paired'][f'addressable_minus_{comparator}']=mean_sd(diffs)
    crit=cfg['primary_success_criterion'];primary=cfg.get('primary_comparison_system','gru')
    diffs=result['paired'][f'addressable_minus_{primary}']['per_seed']
    primary_diff=result['paired'][f'addressable_minus_{primary}']
    gru_diff=result['paired']['addressable_minus_gru']
    result['primary_comparison_system']=primary
    result['primary_criterion_met']=bool(primary_diff['mean']>=cfg.get('primary_minimum_paired_gain',0.10) and all(x>0 for x in diffs))
    result['completed_utc']=datetime.now(timezone.utc).isoformat()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');stem=f"{cfg['experiment_id']}_{stamp}"
    raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    order=list(systems);colors=['#577b9b','#2a8b65','#c7763c','#34728b','#765ba1'];bars=[]
    for i,s in enumerate(order):
        x=95+i*140;v=summary[s]['mean'];sd=summary[s]['sd'];y=275-v*225
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="66" height="{v*225:.1f}" fill="{colors[i]}"/><line x1="{x+33}" y1="{y-sd*225:.1f}" x2="{x+33}" y2="{y+sd*225:.1f}" stroke="#222"/><text x="{x-3}" y="{y-7:.1f}" font-size="11">{v:.3f}</text><text x="{x-8}" y="297" font-size="10">{s.replace("_"," ")}</text>')
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="360"><rect width="100%" height="100%" fill="white"/><text x="35" y="27" font-size="18">Learned addressable state vs recurrent and online references</text><line x1="65" y1="275" x2="870" y2="275" stroke="#444"/><line x1="65" y1="271.5" x2="870" y2="271.5" stroke="#a44" stroke-dasharray="5,4"/><text x="755" y="264" font-size="10" fill="#a44">chance 1/64</text>{"".join(bars)}<text x="65" y="337" font-size="11">Exact delayed-query accuracy; 3 paired seeds; error bars = SD across seed means</text></svg>'
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.write_text(svg,encoding='utf-8')
    rows=[]
    for s in order:
        x=summary[s];rows.append(f"| {s} | {x['mean']:.4f} ± {x['sd']:.4f} | {x['parameters']} | {x['training_seconds_mean']:.2f} | {x['state_bytes_mean']:.0f} | {x['inference_seconds_mean']:.6f} |")
    report=f'''# {cfg['experiment_id']}\n\n- **Goal:** {cfg['research_goal']}\n- **Predeclared primary success criterion:** {crit}\n- **Started/completed UTC:** {result['started_utc']} / {result['completed_utc']}\n- **Environment:** `{json.dumps(result['environment'])}`\n- **Protocol:** 3 paired seeds {cfg['seeds']}; identical generated train/validation/test streams; {cfg['train_episodes']} training episodes × {cfg['training_queries_per_episode']} final-state labels/episode; {cfg['epochs']} epochs; AdamW lr {cfg['learning_rate']}; each event has a 144-way relation address and 64-way observed value; test is delayed-only with {cfg['test_episodes']} episodes/seed × {cfg['test_queries_per_episode']} queries. GRU and addressable model use the same optimizer, episode/query budget, and validation checkpoint rule. BRN and last-write are online reference controls; BRN uses the benchmark's 0.275 initial noise-rate prior and is not a matched-gradient baseline.\n\n## Results (mean ± sample SD across three seed means)\n\n| System | Accuracy | Trainable parameters | Training seconds/seed | State bytes | Inference seconds/episode |\n|---|---:|---:|---:|---:|---:|\n{chr(10).join(rows)}\n\nAddressable-minus-GRU paired difference: {gru_diff['mean']:+.4f} ± {gru_diff['sd']:.4f}; per seed `{gru_diff['per_seed']}`.\n\nPrimary comparison (addressable minus {primary}): {primary_diff['mean']:+.4f} ± {primary_diff['sd']:.4f}; per seed `{primary_diff['per_seed']}`. Primary criterion met: **{result['primary_criterion_met']}**.\n\nThe GRU stores one 96-value episode state; the addressable model stores 144 recurrent slots of width 32 (18,432 B float32 state). The model-family comparison is matched on supervised data and optimization schedule, but parameter counts and runtime are measured/reported rather than forced equal. Online memory controls use a different learning rule and are contextual references only. Three seeds are an initial evaluation; if the primary criterion is met, the next action is fresh-seed reproduction, not a broad superiority claim.\n\nRaw results: `{raw.relative_to(ROOT)}`\n'''
    rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report,encoding='utf-8')
    board=ROOT/'results/leaderboard/language_bridge_addressable.csv'
    with board.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['experiment','system','accuracy_mean','accuracy_sd','parameters','training_seconds_per_seed','state_bytes','inference_seconds_per_episode'])
        records=[]
        for raw_path in sorted((ROOT/'results/raw').glob('M08-ADDRESSABLE-MEMORY-*_*.json')):
            record=json.loads(raw_path.read_text(encoding='utf-8'))
            for system,x in record['summary'].items():
                records.append([record['config']['experiment_id'],system,x['mean'],x['sd'],x['parameters'],x['training_seconds_mean'],x['state_bytes_mean'],x['inference_seconds_mean']])
        w.writerows(records)
    print(json.dumps({'report':str(rep.relative_to(ROOT)),'raw':str(raw.relative_to(ROOT)),'graph':str(graph.relative_to(ROOT)),
        'leaderboard':str(board.relative_to(ROOT)),'primary_criterion_met':result['primary_criterion_met'],'summary':summary,'paired':result['paired']},indent=2))

if __name__=='__main__':main()
