"""Controlled continual-relational benchmark for EDRN v0.2 and neural baselines."""
import json,os,platform,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch,psutil
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import EventDrivenRelationalNeuronV02,LastWriteRelationalMemory
from architectures.experimental.rsn_v01 import RSNv01
from architectures.experimental.temporal_baselines import StreamRNN,count_parameters
from datasets.synthetic.relational_stream import make_episode,make_episode_delayed,encode_episode

GROUPS={0:'initial',1:'redundant',2:'revision',3:'noise',4:'final'}
def build_arrays(seed,n,c,max_length):
    dim=2+c['contexts']+c['subjects']+c['relations']+c['values'];xs=np.zeros((n,max_length,dim),np.float32);ys=np.full((n,max_length),-100,np.int64);gs=np.full((n,max_length),-1,np.int64);events_list=[]
    for i in range(n):
        generator=make_episode_delayed if c.get('stream_protocol')=='delayed_queries_v2' else make_episode
        ev=generator(seed+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],(c['redundant_probability'],c['revision_probability'],c['single_noise_probability']))
        x,y,g=encode_episode(ev,c['contexts'],c['subjects'],c['relations'],c['values'],max_length)
        xs[i]=x;ys[i]=y;gs[i]=g;events_list.append(ev)
    return xs,ys,gs,events_list

def neural_eval(model,x,y,g,batch_size,peak_process):
    model.eval(); correct={k:0 for k in GROUPS.values()};total={k:0 for k in GROUPS.values()};all_correct=all_total=0;t=time.perf_counter()
    with torch.inference_mode():
        for start in range(0,len(x),batch_size):
            xb=torch.from_numpy(x[start:start+batch_size]); logits=model(xb);pred=logits.argmax(-1).numpy();yb=y[start:start+batch_size];gb=g[start:start+batch_size]
            mask=yb!=-100;all_correct+=int((pred[mask]==yb[mask]).sum());all_total+=int(mask.sum())
            for gid,name in GROUPS.items():
                m=(gb==gid);correct[name]+=int((pred[m]==yb[m]).sum());total[name]+=int(m.sum())
            peak_process[0]=max(peak_process[0],psutil.Process().memory_info().rss)
    elapsed=time.perf_counter()-t
    return {'accuracy':all_correct/max(1,all_total),'accuracy_by_query_type':{k:correct[k]/max(1,total[k]) for k in correct},'query_counts':total,'inference_seconds':elapsed,'queries_per_second':all_total/max(elapsed,1e-12)}

def train_neural(name,model,x,y,c,seed,run_tag):
    torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed);opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=0.01)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=c['batch_size'],shuffle=True,generator=rng)
    proc=psutil.Process();peak=proc.memory_info().rss;t=time.perf_counter();model.train();lastloss=0.0
    for _ in range(c['epochs']):
        for bi,(xb,yb) in enumerate(loader):
            opt.zero_grad(set_to_none=True);logits=model(xb);loss=nn.functional.cross_entropy(logits.reshape(-1,c['values']),yb.reshape(-1),ignore_index=-100)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();lastloss=float(loss.detach())
            if bi%8==0:peak=max(peak,proc.memory_info().rss)
    train=time.perf_counter()-t;ckdir=ROOT/'checkpoints'/c['experiment_id']/run_tag;ckdir.mkdir(parents=True,exist_ok=True);ck=ckdir/f'{name}_seed_{seed}.pt'
    torch.save({'state_dict':model.state_dict(),'config':c,'architecture':name,'seed':seed,'torch_version':torch.__version__},ck)
    return train,peak,count_parameters(model),lastloss,str(ck.relative_to(ROOT))

def eval_memory(name,episodes,c):
    correct={k:0 for k in GROUPS.values()};total={k:0 for k in GROUPS.values()};writes=[];state_bytes=[];obs_count=[];t=time.perf_counter()
    for evs in episodes:
        mem=EventDrivenRelationalNeuronV02() if name=='edrn_v02' else LastWriteRelationalMemory();
        for i,e in enumerate(evs):
            if e['kind']=='observe':mem.observe(e) if name=='last_write' else mem.step(e,i)
            else:
                pred=mem.query(e) if name=='last_write' else mem.step(e,i)
                group=e['group'];correct[group]+=int(pred==e['value']);total[group]+=1
        writes.append(mem.writes);state_bytes.append(mem.state_bytes_estimate());obs_count.append(sum(e['kind']=='observe' for e in evs))
    elapsed=time.perf_counter()-t;allcor=sum(correct.values());alln=sum(total.values())
    return {'accuracy':allcor/max(1,alln),'accuracy_by_query_type':{k:correct[k]/max(1,total[k]) for k in correct},'query_counts':total,'inference_seconds':elapsed,'queries_per_second':alln/max(elapsed,1e-12),'train_seconds':0.0,'parameters':0,'mean_state_bytes_estimate':float(np.mean(state_bytes)),'mean_relation_writes':float(np.mean(writes)),'mean_observations':float(np.mean(obs_count)),'mean_write_fraction':float(np.mean(np.asarray(writes)/np.maximum(1,np.asarray(obs_count)))),'peak_rss_bytes_sampled':psutil.Process().memory_info().rss}

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_event_driven_relational_v02.json');args=ap.parse_args();c=json.loads((ROOT/args.config).read_text(encoding='utf-8'))
    torch.set_num_threads(min(4,os.cpu_count() or 1));start=datetime.now(timezone.utc).isoformat();run_tag=datetime.now().strftime('%Y%m%d_%H%M%S')
    max_length=3*c['contexts']*c['subjects']*c['relations']+3*c['updates_per_episode']
    neural_rows=[];memory_runs={'edrn_v02':[],'last_write':[]};environment={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','logical_cpus':os.cpu_count(),'threads':torch.get_num_threads()}
    input_dim=2+c['contexts']+c['subjects']+c['relations']+c['values'];seeds=c['seeds']
    for seed in seeds:
        xtr,ytr,_,_=build_arrays(seed*1000000,c['train_episodes'],c,max_length)
        xte,yte,gte,test_events=build_arrays(seed*1000000+500000,c['test_episodes'],c,max_length)
        for name in ['rnn','gru','rsn_v0_1']:
            torch.manual_seed(seed);hidden=c['hidden_sizes'][name]
            if name=='rsn_v0_1':model=RSNv01(input_dim,hidden,c['values'],c['rsn_concepts'])
            else:model=StreamRNN(input_dim,hidden,c['values'],cell=name)
            train,peak,params,lastloss,checkpoint=train_neural(name,model,xtr,ytr,c,seed,run_tag);mpeak=[peak]
            metrics=neural_eval(model,xte,yte,gte,c['batch_size'],mpeak)
            neural_rows.append({'architecture':name,'seed':seed,'hidden_size':hidden,'parameters':params,'train_seconds':train,'peak_rss_bytes_sampled':mpeak[0],'final_batch_loss':lastloss,'checkpoint':checkpoint,**metrics})
            del model
        for name in ['edrn_v02','last_write']:
            metrics=eval_memory(name,test_events,c)
            memory_runs[name].append({'architecture':name,'seed':seed,**metrics})
        del xtr,ytr,xte,yte,gte,test_events
    summary=[]
    for name in ['rnn','gru','rsn_v0_1','edrn_v02','last_write']:
        rr=[r for r in neural_rows if r['architecture']==name] if name in ['rnn','gru','rsn_v0_1'] else memory_runs[name]
        metrics=['accuracy','inference_seconds','queries_per_second']+(['train_seconds','parameters','peak_rss_bytes_sampled','final_batch_loss'] if name in ['rnn','gru','rsn_v0_1'] else ['mean_state_bytes_estimate','mean_relation_writes','mean_observations','mean_write_fraction','peak_rss_bytes_sampled'])
        entry={'architecture':name,'accuracy_by_query_type':{g:float(np.mean([r['accuracy_by_query_type'][g] for r in rr])) for g in GROUPS.values()},'query_counts_per_seed':rr[0]['query_counts']}
        entry.update({m:{'mean':float(np.mean([r[m] for r in rr])),'std':float(np.std([r[m] for r in rr],ddof=1))} for m in metrics});summary.append(entry)
    result={'config':c,'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':environment,'sequence_length_max':max_length,'neural_runs':neural_rows,'memory_runs':memory_runs,'summary':summary}
    stamp=run_tag;raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}","",f"- Start UTC: {start}","- Research question: can event-triggered relational storage retain and revise multiple changing relationships under repeated facts and single-event noise?","- Hypothesis: EDRN v0.2 will retain unchanged relations, commit corroborated revisions, and ignore isolated corrupt observations while making fewer committed state writes than last-write memory.",f"- Configuration: `{json.dumps(c)}`",f"- Environment: `{json.dumps(environment)}`","- Dataset: each independent episode initializes all context×subject×relation slots, then applies redundant facts, duplicated true revisions (including some reversions), or one-off contradictory noise; queries test initial, changed, noisy, redundant and final relations.","- Neural training: AdamW, same episodes/epochs/batches/seeds; weight decay 0.01, gradient clipping 1.0; RSN reimplementation uses 12 learned prototypes. The event memory has no learned weights; online processing time is its adaptation cost.","- Query protocol: `delayed_queries_v2` interleaves four distinct relationship events before querying those relationships, avoiding an immediate answer cue after an update. The initial pilot used immediate queries and was superseded after a leakage review.","","## Mean ± sample SD across three seeds",""]
    for s in summary:
        typ=' '.join(f"{k}={v:.3f}" for k,v in s['accuracy_by_query_type'].items());line=f"- **{s['architecture']}**: overall {s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f}; by query {typ}; inference {s['inference_seconds']['mean']:.3f} ± {s['inference_seconds']['std']:.3f}s."
        if 'train_seconds' in s:line+=f" train {s['train_seconds']['mean']:.2f} ± {s['train_seconds']['std']:.2f}s; params {s['parameters']['mean']:.0f}; sampled RSS {s['peak_rss_bytes_sampled']['mean']:.0f} bytes."
        else:line+=f" committed writes/observations {s['mean_write_fraction']['mean']:.3f}; state size estimate {s['mean_state_bytes_estimate']['mean']:.0f} bytes; params 0; online processing {s['inference_seconds']['mean']:.3f}s."
        lines.append(line)
    lines += ["","- Statistical note: only three seeds; query-type results are paired by seed. This is a synthetic symbolic relational task; the EDRN gate is tailored to the explicitly repeated-revision/isolated-noise protocol.","- Decision: compare event gating with last-write storage and learned temporal baselines. Do not claim superiority beyond this task.","- Next: change revision/noise patterns, remove the repeated-revision cue, test memory capacity and transfer to unseen concept IDs.",f"- Raw record: `{raw.relative_to(ROOT)}`"]
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
