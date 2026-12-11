"""Controlled online continual-learning screen for noisy relational updates."""
from __future__ import annotations
import json,platform,random,statistics,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import EventDrivenRelationalNeuronV04,LastWriteRelationalMemory,BayesianRelationalNeuronV06

CFG={'tasks':6,'keys':32,'values':12,'revision_fraction':0.25,'stable_noise_fraction':0.10,'observation_noise':0.05,'repeats_per_initial_key':3,'repeats_per_revision':3,'edrn_support_threshold':2,'edrn_evidence_window':512,'mlp_hidden':64,'replay_capacity':128,'replay_batch':1,'seeds':[8101,8107,8111,8117,8123]}

class OnlineMLP(nn.Module):
    def __init__(self,keys,values,hidden):
        super().__init__();self.net=nn.Sequential(nn.Linear(keys,hidden),nn.Tanh(),nn.Linear(hidden,values))
    def forward(self,x):return self.net(x)

def make_stream(seed):
    rng=random.Random(seed*7919);truth=[rng.randrange(CFG['values']) for _ in range(CFG['keys'])];previous=list(truth);tasks=[]
    for task in range(CFG['tasks']):
        revised=set()
        if task:
            revised=set(rng.sample(range(CFG['keys']),round(CFG['keys']*CFG['revision_fraction'])))
            for key in revised:
                choices=[v for v in range(CFG['values']) if v!=truth[key]];truth[key]=rng.choice(choices)
        observations=[]
        if task==0:
            targets=range(CFG['keys']);repeats=CFG['repeats_per_initial_key']
        else:
            targets=revised;repeats=CFG['repeats_per_revision']
        for key in targets:
            for _ in range(repeats):
                label=truth[key];noisy=rng.random()<CFG['observation_noise']
                if noisy:label=rng.choice([v for v in range(CFG['values']) if v!=truth[key]])
                observations.append({'key':key,'value':label,'noise':noisy,'kind':'revision' if key in revised else 'initial'})
        if task:
            stable=[k for k in range(CFG['keys']) if k not in revised]
            nnoise=round(len(stable)*CFG['stable_noise_fraction'])
            for key in rng.sample(stable,nnoise):
                bad=rng.choice([v for v in range(CFG['values']) if v!=truth[key]])
                observations.append({'key':key,'value':bad,'noise':True,'kind':'one_off_conflict'})
        rng.shuffle(observations);tasks.append({'observations':observations,'truth':list(truth),'revised':revised,'previous_truth':previous});previous=list(truth)
    return tasks

def one_hot(keys,key):
    x=torch.zeros((1,keys),dtype=torch.float32);x[0,key]=1.;return x

def update_neural(model,opt,event,replay,rng,keys,steps):
    x=one_hot(keys,event['key']);y=torch.tensor([event['value']],dtype=torch.long)
    if replay and replay['items']:
        old=rng.choice(replay['items']);xx=torch.cat([x,one_hot(keys,old[0])]);yy=torch.tensor([event['value'],old[1]],dtype=torch.long)
        examples=2
    else:xx=x;yy=y;examples=1
    logits=model(xx);loss=F.cross_entropy(logits,yy);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if replay:
        replay['seen']+=1
        if len(replay['items'])<replay['capacity']:replay['items'].append((event['key'],event['value']))
        else:
            slot=rng.randrange(replay['seen'])
            if slot<replay['capacity']:replay['items'][slot]=(event['key'],event['value'])
    return examples

def run_seed(seed):
    tasks=make_stream(seed);edrn=EventDrivenRelationalNeuronV04(1,CFG['keys'],1,CFG.get('edrn_support_threshold',2),CFG.get('edrn_evidence_window',512))
    last=LastWriteRelationalMemory();brn=BayesianRelationalNeuronV06(1,CFG['keys'],1,CFG['values'],.70,.20,.10)
    neural={};training_seconds={};optimizer_steps={'mlp_online':0,'mlp_replay':0};examples_seen={'mlp_online':0,'mlp_replay':0}
    for offset,name in enumerate(('mlp_online','mlp_replay')):
        torch.manual_seed(seed+offset*1000);model=OnlineMLP(CFG['keys'],CFG['values'],CFG['mlp_hidden']);opt=torch.optim.AdamW(model.parameters(),lr=.015);state={'model':model,'opt':opt,'replay':None if name=='mlp_online' else {'items':[],'capacity':CFG['replay_capacity'],'seen':0},'rng':random.Random(seed+offset*137)};neural[name]=state;training_seconds[name]=0.
    records=[];step=0
    for task_id,task in enumerate(tasks):
        for item in task['observations']:
            key,val=item['key'],item['value'];event={'kind':'observe','context':0,'subject':key,'relation':0,'value':val}
            edrn.step(event,step);last.observe(event);brn.step(event,step)
            for name,state in neural.items():
                t0=time.perf_counter()
                examples=update_neural(state['model'],state['opt'],item,state['replay'],state['rng'],CFG['keys'],step);optimizer_steps[name]+=1;examples_seen[name]+=examples
                training_seconds[name]+=time.perf_counter()-t0
            step+=1
        truth=task['truth'];revised=task['revised'];stable=[k for k in range(CFG['keys']) if k not in revised]
        predictions={'edrn_v04_packed':[],'last_write':[],'brn_v06':[],'mlp_online':[],'mlp_replay':[]}
        with torch.no_grad():
            for key in range(CFG['keys']):
                q={'kind':'query','context':0,'subject':key,'relation':0}
                predictions['edrn_v04_packed'].append(edrn.step(q,step))
                predictions['last_write'].append(last.query(q));predictions['brn_v06'].append(brn.step(q,step))
                x=one_hot(CFG['keys'],key)
                for name,state in neural.items():predictions[name].append(int(state['model'](x).argmax(-1).item()))
        for model,pred in predictions.items():
            correct=[pred[k]==truth[k] for k in range(CFG['keys'])]
            records.append({'seed':seed,'task':task_id+1,'model':model,'accuracy':sum(correct)/CFG['keys'],'stable_retention':sum(correct[k] for k in stable)/max(1,len(stable)),'revision_accuracy':sum(correct[k] for k in revised)/max(1,len(revised)) if revised else None,'stable_count':len(stable),'revised_count':len(revised),'observations_this_task':len(task['observations']),'noise_observations':sum(x['noise'] for x in task['observations'])})
    mem={
      'edrn_v04_packed':edrn.state_bytes_estimate(),
      'last_write':last.state_bytes_estimate(),
      'brn_v06':brn.state_bytes_estimate(),
      'mlp_online':sum(p.numel()*p.element_size() for p in neural['mlp_online']['model'].parameters()),
      'mlp_replay':sum(p.numel()*p.element_size() for p in neural['mlp_replay']['model'].parameters())+sys.getsizeof(neural['mlp_replay']['replay']['items'])+sum(sys.getsizeof(x) for x in neural['mlp_replay']['replay']['items'])}
    return records,{'seed':seed,'memory_bytes_estimate':mem,'training_seconds':training_seconds,'optimizer_steps':optimizer_steps,'training_examples_processed':examples_seen,'replay_entries':len(neural['mlp_replay']['replay']['items'])}

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);runs=[];meta=[]
    for seed in CFG['seeds']:
        r,m=run_seed(seed);runs.extend(r);meta.append(m)
    models=['edrn_v04_packed','last_write','brn_v06','mlp_online','mlp_replay'];summary={}
    for model in models:
        rr=[r for r in runs if r['model']==model];late=[r for r in rr if r['task']>=4];summary[model]={}
        for metric in ('accuracy','stable_retention','revision_accuracy'):
            vals=[r[metric] for r in late if r[metric] is not None];summary[model][f'late_{metric}']={'mean':statistics.mean(vals),'sd':statistics.stdev(vals),'n':len(vals)}
        first={r['seed']:r['accuracy'] for r in rr if r['task']==1};final={r['seed']:r['accuracy'] for r in rr if r['task']==CFG['tasks']}
        summary[model]['forgetting_first_to_final']={'mean':statistics.mean(final[s]-first[s] for s in CFG['seeds']),'sd':statistics.stdev(final[s]-first[s] for s in CFG['seeds']),'per_seed':[final[s]-first[s] for s in CFG['seeds']]}
        summary[model]['memory_bytes_estimate']={'mean':statistics.mean(x['memory_bytes_estimate'][model] for x in meta),'sd':statistics.stdev(x['memory_bytes_estimate'][model] for x in meta)}
    paired=[]
    for seed in CFG['seeds']:
        row={'seed':seed}
        for model in models:row[model]=statistics.mean(r['accuracy'] for r in runs if r['seed']==seed and r['model']==model and r['task']>=4)
        paired.append(row)
    out={'experiment_id':'M03-SHIFTED-RELATIONAL-REPLAY-V01','date':'2026-12-11','config':CFG,'research_question':'Under changing noisy input-output relations, which online learner adapts to revisions while retaining unchanged relations, and at what state/compute cost?','hypothesis':'Packed EDRN will retain stable relations under one-off contradictory observations and revise confirmed relations with less state than replay MLP, while replay MLP will outperform online MLP on late overall accuracy.','dataset_protocol':{'keys':CFG['keys'],'values':CFG['values'],'tasks':CFG['tasks'],'task0':'all keys introduced with repeated noisy observations','later_tasks':f"{CFG['revision_fraction']:.0%} keys revised with repeated observations; {CFG['stable_noise_fraction']:.0%} stable keys receive one noisy conflicting observation",'all_conditions_receive_identical_event_stream_per_seed':True,'query_input_is_exact_symbolic_key':True},'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','threads':torch.get_num_threads()},'seed_metadata':meta,'runs':runs,'summary':summary,'paired_late_accuracy':paired,'notes':['This is a parser-free synthetic online associative-learning diagnostic, not natural language modeling.','Replay sees one current event plus one reservoir exemplar per optimizer step when the buffer is nonempty; this increases examples processed and is reported.','Memory values are estimates; neural parameter bytes exclude optimizer state, while replay estimate includes list and tuple overhead.','All five seeds are reported; no model was selected by outcome.']}
    raw=ROOT/'results/raw'/f"{out['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[]
    for m in models:
        s=summary[m];lines.append(f"| {m} | {s['late_accuracy']['mean']:.3f} ± {s['late_accuracy']['sd']:.3f} | {s['late_stable_retention']['mean']:.3f} ± {s['late_stable_retention']['sd']:.3f} | {s['late_revision_accuracy']['mean']:.3f} ± {s['late_revision_accuracy']['sd']:.3f} | {s['forgetting_first_to_final']['mean']:+.3f} ± {s['forgetting_first_to_final']['sd']:.3f} | {s['memory_bytes_estimate']['mean']:.0f} |")
    report=ROOT/'experiments/milestone_03'/f"{out['experiment_id']}_V01.md";report.write_text(f"""# {out['experiment_id']} — online relational learning under sequential shifts

- **Date:** 2026-12-11
- **Research question:** {out['research_question']}
- **Hypothesis:** {out['hypothesis']}
- **Seeds:** {CFG['seeds']}; identical generated streams per seed across all five learners.
- **Protocol:** {CFG['keys']} relations and {CFG['values']} categorical values over {CFG['tasks']} sequential stages. Stage 1 introduces all mappings. Later stages revise {CFG['revision_fraction']:.0%} of keys with repeated observations; {CFG['stable_noise_fraction']:.0%} of unchanged keys receive one contradictory observation. Observation label noise is {CFG['observation_noise']:.0%}. Learners update online; all keys are evaluated after each stage.
- **Conditions:** Packed EDRN V0.4 (support 2), packed Bayesian BRN V0.6 (repeat/revision/noise priors .70/.20/.10), last-write table, online MLP, reservoir-replay MLP (capacity {CFG['replay_capacity']}). Neural inputs are one-hot key IDs; no parser is used.
- **Compute note:** Both MLPs take one optimizer step per observation. Replay MLP adds one stored example to the current sample per step after the buffer fills; example counts and timing are recorded. Its extra sample is a compute advantage and an explicit limitation of the comparison.
- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU, {torch.get_num_threads()} threads.

## Late-stage results (stages 4–6, mean ± sample SD)

| Model | Overall accuracy | Stable retention | Revision accuracy | First-to-final accuracy change | Estimated state bytes |
|---|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

The forgetting metric is final-stage accuracy minus stage-1 accuracy (negative indicates net loss); it is a simple diagnostic, not the standard best-history forgetting metric. Raw per-seed and per-stage results are in `{raw.relative_to(ROOT).as_posix()}`.

## Interpretation limits

This isolates memory/update mechanisms from learned parsing and language generation. EDRN's support threshold matches the repeated-revision protocol and may favor that rule; BRN priors are matched to the generated rates. Replay processes an extra example per update, so its compute is higher. State estimates do not include optimizer state or all Python allocator overhead. Treat this as a small controlled mechanism screen and compare all per-seed traces before drawing broader conclusions.

## Reproduction

Run `python scripts/run_m03_shifted_relational_replay_v01.py` from `neuron-research-lab/` with PyTorch and NumPy installed. Configuration and seeds are embedded in the runner and raw record.
""",encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary},indent=2))
if __name__=='__main__':main()
