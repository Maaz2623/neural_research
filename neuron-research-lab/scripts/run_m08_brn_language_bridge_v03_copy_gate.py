"""Test a trainable direct-copy logit path from BRN/last-write into a decoder."""
from __future__ import annotations
import argparse, csv, importlib.util, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('bridge_v02',ROOT/'scripts/run_m08_brn_language_bridge_v02.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)

class CopyGateDecoder(b.TinyCausalDecoder):
    """One learned scalar controls a direct memory-value-to-logit route."""
    def __init__(self,cfg):
        super().__init__(cfg);self.copy_logit_scale=nn.Parameter(torch.tensor(0.0))
    def forward(self,x):
        logits=super().forward(x);mem_value=x[:,-5,3]-1;has_memory=mem_value>=0
        one_hot=nn.functional.one_hot(mem_value.clamp(min=0),num_classes=self.head.out_features).to(logits.dtype)
        bias=one_hot*has_memory[:,None].to(logits.dtype)*self.copy_logit_scale
        return torch.cat((logits[:,:-1,:],(logits[:,-1,:]+bias).unsqueeze(1)),dim=1)

def make_loader(rows,cfg,shuffle,seed):
    x=torch.stack([z[0] for z in rows]);y=torch.stack([z[1] for z in rows]);g=torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x,y),batch_size=cfg['batch_size'],shuffle=shuffle,generator=g)
def evaluate(model,rows,cfg,seed):
    model.eval();ok=0;losses=[];preds=[];t=time.perf_counter()
    with torch.no_grad():
        for x,y in make_loader(rows,cfg,False,seed):
            logits=model(x)[:,-1,:];losses.extend(nn.functional.cross_entropy(logits,y,reduction='none').tolist());p=logits.argmax(-1);preds.extend(p.tolist());ok+=int((p==y).sum())
    return {'accuracy':ok/len(rows),'answer_nll':float(np.mean(losses)),'answer_perplexity':float(np.exp(np.mean(losses))),'inference_seconds':time.perf_counter()-t,'predictions':preds}
def fit(cfg,seed,train,valid,gated):
    torch.manual_seed(seed+420000);np.random.seed(seed+420000)
    model=CopyGateDecoder(cfg) if gated else b.TinyCausalDecoder(cfg);params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);best=-1;best_state=None;hist=[];t=time.perf_counter()
    for epoch in range(cfg['epochs']):
        model.train();losses=[]
        for x,y in make_loader(train,cfg,True,seed*100+epoch):
            opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x)[:,-1,:],y);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        val=evaluate(model,valid,cfg,seed+epoch);hist.append({'train_answer_nll':float(np.mean(losses)),**val})
        if val['accuracy']>best:best=val['accuracy'];best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    seconds=time.perf_counter()-t;model.load_state_dict(best_state)
    return model,{'parameters':params,'training_seconds':seconds,'history':hist,'learned_copy_logit_scale':float(model.copy_logit_scale.detach()) if gated else None}
def stat(vals):return {'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)),'per_seed':list(map(float,vals))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_brn_language_bridge_v03_copy_gate.json');args=ap.parse_args()
    cfg=json.loads((ROOT/args.config).read_text(encoding='utf-8'));torch.set_num_threads(cfg['torch_threads'])
    systems=('direct','last_write','brn','last_write_gated','brn_gated');base_of={'direct':'direct','last_write':'last_write','brn':'brn','last_write_gated':'last_write','brn_gated':'brn'};gated={s:s.endswith('_gated') for s in systems}
    out={'config':cfg,'started_utc':datetime.now(timezone.utc).isoformat(),'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','logical_cpus':8},'runs':[],'episodes':[],'pairs':[]}
    for seed in cfg['seeds']:
        split_rows={};split_meta={}
        for base in ('direct','last_write','brn'):
            split_rows[base]={};split_meta[base]={}
            for name,offset,episodes,nq in [('train',0,cfg['train_episodes'],cfg['train_queries_per_episode']),('validation',100000,cfg['validation_episodes'],cfg['train_queries_per_episode']),('test',200000,cfg['test_episodes'],cfg['test_queries_per_episode'])]:
                split_rows[base][name],split_meta[base][name]=b.data_split(cfg,seed,offset,episodes,nq,base)
        metrics={}
        for system in systems:
            base=base_of[system];model,run=fit(cfg,seed,split_rows[base]['train'],split_rows[base]['validation'],gated[system]);cpdir=ROOT/'checkpoints'/cfg['experiment_id'];cpdir.mkdir(parents=True,exist_ok=True);cp=cpdir/f'seed_{seed}_{system}.pt';torch.save(model.state_dict(),cp)
            run.update({'seed':seed,'system':system,'checkpoint':str(cp.relative_to(ROOT)),'memory':split_meta[base]});run['test']=evaluate(model,split_rows[base]['test'],cfg,seed+1);out['runs'].append(run);metrics[system]=run['test']['accuracy']
            for row,pred in zip(split_rows[base]['test'],run['test']['predictions']):out['episodes'].append({'seed':seed,'episode':row[2]['episode'],'system':system,'target':row[2]['target'],'prediction':int(pred),'correct':int(pred==row[2]['target']),'memory_prediction':row[2]['memory_prediction']})
        out['pairs'].append({'seed':seed,**metrics,'brn_gated_minus_brn':metrics['brn_gated']-metrics['brn'],'last_write_gated_minus_last_write':metrics['last_write_gated']-metrics['last_write'],'brn_gated_minus_last_write_gated':metrics['brn_gated']-metrics['last_write_gated'],'brn_gated_minus_direct':metrics['brn_gated']-metrics['direct']})
        print(f"completed seed {seed}: direct={metrics['direct']:.3f}, BRN={metrics['brn']:.3f}, BRN+copy={metrics['brn_gated']:.3f}",flush=True)
    summary={}
    for s in systems:
        rr=[r for r in out['runs'] if r['system']==s];summary[s]={'accuracy':stat([r['test']['accuracy'] for r in rr]),'answer_nll':stat([r['test']['answer_nll'] for r in rr]),'answer_perplexity':stat([r['test']['answer_perplexity'] for r in rr]),'parameters':rr[0]['parameters'],'training_seconds_mean':float(np.mean([r['training_seconds'] for r in rr])),'memory_state_bytes_mean':float(np.mean([r['memory']['test']['state_bytes'] for r in rr])),'memory_seconds_per_episode_mean':float(np.mean([r['memory']['test']['memory_seconds_per_episode'] for r in rr])),'memory_retrieval_accuracy_mean':float(np.mean([r['memory']['test']['memory_accuracy'] for r in rr if r['memory']['test']['memory_accuracy'] is not None])) if s!='direct' else None,'inference_seconds_mean':float(np.mean([r['test']['inference_seconds'] for r in rr])),'copy_logit_scale_mean':float(np.mean([r['learned_copy_logit_scale'] for r in rr if r['learned_copy_logit_scale'] is not None])) if gated[s] else None}
    out['summary']=summary;out['paired']={k:stat([p[k] for p in out['pairs']]) for k in ('brn_gated_minus_brn','last_write_gated_minus_last_write','brn_gated_minus_last_write_gated','brn_gated_minus_direct')};delta=out['paired']['brn_gated_minus_brn'];out['primary_criterion_met']=bool(delta['mean']>=.05 and all(x>0 for x in delta['per_seed']));out['completed_utc']=datetime.now(timezone.utc).isoformat()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');stem=f"{cfg['experiment_id']}_{stamp}";raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    order=systems;colors={'direct':'#597c98','last_write':'#c77942','brn':'#2d8b67','last_write_gated':'#d9a66d','brn_gated':'#70b99a'};scale=260/.60;bars=[]
    for i,s in enumerate(order):
        v=summary[s]['accuracy']['mean'];sd=summary[s]['accuracy']['sd'];x=96+i*132;y=330-v*scale;bars.append(f'<rect x="{x}" y="{y:.1f}" width="62" height="{v*scale:.1f}" fill="{colors[s]}"/><line x1="{x+31}" y1="{y-sd*scale:.1f}" x2="{x+31}" y2="{y+sd*scale:.1f}" stroke="#222"/><text x="{x+3}" y="{y-7:.1f}" font-size="11">{v*100:.1f}%</text><text x="{x-16}" y="352" font-size="10">{s.replace("_"," ")}</text>')
    ticks=''.join(f'<line x1="72" y1="{330-v*scale:.1f}" x2="746" y2="{330-v*scale:.1f}" stroke="#ddd"/><text x="35" y="{334-v*scale:.1f}" font-size="10">{v}%</text>' for v in (0,20,40,60));graph=ROOT/'results/plots'/f'{stem}.svg';graph.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"><rect width="100%" height="100%" fill="white"/><text x="24" y="26" font-size="17">Does a direct copy path help the decoder use memory?</text><text x="15" y="190" font-size="10" transform="rotate(-90 15 190)">Held-out answer accuracy</text>{ticks}<line x1="72" y1="330" x2="746" y2="330" stroke="#444"/><text x="72" y="386" font-size="10">Mean ± SD across 5 fresh seeds; same 96-event streams and query targets</text>{"".join(bars)}</svg>',encoding='utf-8')
    table_rows=[]
    for s,x in summary.items():
        retrieval='—' if x['memory_retrieval_accuracy_mean'] is None else f"{x['memory_retrieval_accuracy_mean']:.4f}"
        copy_scale='—' if x['copy_logit_scale_mean'] is None else f"{x['copy_logit_scale_mean']:.3f}"
        table_rows.append(f"| {s.replace('_',' ')} | {x['accuracy']['mean']:.4f} ± {x['accuracy']['sd']:.4f} | {retrieval} | {x['parameters']} | {x['training_seconds_mean']:.2f} | {x['memory_state_bytes_mean']:.0f} | {x['memory_seconds_per_episode_mean']:.6f} | {copy_scale} |")
    table='\n'.join(table_rows)
    pairs='\n'.join(f"- `{k}`: {v['mean']:+.4f} ± {v['sd']:.4f}; per seed `{v['per_seed']}`" for k,v in out['paired'].items());graph_rel=f"../../results/plots/{graph.name}";report=f'''# {cfg['experiment_id']}\n\n- **Question:** Does a learnable direct-copy logit path help the decoder convert an online memory hint into an answer?\n- **Intervention:** Add alpha to the retrieved value's answer logit, where alpha is a trainable scalar. With no memory value, the added vector is zero. This leaves event encoding, Transformer, and answer task unchanged.\n- **Primary criterion:** BRN+copy improves at least 5 percentage points over plain BRN, with a positive paired gain on all five fresh seeds.\n- **Seeds:** `{cfg['seeds']}`; 128 training episodes/seed; eight epochs; 12 fresh test episodes ×24 queries/seed; 96 events/episode; 32 values.\n- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU.\n\n## Results (seed mean ± sample SD)\n\n| Condition | Exact answer accuracy | Retrieval accuracy | Parameters | Train s/seed | Estimated memory B | Memory s/episode | Learned copy scale |\n|---|---:|---:|---:|---:|---:|---:|---:|\n{table}\n\n![Five-seed comparison of plain and copy-gated memory conditions.]({graph_rel})\n\n### Paired differences\n\n{pairs}\n\nPrimary criterion met: **{out['primary_criterion_met']}**. Accuracy is one-token synthetic answer accuracy, not natural-language performance. Memory sizes are implementation estimates. The gate is one added scalar parameter. Conditions with and without memory use the same generated streams and query targets within each seed.\n\nRaw data: `{raw.relative_to(ROOT)}`\n''';rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report,encoding='utf-8')
    board=ROOT/'results/leaderboard/language_bridge_decoder.csv';existing=[]
    if board.exists():
        with board.open(newline='',encoding='utf-8') as f:existing=list(csv.DictReader(f))
    with board.open('w',newline='',encoding='utf-8') as f:
        fields=['experiment','system','accuracy_mean','accuracy_sd','answer_nll','answer_perplexity','parameters','training_seconds','memory_state_bytes','memory_processing_seconds'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(existing)
        for s,x in summary.items():w.writerow({'experiment':cfg['experiment_id'],'system':s,'accuracy_mean':x['accuracy']['mean'],'accuracy_sd':x['accuracy']['sd'],'answer_nll':x['answer_nll']['mean'],'answer_perplexity':x['answer_perplexity']['mean'],'parameters':x['parameters'],'training_seconds':x['training_seconds_mean'],'memory_state_bytes':x['memory_state_bytes_mean'],'memory_processing_seconds':x['memory_seconds_per_episode_mean']})
    print(json.dumps({'report':str(rep.relative_to(ROOT)),'raw':str(raw.relative_to(ROOT)),'graph':str(graph.relative_to(ROOT)),'primary_criterion_met':out['primary_criterion_met'],'summary':summary,'paired':out['paired']},indent=2))
if __name__=='__main__':main()
