"""Matched-budget training on a synthetic delayed-copy task."""
import argparse, json, os, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import psutil
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from architectures.baselines.pytorch_sequence import RecurrentBaseline, SmallTransformer, SinusoidalTransformer, RelativeBiasTransformer, parameter_count
from datasets.synthetic.delayed_copy import generate

def build(name, c):
    hidden=c.get('model_hidden_sizes',{}).get(name,c['hidden_size'])
    max_len=max(c['sequence_length'],c.get('test_sequence_length',c['sequence_length']))
    if name=='transformer': return SmallTransformer(c['vocab_size'],hidden,heads=4,layers=1,max_length=2*max_len+1)
    if name=='transformer_sinusoidal': return SinusoidalTransformer(c['vocab_size'],hidden,heads=4,layers=1)
    if name=='transformer_relative': return RelativeBiasTransformer(c['vocab_size'],hidden,heads=4,layers=1)
    return RecurrentBaseline(c['vocab_size'],hidden,cell=name)

def run(c,run_tag):
    torch.set_num_threads(min(4, os.cpu_count() or 1)); rows=[]; start=datetime.now(timezone.utc).isoformat()
    for model_name in c['models']:
      for seed in c['seeds']:
        torch.manual_seed(seed); np.random.seed(seed)
        xtr,ytr=generate(seed,c['train_examples'],c['sequence_length'],c['vocab_size'])
        test_len=c.get('test_sequence_length',c['sequence_length'])
        xte,yte=generate(seed+100000,c['test_examples'],test_len,c['vocab_size'])
        device=torch.device('cpu'); model=build(model_name,c).to(device); count=parameter_count(model)
        opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'])
        loader=DataLoader(TensorDataset(torch.from_numpy(xtr),torch.from_numpy(ytr)),batch_size=c['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed))
        proc=psutil.Process(); peak_rss=proc.memory_info().rss
        t=time.perf_counter(); model.train()
        for _ in range(c['epochs']):
          for batch_i,(xb,yb) in enumerate(loader):
            xb,yb=xb.to(device),yb.to(device); opt.zero_grad(set_to_none=True); logits=model(xb)
            pred_logits=logits[:,c['sequence_length']+1:,:]
            loss=nn.functional.cross_entropy(pred_logits.reshape(-1,c['vocab_size']),yb.reshape(-1))
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            if batch_i % 8 == 0: peak_rss=max(peak_rss,proc.memory_info().rss)
        train_s=time.perf_counter()-t
        checkpoint_dir=ROOT/'checkpoints'/c['experiment_id']/run_tag; checkpoint_dir.mkdir(parents=True,exist_ok=True)
        checkpoint=checkpoint_dir/f'{model_name}_seed_{seed}.pt'
        torch.save({'state_dict':model.state_dict(),'config':c,'architecture':model_name,'seed':seed,'torch_version':torch.__version__},checkpoint)
        model.eval(); xt=torch.from_numpy(xte); yt=torch.from_numpy(yte)
        t=time.perf_counter()
        with torch.inference_mode():
          preds=torch.cat([model(b)[:,test_len+1:,:].argmax(-1) for b in xt.split(c['batch_size'])])
        infer_s=time.perf_counter()-t; correct=int((preds==yt).sum()); total=yt.numel(); peak_rss=max(peak_rss,proc.memory_info().rss)
        rows.append({'architecture':model_name,'seed':seed,'hidden_size':c.get('model_hidden_sizes',{}).get(model_name,c['hidden_size']),'token_accuracy':correct/total,'exact_sequence_accuracy':float((preds==yt).all(1).float().mean()),'parameters':count,'train_seconds':train_s,'inference_seconds':infer_s,'tokens_per_second':total/infer_s,'peak_rss_bytes_sampled':peak_rss,'checkpoint':str(checkpoint.relative_to(ROOT)),'final_loss':float(loss.detach())})
    summaries=[]
    for name in c['models']:
      group=[x for x in rows if x['architecture']==name]
      summaries.append({'architecture':name,**{k:{'mean':float(np.mean([r[k] for r in group])),'std':float(np.std([r[k] for r in group],ddof=1))} for k in ['token_accuracy','exact_sequence_accuracy','parameters','train_seconds','inference_seconds','tokens_per_second','final_loss']}})
    return {'config':c,'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','torch_threads':torch.get_num_threads(),'logical_cpus':os.cpu_count()},'runs':rows,'summary':summaries}

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='experiment_configs/m00_delayed_copy_matched_v3.json');a=p.parse_args();c=json.loads((ROOT/a.config).read_text());stamp=datetime.now().strftime('%Y%m%d_%H%M%S');r=run(c,stamp)
 raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(r,indent=2)); report=ROOT/'experiments/milestone_00'/f"{c['experiment_id']}_{stamp}.md"
 out=[f"# {c['experiment_id']}","",f"- Start UTC: {r['started_utc']}","- Milestone: 0 baseline establishment","- Question: how well do standard sequence models retain a random sequence across a delimiter and blank delay?","- Hypothesis: gated recurrent models and causal attention will outperform vanilla RNN on this short copy task.",f"- Configuration: `{json.dumps(c)}`",f"- Environment: `{json.dumps(r['environment'])}`","- Dataset: independent uniform token sequences; separate generated test seeds.","- Optimization budget: same examples, epochs, batch size, AdamW, and learning rate; parameter counts are reported.","","## Mean ± sample SD across seeds",""]
 out += [f"- {s['architecture']}: token accuracy {s['token_accuracy']['mean']:.4f} ± {s['token_accuracy']['std']:.4f}; exact sequence {s['exact_sequence_accuracy']['mean']:.4f} ± {s['exact_sequence_accuracy']['std']:.4f}; params {s['parameters']['mean']:.0f}; train {s['train_seconds']['mean']:.2f} ± {s['train_seconds']['std']:.2f}s; inference {s['inference_seconds']['mean']:.3f} ± {s['inference_seconds']['std']:.3f}s; final loss {s['final_loss']['mean']:.4f} ± {s['final_loss']['std']:.4f}." for s in r['summary']]
 out += ["",f"- Per-seed raw metrics: `{json.dumps(r['runs'])}`","- Peak RSS: process resident memory sampled every eighth training batch and after inference; brief peaks may be missed.","- Interpretation: synthetic task only; parameter budgets are reported; one task is insufficient for general claims.","- Next: test length generalization and compare fast-weight candidates on matched tasks.",f"- Raw record: `{raw.relative_to(ROOT)}`"]
 report.write_text('\n'.join(out)+'\n'); write_artifacts(r); print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'summary':r['summary']},indent=2))

def write_artifacts(r):
    c=r['config']; name=c['experiment_id']; test_len=c.get('test_sequence_length',c['sequence_length'])
    csv=ROOT/'results/leaderboard/sequence_baselines.csv'
    header='experiment_id,architecture,benchmark,train_length,test_length,mean_token_accuracy,std_token_accuracy,mean_exact_sequence_accuracy,mean_parameters,mean_train_seconds,mean_inference_seconds,mean_peak_rss_sampled_bytes\n'
    lines=[header]
    for s in r['summary']:
        per=[x for x in r['runs'] if x['architecture']==s['architecture']]
        peak=float(np.mean([x['peak_rss_bytes_sampled'] for x in per]))
        lines.append(f"{name},{s['architecture']},{c['benchmark']},{c['sequence_length']},{test_len},{s['token_accuracy']['mean']},{s['token_accuracy']['std']},{s['exact_sequence_accuracy']['mean']},{s['parameters']['mean']},{s['train_seconds']['mean']},{s['inference_seconds']['mean']},{peak}\n")
    csv.write_text(''.join(lines),encoding='utf-8')
    width,height,left,top,plotw,ploth=720,340,90,40,580,230
    marks=[]
    for tick in [0,.2,.4,.6,.8,1.0]:
        y=top+(1-tick)*ploth
        marks.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plotw}" y2="{y:.1f}" stroke="#ddd"/><text x="35" y="{y+4:.1f}" font-size="12">{tick:.1f}</text>')
    colors=['#176b87','#d58b27','#8059a6','#37805a']; points=[]
    for i,s in enumerate(r['summary']):
        x=left+55+i*145; y=top+(1-s['token_accuracy']['mean'])*ploth
        points.append(f'<circle cx="{x}" cy="{y:.1f}" r="7" fill="{colors[i%4]}"/><text x="{x-35}" y="300" font-size="12">{s["architecture"]}</text><text x="{x-18}" y="{y-12:.1f}" font-size="12">{s["token_accuracy"]["mean"]:.3f}</text>')
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><text x="90" y="22" font-size="16">{name}: token accuracy</text>{"".join(marks)}{"".join(points)}</svg>'
    (ROOT/'results/plots'/f'{name}.svg').write_text(svg,encoding='utf-8')
if __name__=='__main__':main()
