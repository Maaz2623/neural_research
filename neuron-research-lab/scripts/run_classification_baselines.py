"""Equal-data classification reference for an MLP and linear model."""
import argparse,json,os,platform,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch,psutil
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.baselines.pytorch_classification import FeedForwardClassifier,LinearClassifier
from datasets.synthetic.xor_classification import generate

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--config',default='experiment_configs/m02_mlp_xor.json');args=parser.parse_args()
 c=json.loads((ROOT/args.config).read_text());torch.set_num_threads(min(4,os.cpu_count() or 1));runs=[];start=datetime.now(timezone.utc).isoformat();stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
 for name in c['models']:
  for seed in c['seeds']:
   torch.manual_seed(seed);np.random.seed(seed);x,y=generate(seed,c['train_examples']);xt,yt=generate(seed+100000,c['test_examples'])
   model=(LinearClassifier() if name=='linear' else FeedForwardClassifier(hidden_size=c['hidden_size']));params=sum(p.numel() for p in model.parameters());opt=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
   dl=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),batch_size=c['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed));proc=psutil.Process();peak=proc.memory_info().rss;t=time.perf_counter();model.train()
   for _ in range(c['epochs']):
    for bi,(xb,yb) in enumerate(dl):
     opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(xb),yb);loss.backward();opt.step()
     if bi%8==0:peak=max(peak,proc.memory_info().rss)
   train=time.perf_counter()-t;model.eval();t=time.perf_counter()
   with torch.inference_mode():pred=torch.cat([model(b).argmax(-1) for b in torch.from_numpy(xt).split(c['batch_size'])])
   infer=time.perf_counter()-t;peak=max(peak,proc.memory_info().rss);acc=float((pred==torch.from_numpy(yt)).float().mean())
   ckdir=ROOT/'checkpoints'/c['experiment_id']/stamp;ckdir.mkdir(parents=True,exist_ok=True);ck=ckdir/f'{name}_seed_{seed}.pt';torch.save({'state_dict':model.state_dict(),'config':c,'architecture':name,'seed':seed,'torch_version':torch.__version__},ck)
   runs.append({'architecture':name,'seed':seed,'accuracy':acc,'parameters':params,'train_seconds':train,'inference_seconds':infer,'peak_rss_bytes_sampled':peak,'checkpoint':str(ck.relative_to(ROOT)),'final_loss':float(loss.detach())})
 summaries=[]
 for name in c['models']:
  g=[r for r in runs if r['architecture']==name];summaries.append({'architecture':name,**{k:{'mean':float(np.mean([x[k] for x in g])),'std':float(np.std([x[k] for x in g],ddof=1))} for k in ['accuracy','parameters','train_seconds','inference_seconds','peak_rss_bytes_sampled','final_loss']}})
 result={'config':c,'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','threads':torch.get_num_threads(),'logical_cpus':os.cpu_count()},'runs':runs,'summary':summaries}
 raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2));report=ROOT/'experiments/milestone_02'/f"{c['experiment_id']}_{stamp}.md"
 lines=[f"# {c['experiment_id']}","",f"- UTC: {start}","- Question: does a one-hidden-layer MLP learn a nonlinear XOR boundary that a linear classifier cannot?","- Hypothesis: MLP generalizes well on this task; linear baseline remains near 50%.",f"- Config: `{json.dumps(c)}`",f"- Environment: `{json.dumps(result['environment'])}`","- Data: independent uniform points in [-1,1]^2, target class from sign(x₁x₂); separate train/test seeds.","- Optimization: AdamW, explicit weight decay, same epochs/batches/lr.","","## Mean ± sample SD over seeds",""]
 lines += [f"- {s['architecture']}: accuracy {s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f}; params {s['parameters']['mean']:.0f}; train {s['train_seconds']['mean']:.3f} ± {s['train_seconds']['std']:.3f}s; inference {s['inference_seconds']['mean']:.4f} ± {s['inference_seconds']['std']:.4f}s; sampled peak RSS {s['peak_rss_bytes_sampled']['mean']:.0f} bytes." for s in summaries]
 lines += ["",f"- Per-seed data: `{json.dumps(runs)}`","- Interpretation: a sanity-check classification baseline; not a neuron-representation comparison.","- Limitations: simple 2D noiseless task; linear and MLP parameter counts differ; only three seeds.","- Next: use nonlinear classification among the broader task battery and preserve this as the feedforward reference.",f"- Raw: `{raw.relative_to(ROOT)}`"]
 report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 csv=ROOT/'results/leaderboard/classification.csv';csv.write_text('experiment_id,architecture,benchmark,mean_accuracy,std_accuracy,parameters,mean_train_seconds,mean_inference_seconds,mean_peak_rss_sampled_bytes\n'+''.join(f"{c['experiment_id']},{s['architecture']},{c['benchmark']},{s['accuracy']['mean']},{s['accuracy']['std']},{s['parameters']['mean']},{s['train_seconds']['mean']},{s['inference_seconds']['mean']},{s['peak_rss_bytes_sampled']['mean']}\n" for s in summaries))
 maxv=1.0;left,top,plot_h=75,35,200; marks=[]
 for tick in [0,.2,.4,.6,.8,1.0]:
  yy=top+(maxv-tick)*plot_h;marks.append(f'<line x1="{left}" y1="{yy:.1f}" x2="560" y2="{yy:.1f}" stroke="#ddd"/><text x="30" y="{yy+4:.1f}" font-size="12">{tick:.1f}</text>')
 points=[]
 for i,s in enumerate(summaries):
  xx=190+i*230; yy=top+(1-s['accuracy']['mean'])*plot_h; points.append(f'<circle cx="{xx}" cy="{yy:.1f}" r="7" fill="#176b87"/><text x="{xx-28}" y="260" font-size="13">{s["architecture"]}</text><text x="{xx-18}" y="{yy-12:.1f}" font-size="12">{s["accuracy"]["mean"]:.3f}</text>')
 svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="300"><rect width="100%" height="100%" fill="white"/><text x="75" y="20" font-size="16">{c["experiment_id"]}: accuracy</text>{"".join(marks)}{"".join(points)}</svg>'
 (ROOT/'results/plots'/f"{c['experiment_id']}.svg").write_text(svg,encoding='utf-8')
 print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'summary':summaries},indent=2))
if __name__=='__main__':main()
