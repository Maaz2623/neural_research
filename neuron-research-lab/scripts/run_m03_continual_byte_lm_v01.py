from __future__ import annotations
import json, math, platform, random, statistics, sys, time
from pathlib import Path
import numpy as np, psutil, torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'experiment_configs/m03_continual_byte_lm_v01.json').read_text(encoding='utf-8'))

class ByteGRU(nn.Module):
    def __init__(self, hidden):
        super().__init__(); self.embedding=nn.Embedding(256,32); self.gru=nn.GRU(32,hidden,batch_first=True); self.output=nn.Linear(hidden,256)
    def forward(self,x): return self.output(self.gru(self.embedding(x))[0])

def sample(data, n, ctx, rng):
    starts=[rng.randrange(len(data)-ctx-1) for _ in range(n)]
    x=torch.tensor([data[s:s+ctx] for s in starts],dtype=torch.long)
    y=torch.tensor([data[s+1:s+ctx+1] for s in starts],dtype=torch.long)
    return x,y

def reservoir(data, capacity, ctx, rng):
    rows=[];seen=0
    for s in range(0,len(data)-ctx-1,max(1,ctx//4)):
        row=bytes(data[s:s+ctx+1]);seen+=1
        if len(rows)<capacity: rows.append(row)
        else:
            j=rng.randrange(seen)
            if j<capacity: rows[j]=row
    return rows,seen

@torch.no_grad()
def evaluate(model,data,split,ctx,stride,batch_size):
    model.eval(); starts=list(range(split,len(data),stride)); nll=0.;correct=0;count=0
    for base in range(0,len(starts),batch_size):
        rows=starts[base:base+batch_size]; xs=[];ys=[];lens=[]
        for start in rows:
            end=min(start+stride,len(data)); seq=data[start-ctx:end]
            xs.append(seq[:-1]);ys.append(seq[ctx:]);lens.append(end-start)
        maxlen=max(len(row) for row in xs);xt=torch.zeros((len(xs),maxlen),dtype=torch.long)
        for i,row in enumerate(xs):xt[i,:len(row)]=torch.tensor(row,dtype=torch.long)
        logits=model(xt)
        for i,l in enumerate(lens):
            pred=logits[i,ctx-1:ctx-1+l];target=torch.tensor(ys[i][:l],dtype=torch.long)
            nll+=F.cross_entropy(pred,target,reduction='sum').item();correct+=(pred.argmax(-1)==target).sum().item();count+=l
    model.train()
    return {'nll':nll/count,'perplexity':math.exp(min(20,nll/count)),'byte_accuracy':correct/count,'evaluated_bytes':count}

def main():
    cfg=CFG;torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1)
    corpora={}
    for name,path in cfg['datasets'].items():
        data=list((ROOT/path).read_bytes());split=int(len(data)*cfg['split_fraction']);corpora[name]=(data,split)
    proc=psutil.Process();records=[];meta=[]
    for si,seed in enumerate(cfg['seeds']):
      order=cfg['orders'][si%len(cfg['orders'])]
      for route in cfg['routes']:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        rng=random.Random(seed*101+(route=='reservoir_replay_50pct'));model=ByteGRU(cfg['hidden_size']);opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);memory_by_domain={};seen=[];elapsed=0.;peak=proc.memory_info().rss
        for stage,domain in enumerate(order,1):
          data,split=corpora[domain];train=data[:split]; memory=[row for rows in memory_by_domain.values() for row in rows]; replay_n=round(cfg['batch_size']*cfg['replay_fraction']) if memory else 0;cur_n=cfg['batch_size']-replay_n
          t=time.perf_counter();model.train()
          for _ in range(cfg['steps_per_stage']):
            x,y=sample(train,cur_n,cfg['context_length'],rng)
            if replay_n:
              chosen=[memory[rng.randrange(len(memory))] for _ in range(replay_n)]
              rx=torch.tensor([list(r[:-1]) for r in chosen],dtype=torch.long);ry=torch.tensor([list(r[1:]) for r in chosen],dtype=torch.long)
              x=torch.cat((x,rx));y=torch.cat((y,ry));perm=torch.randperm(len(x));x=x[perm];y=y[perm]
            opt.zero_grad(set_to_none=True);loss=F.cross_entropy(model(x).reshape(-1,256),y.reshape(-1));loss.backward();opt.step()
          elapsed+=time.perf_counter()-t
          population=0
          population=0
          if route=='reservoir_replay_50pct':
            per_domain_capacity=max(1,cfg['replay_capacity_windows']//len(cfg['datasets']))
            memory_by_domain[domain],population=reservoir(train,per_domain_capacity,cfg['context_length'],rng)
            memory=[row for rows in memory_by_domain.values() for row in rows]
          seen.append(domain)
          for target_domain in seen:
            evdata,evsplit=corpora[target_domain];m=evaluate(model,evdata,evsplit,cfg['context_length'],cfg['eval_stride'],cfg['eval_batch_size'])
            records.append({'seed':seed,'route':route,'order':order,'stage':stage,'trained_domain':domain,'eval_domain':target_domain,**m})
          peak=max(peak,proc.memory_info().rss)
          meta.append({'seed':seed,'route':route,'stage':stage,'domain':domain,'elapsed_seconds_cumulative':elapsed,'peak_rss_bytes':peak,'replay_windows':len(memory),'replay_payload_bytes':sum(len(r) for r in memory),'replay_population_current_domain':population,'replay_fraction':replay_n/cfg['batch_size']})
          print(json.dumps(meta[-1]),flush=True)
        memory=[row for rows in memory_by_domain.values() for row in rows]
        meta.append({'seed':seed,'route':route,'final_training_seconds':elapsed,'parameters':sum(p.numel() for p in model.parameters()),'final_replay_payload_bytes':sum(len(r) for r in memory),'final_peak_rss_bytes':peak,'order':order})
    summaries={};forgetting={}
    for route in cfg['routes']:
      summaries[route]={};forgetting[route]={}
      for domain in corpora:
        summaries[route][domain]={}; byseed=[]
        for stage in range(1,4):
          rr=[r for r in records if r['route']==route and r['eval_domain']==domain and r['stage']==stage]
          if rr:summaries[route][domain][str(stage)]={'mean_nll':statistics.mean(r['nll'] for r in rr),'sd_nll':statistics.stdev(r['nll'] for r in rr) if len(rr)>1 else 0,'per_seed':{str(r['seed']):r['nll'] for r in rr}}
        for seed in cfg['seeds']:
          rr=sorted([r for r in records if r['route']==route and r['eval_domain']==domain and r['seed']==seed],key=lambda r:r['stage'])
          if len(rr)>1:bys=rr[-1]['nll']-rr[0]['nll'];byseed.append(bys)
        forgetting[route][domain]={'mean_nll_change_since_first_learning':statistics.mean(byseed) if byseed else None,'sd':statistics.stdev(byseed) if len(byseed)>1 else 0,'per_seed':byseed}
    out={'experiment_id':cfg['experiment_id'],'date':'2026-12-12','config':cfg,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':cfg['cpu_threads'],'device':'cpu'},'records':records,'metadata':meta,'summary':summaries,'forgetting':forgetting}
    raw=ROOT/'results/raw'/f"{cfg['experiment_id']}_V01.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[]
    for route in cfg['routes']:
      for domain in corpora:
        rr=[r for r in records if r['route']==route and r['eval_domain']==domain and r['stage']==3]
        if rr:lines.append(f"| {route} | {domain} | {statistics.mean(r['nll'] for r in rr):.4f} ± {statistics.stdev(r['nll'] for r in rr):.4f} | {statistics.mean(r['perplexity'] for r in rr):.2f} | {statistics.mean(r['byte_accuracy'] for r in rr):.4f} |")
    report=ROOT/'experiments/milestone_03'/f"{cfg['experiment_id']}_V01.md"
    report.write_text(f'''# {cfg['experiment_id']} — sequential multi-document byte language learning\n\n- **Question:** Does episodic replay reduce forgetting when one byte-GRU learns three books sequentially?\n- **Protocol:** Five seeds and three rotated domain orders; each book has a chronological 90/10 train/validation split. Same 24-unit byte-GRU, AdamW, 150 updates per stage, batch 16, context 96.\n- **Routes:** sequential fine-tuning and reservoir replay. Replay uses half the minibatch for prior-domain byte windows and half for the current book; update count and tokens/update are identical. Reservoir capacity: {cfg['replay_capacity_windows']} windows.\n- **Evaluation:** Complete held-out tail of each seen book after every stage; byte NLL, perplexity, accuracy, forgetting, wall time, RSS, and replay payload.\n- **Environment:** Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}, CPU, {cfg['cpu_threads']} threads.\n\n## Final-stage results\n\n| Route | Corpus | NLL mean ± SD | Perplexity | Byte accuracy |\n|---|---|---:|---:|---:|\n{chr(10).join(lines)}\n\n## Forgetting\n\nPositive NLL change means worse than the first post-learning score for that book.\n\n{chr(10).join(f"- {route}: {json.dumps(forgetting[route],sort_keys=True)}" for route in forgetting)}\n\n## Artifacts and limits\n\nRaw all-stage, per-seed records: `{raw.relative_to(ROOT).as_posix()}`. This is a CPU-scale continual-learning milestone, not a competitive language benchmark. Replay stores raw byte windows, whose cost is separately reported; the simple replay method is not a parameter-matched baseline. Only three rotated orders are used.\n\n## Reproduction\n\n`.venv\\Scripts\\python.exe scripts/run_m03_continual_byte_lm_v01.py`; config `experiment_configs/m03_continual_byte_lm_v01.json`.\n''',encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'forgetting':forgetting},indent=2))

if __name__=='__main__':main()
