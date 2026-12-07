"""Reproducible tiny byte-level language-model baseline comparison."""
from __future__ import annotations
import json, math, os, random, time, platform, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import psutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from architectures.baselines.pytorch_sequence import RecurrentBaseline, SmallTransformer, parameter_count
EXP="M09-TINY-SHAKESPEARE-BYTE-LM-V02"

def rss(): return psutil.Process().memory_info().rss

def make_model(name,cfg):
    if name in ("rnn","gru","lstm"):
        return RecurrentBaseline(256,cfg["hidden_size"],cell=cfg["cell"])
    return SmallTransformer(256,cfg["hidden_size"],heads=cfg["heads"],layers=cfg["layers"],max_length=cfg["max_length"],dropout=0.0)

def sample_batch(data, batch, length, device, generator):
    starts=torch.randint(0,len(data)-length-1,(batch,),generator=generator)
    x=torch.stack([data[int(i):int(i)+length] for i in starts]).to(device)
    return x[:,:-1],x[:,1:]

def loss_batch(model,x,y):
    logits=model(x)
    return F.cross_entropy(logits.reshape(-1,256),y.reshape(-1))

def eval_model(model,data,cfg,seed,device):
    model.eval(); g=torch.Generator().manual_seed(seed+900000)
    vals=[]; correct=total=0
    with torch.no_grad():
        for _ in range(cfg["eval_batches"]):
            x,y=sample_batch(data,cfg["batch_size"],cfg["context_length"],device,g)
            logits=model(x); vals.append(F.cross_entropy(logits.reshape(-1,256),y.reshape(-1)).item())
            pred=logits.argmax(-1); correct+=int((pred==y).sum()); total+=y.numel()
    model.train()
    return float(np.mean(vals)),correct/total

def run():
    cfg=json.loads((ROOT/'experiment_configs/m09_tiny_shakespeare_byte_lm_v02.json').read_text(encoding='utf-8-sig'))
    torch.set_num_threads(cfg['cpu_threads']); torch.set_num_interop_threads(1)
    path=ROOT/'datasets/generated/tiny_shakespeare_byte/tiny_shakespeare.txt'
    raw=path.read_bytes(); cut=int(len(raw)*0.9)
    train=torch.tensor(list(raw[:cut]),dtype=torch.long); valid=torch.tensor(list(raw[cut:]),dtype=torch.long)
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
    records=[]
    for name,mcfg in cfg['models'].items():
      for seed in cfg['seeds']:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model=make_model(name,mcfg)
        params=parameter_count(model)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        g=torch.Generator().manual_seed(seed+300000)
        model.train(); peak=rss(); t0=time.perf_counter(); tokens=0
        for step in range(cfg['steps']):
            x,y=sample_batch(train,cfg['batch_size'],cfg['context_length'],torch.device('cpu'),g)
            opt.zero_grad(set_to_none=True); loss=loss_batch(model,x,y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tokens+=y.numel()
            if step%10==0: peak=max(peak,rss())
        train_seconds=time.perf_counter()-t0
        val_loss,val_acc=eval_model(model,valid,cfg,seed,torch.device('cpu'))
        # Throughput uses inference-only forward passes on a fixed batch.
        x,_=sample_batch(valid,cfg['batch_size'],cfg['context_length'],torch.device('cpu'),torch.Generator().manual_seed(seed+700000))
        model.eval()
        with torch.no_grad():
            for _ in range(5): model(x)
            it0=time.perf_counter()
            for _ in range(cfg['inference_batches']): model(x)
            infer_s=time.perf_counter()-it0
        peak=max(peak,rss())
        # Greedy/stochastic sample from common prompt; byte output is decoded with replacement.
        prompt=torch.tensor(list(b'ROMEO:'),dtype=torch.long)[None,:]; gen=torch.Generator().manual_seed(seed+500000)
        generated=[]
        with torch.no_grad():
            for _ in range(cfg['generation']['new_bytes']):
                logits=model(prompt[:,-cfg['context_length']:])[:,-1,:]/cfg['generation']['temperature']
                probs=torch.softmax(logits,dim=-1); nxt=torch.multinomial(probs,1,generator=gen)
                generated.append(int(nxt)); prompt=torch.cat((prompt,nxt),dim=1)
        sample=bytes(generated).decode('utf-8',errors='replace')
        ckdir=ROOT/'checkpoints'/EXP/stamp; ckdir.mkdir(parents=True,exist_ok=True)
        torch.save({'model':model.state_dict(),'seed':seed,'config':cfg,'model_name':name},ckdir/f'{name}_seed_{seed}.pt')
        rec={'model':name,'seed':seed,'parameters':params,'train_seconds':train_seconds,'train_tokens':tokens,'train_tokens_per_second':tokens/train_seconds,'validation_cross_entropy_nats':val_loss,'validation_perplexity':math.exp(val_loss),'validation_byte_accuracy':val_acc,'inference_bytes_per_second':cfg['inference_batches']*cfg['batch_size']*(cfg['context_length']-1)/infer_s,'inference_seconds_100_batches':infer_s,'peak_rss_bytes':peak,'sample':sample}
        records.append(rec); print(json.dumps(rec),flush=True)
    out={'experiment_id':EXP,'timestamp':stamp,'config':cfg,'dataset':{'path':str(path.relative_to(ROOT)),'bytes':len(raw),'train_bytes':cut,'validation_bytes':len(raw)-cut,'split':'chronological 90/10'},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu_threads':torch.get_num_threads(),'device':'CPU','cpu':platform.processor()},'records':records}
    rd=ROOT/'results/raw'; rd.mkdir(parents=True,exist_ok=True); dest=rd/f'{EXP}_{stamp}.json'; dest.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('RAW_RESULT='+str(dest),flush=True)
if __name__=='__main__': run()
