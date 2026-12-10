"""Small causal natural-text probe: GRU vs GRU with exact n-gram memory bias."""
import json,math,random,time,platform,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np,torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.baselines.pytorch_sequence import RecurrentBaseline,parameter_count
from architectures.experimental.causal_ngram_relation_memory_v01 import CausalNgramMemory
SEEDS=[1401,1409,1417]
def main():
 cfg={'steps':120,'batch':16,'context':96,'hidden':24,'lr':.001,'eval_batches':30,'order':4,'seeds':SEEDS}; torch.set_num_threads(2)
 raw=(ROOT/'datasets/generated/tiny_shakespeare_byte/tiny_shakespeare.txt').read_bytes();cut=int(.9*len(raw)); tr=list(raw[:cut]);va=list(raw[cut:])
 out=[]
 for seed in SEEDS:
  for usemem in (False,True):
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);model=RecurrentBaseline(256,24,cell='gru');opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr']);g=torch.Generator().manual_seed(seed+77);t0=time.perf_counter()
   for _ in range(cfg['steps']):
    starts=torch.randint(0,len(tr)-cfg['context']-1,(cfg['batch'],),generator=g);x=torch.stack([torch.tensor(tr[int(i):int(i)+cfg['context']-1]) for i in starts]);y=torch.stack([torch.tensor(tr[int(i)+1:int(i)+cfg['context']]) for i in starts]);opt.zero_grad();loss=F.cross_entropy(model(x).reshape(-1,256),y.reshape(-1));loss.backward();opt.step()
   train_s=time.perf_counter()-t0;mem=CausalNgramMemory(cfg['order']);counts=defaultdict(Counter)
   if usemem:
    for i in range(cfg['order'],len(tr)):mem.observe(tr[i-cfg['order']:i],tr[i])
   model.eval();losses=[];correct=total=0; starts=list(range(0,len(va)-cfg['context']-1,cfg['context']))[:cfg['eval_batches']]
   with torch.no_grad():
    for st in starts:
     x=torch.tensor(va[st:st+cfg['context']-1])[None,:];y=torch.tensor(va[st+1:st+cfg['context']]);z=model(x)[0]
     if usemem:
      hist=[]
      for j in range(len(y)):
       b,n=mem.predict(hist);
       if b is not None:z[j,b]+=min(2.0,math.log1p(n)*.25)
       hist.append(int(x[0,j]))
     losses.append(F.cross_entropy(z,y).item());correct+=int((z.argmax(-1)==y).sum());total+=len(y)
   out.append({'seed':seed,'condition':'gru_plus_causal_ngram_memory' if usemem else 'gru','parameters':parameter_count(model),'train_seconds':train_s,'validation_nll':float(np.mean(losses)),'validation_ppl':math.exp(float(np.mean(losses))),'byte_accuracy':correct/total,'memory_entries':mem.state_entries if usemem else 0})
   print(json.dumps(out[-1]),flush=True)
 stamp=time.strftime('%Y%m%d_%H%M%S');payload={'experiment_id':'NATURAL-TEXT-MEMORY-PROBE-V01','timestamp':stamp,'config':cfg,'hardware':platform.platform(),'split':'Tiny Shakespeare chronological 90/10; memory built from training bytes only; eval cache uses preceding validation context causally','records':out}; p=ROOT/'results/raw'/f'NATURAL-TEXT-MEMORY-PROBE-V01_{stamp}.json';p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(payload,indent=2));print('RAW='+str(p))
if __name__=='__main__':main()
