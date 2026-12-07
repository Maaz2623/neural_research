"""Test whether BRN posterior confidence should modulate a decoder copy path."""
from __future__ import annotations
import argparse,csv,importlib.util,json,platform,random,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('copy_v03',ROOT/'scripts/run_m08_brn_language_bridge_v03_copy_gate.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
base_spec=importlib.util.spec_from_file_location('bridge_v02',ROOT/'scripts/run_m08_brn_language_bridge_v02.py');b=importlib.util.module_from_spec(base_spec);base_spec.loader.exec_module(b)

class ConfidenceDecoder(b.TinyCausalDecoder):
    def __init__(self,cfg,mode):
        super().__init__(cfg);self.mode=mode
        if mode=='confidence':self.w0=nn.Parameter(torch.tensor(-.905));self.w1=nn.Parameter(torch.tensor(0.))
        elif mode=='blind':self.copy_scale=nn.Parameter(torch.tensor(0.))
    def forward(self,x,confidence=None):
        logits=super().forward(x)
        if self.mode=='none':return logits
        mem=(x[:,-5,3]-1);has=mem>=0;one=nn.functional.one_hot(mem.clamp(min=0),self.head.out_features).to(logits.dtype)
        if self.mode=='blind':alpha=self.copy_scale.expand(x.shape[0])
        else:
            if confidence is None:raise ValueError('confidence feature required')
            c=confidence.clamp(1e-4,1-1e-4);logit_c=torch.log(c)-torch.log1p(-c);alpha=torch.nn.functional.softplus(self.w0+self.w1*logit_c)
        add=one*(has.to(logits.dtype)*alpha)[:,None]
        return torch.cat((logits[:,:-1],(logits[:,-1]+add).unsqueeze(1)),dim=1)

def data_split(cfg,seed,offset,episodes,nq,method):
    rows=[];meta=[];memtimes=[]
    for ep in range(episodes):
        ed,allq=b.m.generate_episode(cfg,seed+offset,ep,cfg['noise_rates']);ev=[(int(x['context']),int(x['subject']),int(x['relation']),int(x['value'])) for x in ed]
        rng=random.Random(seed*902117+ep+offset);qs=rng.sample(allq,nq);mem=None if method=='direct' else b.AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],cfg['initial_noise_rate'],cfg['rate_step']) if method=='brn' else b.LastWriteRelationalMemory()
        t=time.perf_counter()
        if mem is not None:
            for i,(c,s,r,v) in enumerate(ev):
                row={'kind':'observe','context':c,'subject':s,'relation':r,'value':v};mem.observe(row) if method=='last_write' else mem.step(row,i)
        pred=[];conf=[]
        for j,q in enumerate(qs):
            row={'kind':'query','context':int(q['context']),'subject':int(q['subject']),'relation':int(q['relation'])};v=None if method=='direct' else mem.query(row) if method=='last_write' else mem.step(row,len(ev)+j);pred.append(v)
            if method=='brn' and v is not None:
                idx=mem._index(row);conf.append(float(mem.p1[idx] if v+1==mem.top1[idx] else mem.p2[idx] if v+1==mem.top2[idx] else mem._per_residual(idx)))
            else:conf.append(1. if v is not None else 0.)
        memtimes.append(time.perf_counter()-t)
        for q,v,c in zip(qs,pred,conf):
            prompt=b.make_prompt(ev,(q['context'],q['subject'],q['relation']),v,cfg);rows.append((torch.tensor(prompt,dtype=torch.long),torch.tensor(int(q['target']),dtype=torch.long),torch.tensor(c,dtype=torch.float32),{'episode':ep,'target':int(q['target']),'memory_prediction':None if v is None else int(v)}))
        meta.append({'state_bytes':mem.state_bytes_estimate() if mem is not None else 0,'retrieval_accuracy':np.mean([int(v==q['target']) for v,q in zip(pred,qs)]) if method!='direct' else None})
    return rows,{'state_bytes':float(np.mean([x['state_bytes'] for x in meta])),'memory_accuracy':float(np.mean([x['retrieval_accuracy'] for x in meta if x['retrieval_accuracy'] is not None])) if method!='direct' else None,'memory_seconds_per_episode':float(np.mean(memtimes))}
def loader(rows,cfg,shuffle,seed):
    x=torch.stack([r[0] for r in rows]);y=torch.stack([r[1] for r in rows]);c=torch.stack([r[2] for r in rows]);return DataLoader(TensorDataset(x,y,c),batch_size=cfg['batch_size'],shuffle=shuffle,generator=torch.Generator().manual_seed(seed))
def evaluate(model,rows,cfg,seed):
    model.eval();ok=0;preds=[];losses=[];t=time.perf_counter()
    with torch.no_grad():
        for x,y,c in loader(rows,cfg,False,seed):
            logits=model(x,c)[:,-1];p=logits.argmax(-1);ok+=int((p==y).sum());preds.extend(p.tolist());losses.extend(nn.functional.cross_entropy(logits,y,reduction='none').tolist())
    return {'accuracy':ok/len(rows),'answer_nll':float(np.mean(losses)),'inference_seconds':time.perf_counter()-t,'predictions':preds}
def fit(cfg,seed,train,valid,mode):
    torch.manual_seed(seed+420000);np.random.seed(seed+420000);model=ConfidenceDecoder(cfg,mode);params=sum(p.numel() for p in model.parameters());opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);best=-1;state=None;t=time.perf_counter()
    for ep in range(cfg['epochs']):
        model.train()
        for x,y,c in loader(train,cfg,True,seed*100+ep):
            opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x,c)[:,-1],y);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        val=evaluate(model,valid,cfg,seed+ep)
        if val['accuracy']>best:best=val['accuracy'];state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state);return model,{'parameters':params,'training_seconds':time.perf_counter()-t,'alpha':float(torch.nn.functional.softplus(model.w0).detach()) if mode=='confidence' else float(model.copy_scale.detach()) if mode=='blind' else None,'confidence_slope':float(model.w1.detach()) if mode=='confidence' else None}
def msd(xs):return {'mean':float(np.mean(xs)),'sd':float(np.std(xs,ddof=1)),'per_seed':list(map(float,xs))}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_brn_confidence_copy_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text());torch.set_num_threads(cfg['torch_threads'])
    conditions={'direct':('direct','none'),'last_write_copy':('last_write','blind'),'brn_plain':('brn','none'),'brn_global_copy':('brn','blind'),'brn_confidence_copy':('brn','confidence')};out={'config':cfg,'started_utc':datetime.now(timezone.utc).isoformat(),'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'device':'cpu'},'runs':[],'pairs':[]}
    for seed in cfg['seeds']:
        cache={};metas={}
        for memtype in ('direct','last_write','brn'):
            cache[memtype]={};metas[memtype]={}
            for split,off,ne,nq in [('train',0,cfg['train_episodes'],cfg['train_queries_per_episode']),('validation',100000,cfg['validation_episodes'],cfg['train_queries_per_episode']),('test',200000,cfg['test_episodes'],cfg['test_queries_per_episode'])]:cache[memtype][split],metas[memtype][split]=data_split(cfg,seed,off,ne,nq,memtype)
        scores={}
        for cond,(memtype,mode) in conditions.items():
            model,meta=fit(cfg,seed,cache[memtype]['train'],cache[memtype]['validation'],mode);test=evaluate(model,cache[memtype]['test'],cfg,seed+1);run={'seed':seed,'condition':cond,**meta,'memory':metas[memtype]['test'],'test':test};out['runs'].append(run);scores[cond]=test['accuracy'];print(f"seed {seed} {cond} {test['accuracy']:.3f} alpha={meta['alpha']}",flush=True)
        out['pairs'].append({'seed':seed,**scores,'brn_conf_minus_brn_global':scores['brn_confidence_copy']-scores['brn_global_copy'],'brn_conf_minus_last_write':scores['brn_confidence_copy']-scores['last_write_copy'],'brn_global_minus_brn_plain':scores['brn_global_copy']-scores['brn_plain']})
    out['summary']={c:{'accuracy':msd([r['test']['accuracy'] for r in out['runs'] if r['condition']==c]),'parameters':next(r['parameters'] for r in out['runs'] if r['condition']==c),'training_seconds_mean':float(np.mean([r['training_seconds'] for r in out['runs'] if r['condition']==c])),'alpha_mean':float(np.mean([r['alpha'] for r in out['runs'] if r['condition']==c and r['alpha'] is not None])) if c in ('brn_global_copy','brn_confidence_copy','last_write_copy') else None,'slope_mean':float(np.mean([r['confidence_slope'] for r in out['runs'] if r['condition']==c and r['confidence_slope'] is not None])) if c=='brn_confidence_copy' else None} for c in conditions}
    out['paired']={k:msd([p[k] for p in out['pairs']]) for k in ('brn_conf_minus_brn_global','brn_conf_minus_last_write','brn_global_minus_brn_plain')};criterion=cfg['criterion'];out['criterion_met']=bool(out['paired']['brn_conf_minus_brn_global']['mean']>=criterion['min_mean_gain'] and sum(x>0 for x in out['paired']['brn_conf_minus_brn_global']['per_seed'])>=criterion['min_wins_vs_global'] and out['paired']['brn_conf_minus_last_write']['mean']>=criterion['min_mean_gain'] and sum(x>0 for x in out['paired']['brn_conf_minus_last_write']['per_seed'])>=criterion['min_wins_vs_last_write']);out['completed_utc']=datetime.now(timezone.utc).isoformat()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');stem=f"{cfg['experiment_id']}_{stamp}";raw=ROOT/'results/raw'/f'{stem}.json';raw.write_text(json.dumps(out,indent=2));print(json.dumps({'raw':str(raw.relative_to(ROOT)),'criterion':out['criterion_met'],'summary':out['summary'],'paired':out['paired']},indent=2))
if __name__=='__main__':main()
