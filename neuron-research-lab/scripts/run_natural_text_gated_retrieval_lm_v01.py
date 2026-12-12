from __future__ import annotations
import argparse,csv,json,math,platform,random,sys,time
from array import array
import gc
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.baselines.pytorch_sequence import RecurrentBaseline,parameter_count
from architectures.experimental.compact_open_address_byte_ngram_v01 import CompactOpenAddressByteNgramV01

class TrainingOnlyNgramIndex:
    key_bytes=None
    def __init__(self,order):self.order=order;self.counts=defaultdict(Counter);self.entries=0
    def build(self,data):
        t=time.perf_counter()
        for pos in range(self.order,len(data)):
            self.counts[tuple(data[pos-self.order:pos])][data[pos]]+=1;self.entries+=1
        return time.perf_counter()-t
    def features(self,positions,stream,exclude_current=False,backoff=False):
        n=len(positions);dist=torch.zeros((n,256));stats=torch.zeros((n,4))
        for j,pos in enumerate(positions):
            pos=int(pos)
            if pos<self.order:continue
            key=tuple(stream[pos-self.order:pos]);counter=self.counts.get(key)
            if not counter:continue
            c=counter.copy()
            if exclude_current:
                observed=int(stream[pos]);c[observed]-=1
                if c[observed]<=0:c.pop(observed,None)
            total=sum(c.values())
            if total<=0:continue
            for b,k in c.items():dist[j,b]=k/total
            probs=torch.tensor(list(c.values()),dtype=torch.float64)/total
            entropy=float(-(probs*probs.log()).sum()/math.log(256)) if len(probs)>1 else 0.
            stats[j]=torch.tensor([math.log1p(total),entropy,max(c.values())/total,1.])
        return dist,stats

class PackedNgramIndex:
    """Exact order-N lookup with 4-byte packed keys and NumPy feature writes."""
    key_bytes=4
    def __init__(self,order):self.order=order;self.counts=defaultdict(Counter);self.entries=0
    def _key(self,data,pos):
        key=0
        for value in data[pos-self.order:pos]:key=(key<<8)|int(value)
        return key
    def build(self,data):
        t=time.perf_counter()
        for pos in range(self.order,len(data)):
            self.counts[self._key(data,pos)][data[pos]]+=1;self.entries+=1
        return time.perf_counter()-t
    def features(self,positions,stream,exclude_current=False,backoff=False):
        n=len(positions);dist=np.zeros((n,256),dtype=np.float32);stats=np.zeros((n,4),dtype=np.float32);log256=math.log(256.)
        for j,pos in enumerate(positions):
            pos=int(pos)
            if pos<self.order:continue
            counter=self.counts.get(self._key(stream,pos))
            if not counter:continue
            observed=int(stream[pos]) if exclude_current else -1
            removed=counter.get(observed,0)>0 if exclude_current else False
            total=sum(counter.values())-int(removed)
            if total<=0:continue
            entropy=0.;top=0
            for byte,count in counter.items():
                count-=int(removed and byte==observed)
                if count<=0:continue
                prob=count/total;dist[j,byte]=prob;top=max(top,count)
                if count!=total:entropy-=prob*math.log(prob)/log256
            stats[j]=[math.log1p(total),entropy,top/total,1.]
        return torch.from_numpy(dist),torch.from_numpy(stats)

class PackedBackoffNgramIndex(PackedNgramIndex):
    """Use shorter contexts only when exact order-N evidence is unavailable."""
    def __init__(self,order,min_backoff_order=1):
        if min_backoff_order<1 or min_backoff_order>=order:raise ValueError('min_backoff_order must be between 1 and order-1')
        super().__init__(order);self.min_backoff_order=min_backoff_order;self.short_counts={n:defaultdict(Counter) for n in range(min_backoff_order,order)};self.last_backoff_hits=0
    def _key_n(self,data,pos,n):
        key=0
        for value in data[pos-n:pos]:key=(key<<8)|int(value)
        return key
    def build(self,data):
        t=time.perf_counter()
        for pos in range(1,len(data)):
            if pos>=self.order:self.counts[self._key(data,pos)][data[pos]]+=1;self.entries+=1
            for n in range(self.min_backoff_order,min(self.order,pos+1)):self.short_counts[n][self._key_n(data,pos,n)][data[pos]]+=1
        return time.perf_counter()-t
    def features(self,positions,stream,exclude_current=False,backoff=False):
        npos=len(positions);dist=np.zeros((npos,256),dtype=np.float32);stats=np.zeros((npos,4),dtype=np.float32);log256=math.log(256.);backoff_hits=0
        for j,pos in enumerate(positions):
            pos=int(pos)
            if pos<self.order:continue
            observed=int(stream[pos]) if exclude_current else -1
            counter=self.counts.get(self._key(stream,pos));total=0
            if counter:total=sum(counter.values())-int(exclude_current and counter.get(observed,0)>0)
            if backoff and total<=0:
                counter=None
                for n in range(self.order-1,self.min_backoff_order-1,-1):
                    candidate=self.short_counts[n].get(self._key_n(stream,pos,n))
                    if not candidate:continue
                    candidate_total=sum(candidate.values())-int(exclude_current and candidate.get(observed,0)>0)
                    if candidate_total>0:counter=candidate;total=candidate_total;backoff_hits+=1;break
            if not counter or total<=0:continue
            removed=exclude_current and counter.get(observed,0)>0;entropy=0.;top=0
            for byte,count in counter.items():
                count-=int(removed and byte==observed)
                if count<=0:continue
                prob=count/total;dist[j,byte]=prob;top=max(top,count)
                if count!=total:entropy-=prob*math.log(prob)/log256
            stats[j]=[math.log1p(total),entropy,top/total,1.]
        self.last_backoff_hits=backoff_hits
        return torch.from_numpy(dist),torch.from_numpy(stats)

class PackedFlatBackoffIndex:
    """Variable-order index with packed key→offset maps and flat byte/count arrays."""
    key_bytes=4
    def __init__(self,order,min_backoff_order=1):
        if min_backoff_order<1 or min_backoff_order>=order:raise ValueError('min_backoff_order must be between 1 and order-1')
        self.order=order;self.min_backoff_order=min_backoff_order;self.tables={n:{} for n in range(min_backoff_order,order+1)};self.labels=bytearray();self.count_values=array('I');self.entries=0;self.last_backoff_hits=0;self.counts=self.tables[order];self.short_counts={n:self.tables[n] for n in range(min_backoff_order,order)}
    def _key(self,data,pos,n):
        key=0
        for value in data[pos-n:pos]:key=(key<<8)|int(value)
        return key
    def build(self,data):
        t=time.perf_counter();building={n:defaultdict(Counter) for n in self.tables}
        for pos in range(1,len(data)):
            value=data[pos]
            for n in self.tables:
                if pos>=n:building[n][self._key(data,pos,n)][value]+=1
            if pos>=self.order:self.entries+=1
        for n,contexts in building.items():
            table=self.tables[n]
            for key,counter in contexts.items():
                start=len(self.labels);total=sum(counter.values())
                for byte,count in counter.items():self.labels.append(byte);self.count_values.append(count)
                table[key]=(start,len(counter),total)
        del building;gc.collect()
        return time.perf_counter()-t
    @property
    def estimated_payload_bytes(self):
        maps=sum(len(table)*(64+self.key_bytes+24) for table in self.tables.values())
        return maps+len(self.labels)+len(self.count_values)*self.count_values.itemsize
    def features(self,positions,stream,exclude_current=False,backoff=False):
        npos=len(positions);dist=np.zeros((npos,256),dtype=np.float32);stats=np.zeros((npos,4),dtype=np.float32);log256=math.log(256.);backoff_hits=0
        for j,pos in enumerate(positions):
            pos=int(pos)
            if pos<self.order:continue
            observed=int(stream[pos]) if exclude_current else -1
            meta=None;start=length=stored_total=target_count=0;selected_order=self.order
            candidate_orders=range(self.order,self.min_backoff_order-1,-1) if backoff else (self.order,)
            for n in candidate_orders:
                candidate=self.tables[n].get(self._key(stream,pos,n))
                if candidate is None:continue
                cstart,clength,ctotal=candidate;ctarget=0
                if exclude_current:
                    for idx in range(cstart,cstart+clength):
                        if self.labels[idx]==observed:ctarget=self.count_values[idx];break
                if ctotal-int(ctarget>0)<=0:continue
                meta=candidate;start,length,stored_total,target_count=cstart,clength,ctotal,ctarget;selected_order=n;break
            if meta is None:continue
            if selected_order<self.order:backoff_hits+=1
            removed=int(target_count>0);total=stored_total-removed
            entropy=0.;top=0
            for idx in range(start,start+length):
                byte=self.labels[idx];count=self.count_values[idx]-int(removed and byte==observed)
                if count<=0:continue
                prob=count/total;dist[j,byte]=prob;top=max(top,count)
                if count!=total:entropy-=prob*math.log(prob)/log256
            stats[j]=[math.log1p(total),entropy,top/total,1.]
        self.last_backoff_hits=backoff_hits
        return torch.from_numpy(dist),torch.from_numpy(stats)

class PackedFlatBackoffIndexV02(PackedFlatBackoffIndex):
    """Build one context order at a time and store each table value as one packed integer."""
    def build(self,data):
        t=time.perf_counter();self.entries=0
        self.labels=bytearray();self.count_values=array('I')
        for n in self.tables:
            contexts=defaultdict(Counter)
            for pos in range(n,len(data)):
                contexts[self._key(data,pos,n)][data[pos]]+=1
            table=self.tables[n]
            for key,counter in contexts.items():
                start=len(self.labels);total=sum(counter.values());length=len(counter)
                for byte,count in counter.items():self.labels.append(byte);self.count_values.append(count)
                table[key]=(start<<41)|(length<<32)|total
            if n==self.order:self.entries=sum(sum(counter.values()) for counter in contexts.values())
            del contexts;gc.collect()
        return time.perf_counter()-t
    @property
    def estimated_payload_bytes(self):
        maps=sum(len(table)*(64+self.key_bytes+36) for table in self.tables.values())
        return maps+len(self.labels)+len(self.count_values)*self.count_values.itemsize
    def features(self,positions,stream,exclude_current=False,backoff=False):
        npos=len(positions);dist=np.zeros((npos,256),dtype=np.float32);stats=np.zeros((npos,4),dtype=np.float32);log256=math.log(256.);backoff_hits=0
        candidate_orders=range(self.order,self.min_backoff_order-1,-1) if backoff else (self.order,)
        for j,pos in enumerate(positions):
            pos=int(pos)
            if pos<self.order:continue
            observed=int(stream[pos]) if exclude_current else -1
            selected=None;selected_order=self.order
            for n in candidate_orders:
                packed=self.tables[n].get(self._key(stream,pos,n))
                if packed is None:continue
                start=packed>>41;length=(packed>>32)&511;stored_total=packed&0xffffffff;target_count=0
                if exclude_current:
                    for idx in range(start,start+length):
                        if self.labels[idx]==observed:target_count=self.count_values[idx];break
                if stored_total-int(target_count>0)<=0:continue
                selected=(start,length,stored_total,target_count);selected_order=n;break
            if selected is None:continue
            start,length,stored_total,target_count=selected
            if selected_order<self.order:backoff_hits+=1
            removed=int(target_count>0);total=stored_total-removed;entropy=0.;top=0
            for idx in range(start,start+length):
                byte=self.labels[idx];count=self.count_values[idx]-int(removed and byte==observed)
                if count<=0:continue
                prob=count/total;dist[j,byte]=prob;top=max(top,count)
                if count!=total:entropy-=prob*math.log(prob)/log256
            stats[j]=[math.log1p(total),entropy,top/total,1.]
        self.last_backoff_hits=backoff_hits
        return torch.from_numpy(dist),torch.from_numpy(stats)

class PackedFlatBackoffIndexV03(PackedFlatBackoffIndexV02):
    """V02 plus cached entropy/top-1 share for no-exclusion inference lookups."""
    def build(self,data):
        elapsed=super().build(data);self.cached_stats={n:{} for n in self.tables}
        log256=math.log(256.)
        for n,table in self.tables.items():
            cache=self.cached_stats[n]
            for key,packed in table.items():
                start=packed>>41;length=(packed>>32)&511;total=packed&0xffffffff
                entropy=0.;top=0
                for idx in range(start,start+length):
                    count=self.count_values[idx];prob=count/total;top=max(top,count)
                    if count!=total:entropy-=prob*math.log(prob)/log256
                cache[key]=(entropy,top/total)
        return elapsed
    @property
    def estimated_payload_bytes(self):
        return super().estimated_payload_bytes+sum(len(t)*48 for t in self.cached_stats.values())
    def features(self,positions,stream,exclude_current=False,backoff=False):
        if exclude_current:
            return super().features(positions,stream,exclude_current=True,backoff=backoff)
        npos=len(positions);dist=np.zeros((npos,256),dtype=np.float32);stats=np.zeros((npos,4),dtype=np.float32);backoff_hits=0
        candidate_orders=range(self.order,self.min_backoff_order-1,-1) if backoff else (self.order,)
        for j,pos in enumerate(positions):
            pos=int(pos)
            if pos<self.order:continue
            selected=None;selected_order=self.order;selected_key=0
            for n in candidate_orders:
                key=self._key(stream,pos,n);packed=self.tables[n].get(key)
                if packed is not None:
                    selected=(packed>>41,(packed>>32)&511,packed&0xffffffff);selected_order=n;selected_key=key;break
            if selected is None:continue
            start,length,total=selected
            if selected_order<self.order:backoff_hits+=1
            for idx in range(start,start+length):dist[j,self.labels[idx]]=self.count_values[idx]/total
            entropy,top_share=self.cached_stats[selected_order][selected_key]
            stats[j]=[math.log1p(total),entropy,top_share,1.]
        self.last_backoff_hits=backoff_hits
        return torch.from_numpy(dist),torch.from_numpy(stats)

class RetrievalGRU(nn.Module):
    def __init__(self,hidden,route,gate_hidden,fixed_mix):
        super().__init__();self.backbone=RecurrentBaseline(256,hidden,cell='gru');self.route=route;self.fixed_mix=fixed_mix
        self.gate=nn.Sequential(nn.Linear(hidden+4,gate_hidden),nn.Tanh(),nn.Linear(gate_hidden,1)) if route in ('gru_learned_quality_gate','gru_learned_backoff_quality_gate') else None
        self.transfer_gate=None
    def forward(self,x,memdist=None,memstats=None):
        h,_=self.backbone.recurrent(self.backbone.embedding(x));logits=self.backbone.output(h);p_lm=logits.softmax(-1)
        if self.route=='gru_no_retrieval':return p_lm,None
        has=memstats[...,3:4]
        if self.route.startswith('gru_fixed_retrieval_mix') or self.route.startswith('gru_backoff_retrieval_mix'):
            suffix=self.route.rsplit('_',1)[-1];mix=(int(suffix)/100.0) if suffix.isdigit() else self.fixed_mix
            alpha=mix*has
        elif self.route=='gru_transferred_reliability_gate':
            reliability_features=torch.cat([memstats[...,:3],memstats[...,4:5]],dim=-1)
            z=(reliability_features-self.transfer_gate['mean'])/self.transfer_gate['scale']
            alpha=torch.sigmoid((z*self.transfer_gate['coef']).sum(-1,keepdim=True)+self.transfer_gate['intercept'])*has
        else:alpha=self.gate(torch.cat([h,memstats],-1)).sigmoid()*has
        p= (1-alpha)*p_lm + alpha*memdist
        return p,alpha

def windows(data,starts,context):
    # Keep input/target lengths equal for the final partial evaluation window.
    pairs=[]
    for start in starts:
        start=int(start);n=min(context-1,len(data)-start-1)
        pairs.append((torch.tensor(data[start:start+n],dtype=torch.long),torch.tensor(data[start+1:start+1+n],dtype=torch.long)))
    return torch.stack([pair[0] for pair in pairs]),torch.stack([pair[1] for pair in pairs])

def measure(model,route,data,stream,offset,index,cfg):
    model.eval();loss_sum=0.;correct=total=0;backoff_hits=0;sec0=time.perf_counter();starts=list(range(0,max(1,len(data)-1),cfg['context_length']-1))[:cfg['eval_batches']];retrieved=0;retrieval_correct=0;gate_sum=gate_present_sum=0.;gate_present_n=0
    with torch.no_grad():
        for st in starts:
            x,y=windows(data,[st],cfg['context_length']);target=y[0]
            if route=='gru_no_retrieval':d=s=None
            else:
                positions=[offset+st+j+1 for j in range(y.shape[1])]
                d,s=index.features(positions,stream,exclude_current=False,backoff=(route.startswith('gru_backoff_') or route.startswith('gru_learned_backoff_') or route=='gru_transferred_reliability_gate'));backoff_hits+=getattr(index,'last_backoff_hits',0)
                if route=='gru_transferred_reliability_gate':s=torch.cat([s,torch.tensor(index.last_selected_orders,dtype=torch.float32)[:,None]/4.],dim=1)
                d=d[None,:,:];s=s[None,:,:]
            p,alpha=model(x,d,s)
            loss_sum+=float(-p[0,torch.arange(len(target)),target].clamp_min(1e-9).log().sum());correct+=int((p[0].argmax(-1)==target).sum());total+=len(target)
            if route!='gru_no_retrieval':
                has=s[0,:,3].bool();retrieved+=int(has.sum())
                if bool(has.any()):retrieval_correct+=int((d[0,has].argmax(-1)==target[has]).sum())
                gate=alpha[0,:,0];gate_sum+=float(gate.sum());gate_present_sum+=float(gate[has].sum());gate_present_n+=int(has.sum())
    elapsed=time.perf_counter()-sec0;nll=loss_sum/max(1,total)
    return {'validation_nll':nll,'validation_ppl':math.exp(nll),'byte_accuracy':correct/max(1,total),'inference_seconds':elapsed,'bytes_per_second':total/max(elapsed,1e-9),'evaluated_bytes':total,'retrieval_coverage':retrieved/max(1,total),'backoff_usage':backoff_hits/max(1,total),'retrieval_top1_accuracy':retrieval_correct/max(1,retrieved),'mean_retrieval_gate':gate_sum/max(1,total),'mean_gate_when_available':gate_present_sum/max(1,gate_present_n)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/natural_text_gated_retrieval_lm_v01.json');args=ap.parse_args();cp=Path(args.config);cp=cp if cp.is_absolute() else ROOT/cp;cfg=json.loads(cp.read_text(encoding='utf-8-sig'))
    route_names=set(cfg['routes'])
    comparison_keys=set()
    for a,b in cfg.get('paired_comparisons',[]):
      if a not in route_names or b not in route_names: raise ValueError(f'Paired comparison references a missing route: {a}, {b}')
      comparison_keys.add(f'{a}_minus_{b}_nll')
    primary_key=cfg.get('primary_comparison_key','gru_learned_quality_gate_minus_gru_no_retrieval_nll')
    if primary_key not in comparison_keys: raise ValueError(f'Primary comparison {primary_key!r} must appear in paired_comparisons before training starts')
    torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1)
    raw=(ROOT/cfg['dataset']).read_bytes();cut=int(cfg['split_fraction']*len(raw));train=list(raw[:cut]);valid=list(raw[cut:]);stream=train+valid
    process=psutil.Process();rss_before_index=process.memory_info().rss;index_impl=cfg.get('index_implementation');index_cls=CompactOpenAddressByteNgramV01 if index_impl=='compact_open_backoff_v01' else (PackedFlatBackoffIndexV03 if index_impl=='packed_flat_backoff_v03' else (PackedFlatBackoffIndexV02 if index_impl=='packed_flat_backoff_v02' else (PackedFlatBackoffIndex if index_impl=='packed_flat_backoff_v01' else (PackedBackoffNgramIndex if index_impl=='packed_backoff_v01' else (PackedNgramIndex if index_impl=='packed_v01' else TrainingOnlyNgramIndex)))));index=index_cls(cfg['ngram_order'],cfg.get('backoff_min_order',1)) if index_impl in ('packed_backoff_v01','packed_flat_backoff_v01','packed_flat_backoff_v02','packed_flat_backoff_v03','compact_open_backoff_v01') else index_cls(cfg['ngram_order']);index_s=index.build(train);rss_after_index=process.memory_info().rss;index_rss_delta=max(0,rss_after_index-rss_before_index);records=[];key_bytes=index.key_bytes if index.key_bytes is not None else cfg['ngram_order']*8;index_bytes=index.estimated_payload_bytes if hasattr(index,'estimated_payload_bytes') else sum(64+key_bytes+len(v)*32 for v in index.counts.values())
    if hasattr(index,'short_counts') and not hasattr(index,'estimated_payload_bytes'):index_bytes+=sum(64+key_bytes+len(v)*32 for table in index.short_counts.values() for v in table.values())
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');cfg['_stamp']=stamp;cfg['_config_path']=str(cp.relative_to(ROOT))
    for seed in cfg['seeds']:
      # Paired batches and initial states across routes.
      for route in cfg['routes']:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);model=RetrievalGRU(cfg['hidden_size'],route,cfg['gate_hidden'],cfg['fixed_mix'])
        if route=='gru_transferred_reliability_gate':
          rp=cfg['transferred_reliability'];model.transfer_gate={k:torch.tensor(rp[k],dtype=torch.float32) for k in ('mean','scale','coef')};model.transfer_gate['intercept']=float(rp['intercept'])
        params=parameter_count(model);opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);g=torch.Generator().manual_seed(seed+77);peak=process.memory_info().rss;t0=time.perf_counter()
        for step in range(cfg['steps']):
          starts=torch.randint(0,len(train)-cfg['context_length']-1,(cfg['batch_size'],),generator=g);x,y=windows(train,starts,cfg['context_length'])
          if route=='gru_no_retrieval':mem=stats=None
          else:
            flat=[]
            for st in starts.tolist():flat.extend([st+j+1 for j in range(y.shape[1])])
            md,ms=index.features(flat,train,exclude_current=True,backoff=(route.startswith('gru_backoff_') or route.startswith('gru_learned_backoff_') or route=='gru_transferred_reliability_gate'))
            if route=='gru_transferred_reliability_gate':ms=torch.cat([ms,torch.tensor(index.last_selected_orders,dtype=torch.float32)[:,None]/4.],dim=1)
            mem=md.reshape(cfg['batch_size'],y.shape[1],256);stats=ms.reshape(cfg['batch_size'],y.shape[1],ms.shape[1])
          probs,alpha=model(x,mem,stats);loss=F.nll_loss(probs.clamp_min(1e-9).log().reshape(-1,256),y.reshape(-1));opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
          if step%25==0:peak=max(peak,process.memory_info().rss)
        train_s=time.perf_counter()-t0;peak=max(peak,process.memory_info().rss);metrics=measure(model,route,valid,stream,len(train),index,cfg)
        rec={'seed':seed,'condition':route,'parameters':params,'training_seconds':train_s,'peak_rss_bytes':peak,'index_build_seconds':index_s if route!='gru_no_retrieval' else 0.,'index_observations':index.entries if route!='gru_no_retrieval' else 0,'index_unique_contexts':len(index.counts) if route!='gru_no_retrieval' else 0,'index_estimated_bytes':index_bytes if route!='gru_no_retrieval' else 0,'index_rss_delta_bytes':index_rss_delta if route!='gru_no_retrieval' else 0,**metrics};records.append(rec);print(json.dumps(rec),flush=True)
        ck=ROOT/'checkpoints'/cfg['experiment_id']/stamp;ck.mkdir(parents=True,exist_ok=True);torch.save({'model':model.state_dict(),'config':cfg,'seed':seed,'route':route},ck/f'{route}_seed_{seed}.pt')
    summary={}
    for name in cfg['routes']:
      rr=[r for r in records if r['condition']==name];summary[name]={k:{'mean':float(np.mean([r[k] for r in rr])),'sd':float(np.std([r[k] for r in rr],ddof=1)),'per_seed':[r[k] for r in rr]} for k in ['validation_nll','validation_ppl','byte_accuracy','training_seconds','inference_seconds','bytes_per_second','peak_rss_bytes','index_build_seconds','index_observations','index_unique_contexts','index_estimated_bytes','index_rss_delta_bytes','retrieval_coverage','backoff_usage','retrieval_top1_accuracy','mean_retrieval_gate','mean_gate_when_available']};summary[name]['parameters']=rr[0]['parameters']
    lookup={(r['condition'],r['seed']):r for r in records};paired=[]
    for seed in cfg['seeds']:
      row={'seed':seed}
      for a,b in cfg.get('paired_comparisons',[('gru_learned_quality_gate','gru_no_retrieval'),('gru_fixed_retrieval_mix','gru_no_retrieval'),('gru_learned_quality_gate','gru_fixed_retrieval_mix')]):row[f'{a}_minus_{b}_nll']=lookup[(a,seed)]['validation_nll']-lookup[(b,seed)]['validation_nll']
      paired.append(row)
    effects={k:{'mean':float(np.mean([x[k] for x in paired])),'sd':float(np.std([x[k] for x in paired],ddof=1)),'per_seed':[x[k] for x in paired]} for k in paired[0] if k!='seed'}
    short_contexts=sum(len(table) for table in getattr(index,'short_counts',{}).values());payload={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':cfg['cpu_threads'],'device':'cpu'},'dataset':{'path':cfg['dataset'],'bytes':len(raw),'train_bytes':len(train),'validation_bytes':len(valid),'chronological_split_fraction':cfg['split_fraction'],'memory_index_training_only':True,'training_lookup_excludes_current_target_occurrence':True,'validation_lookup_is_causal':True,'index_ngram_order':cfg['ngram_order'],'index_implementation':cfg.get('index_implementation','tuple_counter_v01')},'memory_index':{'observations':index.entries,'unique_contexts':len(index.counts),'shorter_order_unique_contexts':short_contexts,'estimated_payload_bytes':index_bytes,'measured_rss_delta_bytes':index_rss_delta,'build_seconds':index_s},'runs':records,'summary':summary,'paired':paired,'paired_effects':effects};rawpath=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";rawpath.parent.mkdir(parents=True,exist_ok=True);rawpath.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    names=cfg['routes'];seed_count=len(cfg['seeds']);colors=['#64748b','#2563eb','#0f766e','#10b981'];W,H=800,430;left,right,top,bottom=80,35,60,80;ch=H-top-bottom;mx=max(x['validation_nll']['mean']+x['validation_nll']['sd'] for x in summary.values())*1.15;bars=[]
    for i,n in enumerate(names):
      s=summary[n]['validation_nll'];x=left+(i+.5)*(W-left-right)/len(names);y=top+ch*(1-s['mean']/mx);bh=ch*s['mean']/mx;er=ch*s['sd']/mx;bars.append(f'<rect x="{x-65}" y="{y:.1f}" width="130" height="{bh:.1f}" fill="{colors[i]}"/><line x1="{x}" x2="{x}" y1="{y-er}" y2="{y+er}" stroke="#111" stroke-width="2"/><text x="{x}" y="{y-9}" text-anchor="middle" font-size="13">{s["mean"]:.3f}</text><text x="{x}" y="{H-bottom+20}" text-anchor="middle" font-size="11">{n.replace("_"," ")}</text>')
    dataset_label=Path(cfg['dataset']).stem
    grid=''.join(f'<line x1="{left}" x2="{W-right}" y1="{top+ch*j/4}" y2="{top+ch*j/4}" stroke="#e5e7eb"/><text x="{left-8}" y="{top+ch*j/4+4}" text-anchor="end" font-size="11">{mx*(1-j/4):.2f}</text>' for j in range(5));plot=ROOT/'results/plots'/f"{cfg['experiment_id']}_{stamp}.svg";plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="30" text-anchor="middle" font-size="19">{dataset_label} validation NLL (mean ± SD, {seed_count} seeds)</text>{grid}{"".join(bars)}</svg>',encoding='utf-8')
    def fmt(n):return f"| {n} | {summary[n]['validation_nll']['mean']:.4f} ± {summary[n]['validation_nll']['sd']:.4f} | {summary[n]['validation_ppl']['mean']:.2f} ± {summary[n]['validation_ppl']['sd']:.2f} | {summary[n]['byte_accuracy']['mean']*100:.2f}% | {summary[n]['retrieval_coverage']['mean']*100:.1f}% | {summary[n]['backoff_usage']['mean']*100:.2f}% | {summary[n]['retrieval_top1_accuracy']['mean']*100:.1f}% | {summary[n]['mean_gate_when_available']['mean']:.3f} | {summary[n]['parameters']} | {summary[n]['training_seconds']['mean']:.2f} | {summary[n]['bytes_per_second']['mean']:.1f} | {summary[n]['index_rss_delta_bytes']['mean']/1e6:.2f} |"
    primary=cfg.get('primary_comparison_key','gru_learned_quality_gate_minus_gru_no_retrieval_nll');delta=effects[primary];criterion=delta['mean']<=-float(cfg.get('primary_min_gain',0.0)) and sum(x<0 for x in delta['per_seed'])>=int(cfg.get('primary_min_negative_seeds',2))
    report=ROOT/'experiments/milestone_08'/f"{cfg['experiment_id']}_{stamp}.md";report.parent.mkdir(parents=True,exist_ok=True);report.write_text(f'''# {cfg['experiment_id']}\n\n- Date/time: {stamp}; seeds {cfg['seeds']}; Python {sys.version.split()[0]}, PyTorch {torch.__version__}, NumPy {np.__version__}; CPU-only, {cfg['cpu_threads']} threads.\n- **Question:** {cfg.get('research_question', 'Can causal byte-context retrieval improve a small recurrent language model?')}\n- **Data:** `{cfg['dataset']}` UTF-8 bytes, chronological {cfg['split_fraction']:.0%}/{1-cfg['split_fraction']:.0%} train/validation. Index uses training split only. At training positions, the current target occurrence is subtracted; validation prefixes use only causal history and training-index entries.\n- **Models:** same GRU backbone (hidden {cfg['hidden_size']}) and optimizer/update schedule ({cfg['steps']} steps, batch {cfg['batch_size']}, context {cfg['context_length']}, lr {cfg['learning_rate']}). Routes: {', '.join(names)}.\n- **Index:** order-{cfg['ngram_order']} byte context; {index.entries:,} training observations, {len(index.counts):,} unique contexts; measured process RSS increased {index_rss_delta/1e6:.2f} MB during index build; build {index_s:.2f}s. RSS delta includes allocator effects.\n\n## Results (mean ± sample SD, {len(cfg['seeds'])} seeds)\n\n| Route | Validation NLL nats/byte | Perplexity | Byte accuracy | Retrieval coverage | Memory top-1 accuracy | Mean gate on hits | Parameters | Train s | Validation bytes/s | Index RSS delta MB |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n{chr(10).join(fmt(n) for n in names)}\n\n![Validation NLL comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{cfg['experiment_id']}_{stamp}.svg)\n\n## Paired NLL effects\n\n{chr(10).join(f"- {k}: {v['mean']:+.5f} ± {v['sd']:.5f} nats/byte; per-seed {[round(x,5) for x in v['per_seed']]}" for k,v in effects.items())}\n\nPrimary paired NLL contrast `{primary}`: {delta['mean']:+.5f} ± {delta['sd']:.5f}; lower is better. Predeclared criterion met: **{criterion}**. This is a small-scale language-model screen; no claim of general language ability is made.\n\n## Interpretation and limitations\n\nThe learned gate consumes `h_t` and retrieval statistics; it does not see the validation target. Training lookups exclude the current target observation to prevent a trivial copy. Validation uses a training-only index, so it cannot retrieve later validation bytes. Report retrieval coverage, memory top-1 accuracy, and learned gate strength on matches. Index RSS delta and inference lookup costs are reported separately from neural parameter count. The exact {cfg['ngram_order']}-byte context is brittle under spelling/context changes and the corpus is small. Compare all measured routes and account for external index construction, RAM, and lookup time before considering the result an efficiency improvement.\n\n## Reproduction\n\nConfig `{cfg['_config_path']}`; runner `scripts/run_natural_text_gated_retrieval_lm_v01.py`; raw `results/raw/{cfg['experiment_id']}_{stamp}.json`.\n''',encoding='utf-8')
    report_text=report.read_text(encoding='utf-8')
    report_text=report_text.replace('| Retrieval coverage | Memory top-1 accuracy |','| Retrieval coverage | Backoff usage | Memory top-1 accuracy |')
    report_text=report_text.replace('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    report_text=report_text.replace('unique contexts; measured process RSS',f'exact-order contexts and {short_contexts:,} additional shorter-order contexts; measured process RSS')
    report.write_text(report_text,encoding='utf-8')
    board=ROOT/'results/leaderboard/natural_text_gated_retrieval_lm_v01.csv';board.parent.mkdir(parents=True,exist_ok=True)
    with board.open('a',newline='',encoding='utf-8') as f:
      w=csv.DictWriter(f,fieldnames=['experiment','route','nll_mean','nll_sd','ppl_mean','accuracy_mean','retrieval_coverage','backoff_usage','retrieval_top1_accuracy','mean_gate_when_available','parameters','training_seconds','inference_seconds','bytes_per_second','index_rss_delta_bytes','index_estimated_bytes'])
      if board.stat().st_size==0:w.writeheader()
      for n in names:w.writerow({'experiment':cfg['experiment_id'],'route':n,'nll_mean':summary[n]['validation_nll']['mean'],'nll_sd':summary[n]['validation_nll']['sd'],'ppl_mean':summary[n]['validation_ppl']['mean'],'accuracy_mean':summary[n]['byte_accuracy']['mean'],'retrieval_coverage':summary[n]['retrieval_coverage']['mean'],'backoff_usage':summary[n]['backoff_usage']['mean'],'retrieval_top1_accuracy':summary[n]['retrieval_top1_accuracy']['mean'],'mean_gate_when_available':summary[n]['mean_gate_when_available']['mean'],'parameters':summary[n]['parameters'],'training_seconds':summary[n]['training_seconds']['mean'],'inference_seconds':summary[n]['inference_seconds']['mean'],'bytes_per_second':summary[n]['bytes_per_second']['mean'],'index_rss_delta_bytes':summary[n]['index_rss_delta_bytes']['mean'],'index_estimated_bytes':summary[n]['index_estimated_bytes']['mean']})
    print('REPORT='+str(report));print('RAW='+str(rawpath));print('PLOT='+str(plot));print('LEADERBOARD='+str(board));print('GATE='+str(criterion))
if __name__=='__main__':main()
