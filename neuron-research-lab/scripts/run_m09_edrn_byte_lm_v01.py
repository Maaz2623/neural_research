"""Matched byte-level language and relational-memory integration experiment.

The model learns next-byte prediction on Tiny Shakespeare and controlled
relational dialogue. Retrieved text values bias byte logits only in answer
spans; ordinary prose bytes receive no memory route. All events consumed by
memory are predicted by the learned parser.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, platform, random, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import psutil
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
EXP='M09-BRN-BYTE-LM-V01'

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
txt=load_module('m09_text_relation_memory_v01',ROOT/'scripts/run_m09_brn_text_relation_memory_v01.py')
edrn=load_module('m09_edrn_memory_v02',ROOT/'architectures/experimental/event_driven_relational_v02.py')

def configure_parser_augmentation(cfg):
    """Optional training-only structural paraphrases for parser transfer tests."""
    if cfg.get('parser_augmentation')!='balanced_role_paraphrases_v1':return
    txt.FACT_PARSER_TRAIN=txt.FACT_PARSER_TRAIN+[
        lambda c,s,r,v:f"record {s}; {r} equals {v}; location {c}.",
        lambda c,s,r,v:f"at {c}, {s} has {v} filed under {r}.",
        lambda c,s,r,v:f"{c} file: {s} / {r} / {v}.",
        lambda c,s,r,v:f"subject {s}; context {c}; property {r}; recorded value {v}.",
    ]
    txt.QUERY_PARSER_TRAIN=txt.QUERY_PARSER_TRAIN+[
        lambda c,s,r:f"in {c}, find the {r} linked to {s}.",
        lambda c,s,r:f"read {r} from the {c} record for {s}.",
        lambda c,s,r:f"which value for {s} is filed under {r} in {c}?",
        lambda c,s,r:f"in {c}, what is listed for {s} as {r}?",
    ]

class ByteGRU(nn.Module):
    def __init__(self,hidden,gate):
        super().__init__();self.emb=nn.Embedding(257,hidden,padding_idx=0);self.rnn=nn.GRU(hidden,hidden,batch_first=True);self.head=nn.Linear(hidden,256);self.gate=gate
        if gate=='global':self.copy_scale=nn.Parameter(torch.tensor(0.0))
        elif gate=='confidence':self.w0=nn.Parameter(torch.tensor(-.905));self.w1=nn.Parameter(torch.tensor(0.0))
    def route(self,logits,hints=None,confidence=None):
        if hints is not None and self.gate!='none':
            valid=hints>=0;hot=F.one_hot(hints.clamp_min(0),256).to(logits.dtype)
            if self.gate=='global':alpha=self.copy_scale.expand(logits.shape[0])
            else:
                c=confidence.clamp(1e-4,1.-1e-4);lc=torch.log(c)-torch.log1p(-c);alpha=F.softplus(self.w0+self.w1*lc)
            if logits.ndim==3:alpha=alpha[:,None]
            logits=logits+hot*(valid.to(logits.dtype)*alpha).unsqueeze(-1)
        return logits
    def forward(self,x,hints=None,confidence=None):
        z,_=self.rnn(self.emb(x));return self.route(self.head(z),hints,confidence)

def value_text(v):
    ri=int(v)//16;vi=int(v)%16
    return txt.VALUES[ri][vi]

def answer_bytes(value):return list(value_text(value).encode('utf-8')+b'\n')

def make_memory(condition,cfg):
    if condition=='last_write':return txt.base.LastWriteRelationalMemory()
    if condition in ('edrn_v04_global','edrn_v04_stability_confidence'):return edrn.EventDrivenRelationalNeuronV04(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg.get('edrn_support_threshold',2),cfg.get('edrn_evidence_window',512))
    return txt.base.AdaptiveSparseBayesianRelationalNeuronV11(cfg['contexts'],cfg['subjects'],cfg['relations'],cfg['values'],cfg['revision_probability'],.275,.002)

def parser_predictions(parser,texts,vocab):
    preds=txt.base.parse_neural_batch(parser,texts,vocab,torch.device('cpu'))
    return preds

def memory_confidence(mem,pred,key):
    if pred is None:return 0.0
    if not hasattr(mem,'top1'):return 1.0
    idx=mem._index({'context':key[0],'subject':key[1],'relation':key[2]})
    if pred+1==mem.top1[idx]:return float(mem.p1[idx])
    if pred+1==mem.top2[idx]:return float(mem.p2[idx])
    return float(mem._per_residual(idx))

def edrn_stability_confidence(mem,step_index,key):
    """Heuristic confidence: unresolved live revision halves trust in stable value."""
    idx=(key[0]*mem.subjects+key[1])*mem.relations+key[2]
    live_candidate=bool(mem.candidate[idx]) and step_index-mem.last_step[idx]<=mem.evidence_window
    return 0.5 if live_candidate else 1.0

def prepare_episodes(parser,vocab,cfg,seed,count,offset,heldout,condition):
    conditions=condition if isinstance(condition,(tuple,list)) else (condition,)
    rows_by={name:[] for name in conditions};field_ok=field_total=0;retrieve_ok={name:0 for name in conditions};retrieve_total={name:0 for name in conditions};state={name:[] for name in conditions};parser_s=[];memory_s={name:[] for name in conditions}
    for epi in range(count):
        events,queries=txt.generate_episode(cfg,seed+offset,epi,cfg['noise_rates']);all_events=events+queries
        texts=[txt.utterance(e,None,random.Random(seed*1009+epi+i),heldout) for i,e in enumerate(all_events)]
        t0=time.perf_counter();preds=parser_predictions(parser,texts,vocab);parser_s.append(time.perf_counter()-t0)
        labels=[txt.base.labels(e) for e in all_events]
        for pred,label,event in zip(preds,labels,all_events):
            n=4 if event['kind']=='observe' else 3;field_ok+=sum(int(a==b) for a,b in zip(pred[:n],label[:n]));field_total+=n
        events_n=len(events)
        for name in conditions:
            mem=None;t0=time.perf_counter()
            if name!='direct':
                mem=make_memory(name,cfg)
                for i,p in enumerate(preds[:events_n]):
                    ev={'kind':'observe','context':int(p[0]),'subject':int(p[1]),'relation':int(p[2]),'value':int(p[3])}
                    mem.observe(ev) if name=='last_write' else mem.step(ev,i)
                state[name].append(mem.state_bytes_estimate())
            for qi,(q,pred) in enumerate(zip(queries,preds[events_n:])):
                key=(int(pred[0]),int(pred[1]),int(pred[2]));mv=None;conf=0.
                if mem is not None:
                    qe={'kind':'query','context':key[0],'subject':key[1],'relation':key[2]}
                    mv=mem.query(qe) if name=='last_write' else mem.step(qe,events_n+qi)
                    if name=='last_write':conf=1.0 if mv is not None else 0.
                    elif name=='edrn_v04_stability_confidence':conf=edrn_stability_confidence(mem,events_n+qi,key) if mv is not None else 0.
                    else:conf=memory_confidence(mem,mv,key)
                    retrieve_ok[name]+=int(mv==q['target']);retrieve_total[name]+=1
                prompt=(texts[events_n+qi]+' answer: ').encode('utf-8')
                rows_by[name].append({'prompt':prompt,'target':answer_bytes(q['target']),'hint':answer_bytes(mv) if mv is not None else [],'target_value':int(q['target']),'memory_value':-1 if mv is None else int(mv),'confidence':float(conf),'episode':epi,'query':qi})
            memory_s[name].append(time.perf_counter()-t0)
    stats_by={}
    for name in conditions:
        stats_by[name]={'parser_field_accuracy':field_ok/max(1,field_total),'memory_retrieval_accuracy':retrieve_ok[name]/max(1,retrieve_total[name]) if retrieve_total[name] else None,'state_bytes':float(np.mean(state[name])) if state[name] else 0.,'parser_seconds_per_episode':float(np.mean(parser_s)),'memory_seconds_per_episode':float(np.mean(memory_s[name]))}
    return rows_by,stats_by

def pack_rows(rows,indices):
    chosen=[rows[int(i)] for i in indices];length=max(len(r['prompt'])+len(r['target']) for r in chosen)
    x=torch.zeros((len(chosen),length-1),dtype=torch.long);y=torch.full((len(chosen),length-1),-100,dtype=torch.long);h=torch.full_like(y,-1);c=torch.zeros(len(chosen));mask=torch.zeros_like(y,dtype=torch.bool)
    for b,r in enumerate(chosen):
        seq=list(r['prompt'])+r['target'];n=len(seq);x[b,:n-1]=torch.tensor(seq[:-1],dtype=torch.long)+1;y[b,:n-1]=torch.tensor(seq[1:],dtype=torch.long);c[b]=r['confidence']
        start=len(r['prompt'])-1
        for j,token in enumerate(r['hint']):
            pos=start+j
            if 0<=pos<n-1:h[b,pos]=token
        mask[b,start:n-1]=True
    return x,y,h,c,mask,chosen

def byte_batch(data,cfg,generator):
    L=cfg['context_length'];starts=torch.randint(0,len(data)-L-1,(cfg['batch_size'],),generator=generator)
    seq=torch.stack([data[int(i):int(i)+L] for i in starts]);return seq[:,:-1]+1,seq[:,1:]

def batch_loss(model,x,y,hints=None,conf=None,mask=None):
    logits=model(x,hints,conf)
    if mask is not None:
        yy=y.clone();yy[~mask]=-100
        return F.cross_entropy(logits.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
    return F.cross_entropy(logits.reshape(-1,256),y.reshape(-1))

def shakespeare_eval(model,valid,cfg,seed):
    model.eval();g=torch.Generator().manual_seed(seed+900000);losses=[];correct=total=0
    with torch.no_grad():
        for _ in range(cfg['eval_batches']):
            x,y=byte_batch(valid,cfg,g);logits=model(x);losses.append(F.cross_entropy(logits.reshape(-1,256),y.reshape(-1)).item());pred=logits.argmax(-1);correct+=int((pred==y).sum());total+=y.numel()
    return float(np.mean(losses)),correct/max(1,total)

def qa_eval(model,rows,condition,cfg,seed):
    model.eval();nll=[];correct=token_total=0;start_t=time.perf_counter()
    with torch.no_grad():
        for start in range(0,len(rows),cfg['batch_size']):
            ids=list(range(start,min(start+cfg['batch_size'],len(rows))));x,y,h,c,m,chosen=pack_rows(rows,ids)
            active=(condition!='direct');logits=model(x,h if active else None,c if active else None)
            losses=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1),reduction='none').reshape_as(y)
            for bi,r in enumerate(chosen):
                a=len(r['prompt'])-1;b=a+len(r['target']);nll.append(float(losses[bi,a:b].mean()));pred=logits[bi,a:b].argmax(-1).tolist();correct+=sum(int(p==t) for p,t in zip(pred,r['target']));token_total+=len(r['target'])
        exact=candidate_exact_accuracy(model,rows,condition,cfg['batch_size'])
    seconds=time.perf_counter()-start_t
    return {'answer_byte_nll':float(np.mean(nll)),'answer_byte_perplexity':math.exp(float(np.mean(nll))),'answer_byte_accuracy':correct/max(1,token_total),'exact_answer_accuracy':exact,'seconds':seconds,'queries_per_second':len(rows)/max(seconds,1e-9)}

def candidate_exact_accuracy(model,rows,condition,batch_size):
    """Length-normalized candidate log-likelihood with prompt state shared per query."""
    hits=total=0;device=next(model.parameters()).device
    candidates=[answer_bytes(i) for i in range(48)];max_answer=max(map(len,candidates))
    for start in range(0,len(rows),batch_size):
        rr=rows[start:start+batch_size];B=len(rr);lens=[len(r['prompt']) for r in rr];width=max(lens)
        px=torch.zeros((B,width),dtype=torch.long,device=device)
        for i,r in enumerate(rr):px[i,:lens[i]]=torch.tensor(list(r['prompt']),device=device)+1
        packed=pack_padded_sequence(model.emb(px),lens,batch_first=True,enforce_sorted=False)
        out_packed,h0=model.rnn(packed);out,_=pad_packed_sequence(out_packed,batch_first=True,total_length=width)
        pos=torch.tensor(lens,device=device)-1;batch=torch.arange(B,device=device)
        logits=model.head(out[batch,pos]).repeat_interleave(48,dim=0)
        hidden=h0.repeat_interleave(48,dim=1)
        targets=torch.zeros((B,48,max_answer),dtype=torch.long,device=device);lengths=[]
        for i in range(B):
            for j,cand in enumerate(candidates):targets[i,j,:len(cand)]=torch.tensor(cand,device=device)
        targets=targets.reshape(B*48,max_answer)
        for i in range(B):lengths.extend([len(candidates[j]) for j in range(48)])
        lengths_t=torch.tensor(lengths,device=device);scores=torch.zeros(B*48,device=device);conf=torch.tensor([r['confidence'] for r in rr],device=device).repeat_interleave(48)
        hint_rows=[r['hint'] for r in rr for _ in range(48)]
        for step in range(max_answer):
            hints=torch.tensor([h[step] if step<len(h) else -1 for h in hint_rows],device=device)
            routed=model.route(logits,hints if condition!='direct' else None,conf if condition!='direct' else None)
            lp=F.log_softmax(routed,dim=-1);active=lengths_t>step;token=targets[:,step]
            scores+=lp.gather(1,token[:,None]).squeeze(1)*active
            if step+1<max_answer:
                emb=model.emb(token.add(1)).unsqueeze(1);out_step,hidden=model.rnn(emb,hidden);logits=model.head(out_step[:,0])
        scores=(scores/lengths_t.clamp_min(1)).reshape(B,48)
        pred=scores.argmax(dim=1).tolist();hits+=sum(int(p==r['target_value']) for p,r in zip(pred,rr));total+=B
    return hits/max(1,total)

def train_condition(condition,cfg,seed,train_rows,valid_rows,train_bytes,valid_bytes,parser_params,parser_time):
    torch.manual_seed(seed+990000);gate={'direct':'none','last_write':'global','brn_global':'global','brn_confidence':'confidence','edrn_v04_global':'global','edrn_v04_stability_confidence':'confidence'}[condition]
    model=ByteGRU(cfg['hidden_size'],gate);params=sum(p.numel() for p in model.parameters());opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);g=torch.Generator().manual_seed(seed+110000)
    rss=psutil.Process().memory_info().rss;peak=rss;t0=time.perf_counter();nbytes=0
    for step in range(cfg['steps']):
        idx=torch.randint(0,len(train_rows),(cfg['batch_size'],),generator=g);x,y,h,c,mask,_=pack_rows(train_rows,idx)
        active=condition!='direct';opt.zero_grad(set_to_none=True);lqa=batch_loss(model,x,y,h if active else None,c if active else None,mask);lqa.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();nbytes+=int(mask.sum())
        xb,yb=byte_batch(train_bytes,cfg,g);opt.zero_grad(set_to_none=True);ltext=batch_loss(model,xb,yb);ltext.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();nbytes+=yb.numel()
        if step%25==0:peak=max(peak,psutil.Process().memory_info().rss)
    train_s=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss)
    text_nll,text_acc=shakespeare_eval(model,valid_bytes,cfg,seed);qa=qa_eval(model,valid_rows,condition,cfg,seed)
    ckdir=ROOT/'checkpoints'/cfg.get('_run_exp',EXP)/cfg['_stamp'];ckdir.mkdir(parents=True,exist_ok=True);torch.save({'model':model.state_dict(),'seed':seed,'condition':condition,'config':cfg},ckdir/f'{condition}_seed_{seed}.pt')
    gate_out={'copy_scale':float(model.copy_scale.detach()) if gate=='global' else None,'w0':float(model.w0.detach()) if gate=='confidence' else None,'w1':float(model.w1.detach()) if gate=='confidence' else None}
    return {'condition':condition,'seed':seed,'decoder_parameters':params,'parser_parameters':parser_params,'total_trainable_parameters':params+parser_params,'training_seconds':train_s,'parser_training_seconds':parser_time,'train_target_bytes':nbytes,'peak_rss_bytes':peak,'shakespeare_validation_nll':text_nll,'shakespeare_validation_perplexity':math.exp(text_nll),'shakespeare_byte_accuracy':text_acc,'qa':qa,'gate':gate_out}

def stats(xs):
    if not xs:return {'mean':None,'sd':None,'per_seed':[]}
    return {'mean':float(np.mean(xs)),'sd':float(np.std(xs,ddof=1)) if len(xs)>1 else 0.,'per_seed':[float(x) for x in xs]}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true',help='Run a tiny plumbing check; results are not benchmark evidence.');ap.add_argument('--config',default='experiment_configs/m09_brn_byte_lm_v01.json');args=ap.parse_args()
    config_path=Path(args.config);config_path=config_path if config_path.is_absolute() else ROOT/config_path
    cfg=json.loads(config_path.read_text(encoding='utf-8-sig'));txtcfg=json.loads((ROOT/cfg['text_config']).read_text(encoding='utf-8-sig'))
    domain_path=ROOT/cfg.get('domain_spec',cfg['text_config']);domain=json.loads(domain_path.read_text(encoding='utf-8-sig'))
    run_exp=cfg.get('experiment_id',EXP)
    if args.pilot:
        run_exp=run_exp+'-PILOT';cfg.update({'seeds':[62003],'train_parser_examples':256,'parser_epochs':1,'train_episodes':1,'validation_episodes':1,'test_episodes':1,'steps':2,'batch_size':4,'candidate_batch_size':64,'eval_batches':1,'updates_per_episode':72})
    cfg['_run_exp']=run_exp;cfg['_config_path']=str(config_path.relative_to(ROOT))
    txt.SUBJECTS[:]=domain['subjects_text'];txt.CONTEXTS[:]=domain['contexts_text'];txt.RELATIONS[:]=domain['relations_text'];txt.VALUES[:]=domain['values_by_relation']
    if cfg.get('heldout_template_variant')=='ledger_v2':
        txt.FACT_HELDOUT=[lambda c,s,r,v:f"ledger entry: {s} | {r} => {v} | site: {c}.",lambda c,s,r,v:f"at site {c}, record for {s} lists {r} as {v}."]
        txt.QUERY_HELDOUT=[lambda c,s,r:f"ledger lookup / site {c} / {s} / {r} ?",lambda c,s,r:f"retrieve the recorded {r} for {s} at site {c}."]
    elif cfg.get('heldout_template_variant')=='fieldnotes_v03':
        txt.FACT_HELDOUT=[lambda c,s,r,v:f"field note [{c}] :: {s} -> {r} = {v}.",lambda c,s,r,v:f"{v} corresponds to {r} for {s} at {c}."]
        txt.QUERY_HELDOUT=[lambda c,s,r:f"from the {c} index, return the {r} belonging to {s}.",lambda c,s,r:f"what entry for {s} is stored under {r} at {c}?"]
    elif cfg.get('heldout_template_variant')=='fieldnotes_v04':
        txt.FACT_HELDOUT=[lambda c,s,r,v:f"{c} docket: {s} // classification {r} — {v}.",lambda c,s,r,v:f"{s} reports {v} as {r} within {c}."]
        txt.QUERY_HELDOUT=[lambda c,s,r:f"{c} index: retrieve {r} linked with {s}.",lambda c,s,r:f"for {s}, what value is registered for {r} at {c}?"]
    configure_parser_augmentation(cfg)
    txt.configure_base()
    torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1)
    corpus=(ROOT/cfg['shakespeare_dataset']).read_bytes();split=int(.9*len(corpus));train_bytes=torch.tensor(list(corpus[:split]),dtype=torch.long);valid_bytes=torch.tensor(list(corpus[split:]),dtype=torch.long)
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');cfg['_stamp']=stamp;vocab=txt.make_vocab(domain);conditions=('direct','last_write','brn_global','brn_confidence','edrn_v04_global','edrn_v04_stability_confidence');records=[];paired=[];parser_records=[]
    for seed in cfg['seeds']:
        parser,parser_time,losses,_=txt.base.train_parser({**domain,'train_parser_examples':cfg['train_parser_examples'],'parser_epochs':cfg['parser_epochs'],'batch_size':cfg['parser_batch_size'],'learning_rate':cfg['parser_learning_rate']},vocab,seed,torch.device('cpu'));parser_params=sum(p.numel() for p in parser.parameters());parser_records.append({'seed':seed,'parameters':parser_params,'training_seconds':parser_time,'losses':losses})
        splits={};splitstats={}
        for splitname,count,offset,heldout in [('train',cfg['train_episodes'],0,False),('validation',cfg['validation_episodes'],100000,True),('test',cfg['test_episodes'],200000,True)]:
            splits[splitname],splitstats[splitname]=prepare_episodes(parser,vocab,cfg,seed,count,offset,heldout,conditions)
        seed_records=[]
        for condition in conditions:
            rec=train_condition(condition,cfg,seed,splits['train'][condition],splits['test'][condition],train_bytes,valid_bytes,parser_params,parser_time);rec['parser_field_accuracy']=splitstats['test'][condition]['parser_field_accuracy'];rec['memory_retrieval_accuracy']=splitstats['test'][condition]['memory_retrieval_accuracy'];rec['memory_state_bytes']=splitstats['test'][condition]['state_bytes'];rec['parser_seconds_per_episode']=splitstats['test'][condition]['parser_seconds_per_episode'];rec['memory_seconds_per_episode']=splitstats['test'][condition]['memory_seconds_per_episode'];records.append(rec);seed_records.append(rec)
            print(json.dumps({k:v for k,v in rec.items() if k!='gate'}),flush=True)
        by={r['condition']:r for r in seed_records};paired.append({'seed':seed,'confidence_minus_global':by['brn_confidence']['qa']['exact_answer_accuracy']-by['brn_global']['qa']['exact_answer_accuracy'],'confidence_minus_lastwrite':by['brn_confidence']['qa']['exact_answer_accuracy']-by['last_write']['qa']['exact_answer_accuracy'],'confidence_minus_direct':by['brn_confidence']['qa']['exact_answer_accuracy']-by['direct']['qa']['exact_answer_accuracy'],'confidence_minus_global_nll':by['brn_global']['qa']['answer_byte_nll']-by['brn_confidence']['qa']['answer_byte_nll'],'edrn_minus_confidence':by['edrn_v04_global']['qa']['exact_answer_accuracy']-by['brn_confidence']['qa']['exact_answer_accuracy'],'edrn_minus_brn_global':by['edrn_v04_global']['qa']['exact_answer_accuracy']-by['brn_global']['qa']['exact_answer_accuracy'],'edrn_minus_lastwrite':by['edrn_v04_global']['qa']['exact_answer_accuracy']-by['last_write']['qa']['exact_answer_accuracy'],'edrn_minus_direct':by['edrn_v04_global']['qa']['exact_answer_accuracy']-by['direct']['qa']['exact_answer_accuracy'],'edrn_stability_minus_edrn_global':by['edrn_v04_stability_confidence']['qa']['exact_answer_accuracy']-by['edrn_v04_global']['qa']['exact_answer_accuracy'],'edrn_stability_minus_brn_confidence':by['edrn_v04_stability_confidence']['qa']['exact_answer_accuracy']-by['brn_confidence']['qa']['exact_answer_accuracy']})
        partial_dir=ROOT/'results/raw';partial_dir.mkdir(parents=True,exist_ok=True)
        partial={'experiment_id':run_exp,'timestamp':stamp,'completed_seeds':[x['seed'] for x in parser_records],'config':cfg,'parser_runs':parser_records,'runs':records,'paired':paired}
        (partial_dir/f'{run_exp}_PARTIAL_{stamp}.json').write_text(json.dumps(partial,indent=2),encoding='utf-8')
        print(f"completed seed {seed}; partial results saved",flush=True)
    summary={}
    for condition in conditions:
        rr=[r for r in records if r['condition']==condition]
        summary[condition]={
            'answer_byte_accuracy':stats([r['qa']['answer_byte_accuracy'] for r in rr]),'exact_answer_accuracy':stats([r['qa']['exact_answer_accuracy'] for r in rr]),'answer_byte_nll':stats([r['qa']['answer_byte_nll'] for r in rr]),'answer_byte_perplexity':stats([r['qa']['answer_byte_perplexity'] for r in rr]),
            'shakespeare_nll':stats([r['shakespeare_validation_nll'] for r in rr]),'shakespeare_perplexity':stats([r['shakespeare_validation_perplexity'] for r in rr]),'shakespeare_byte_accuracy':stats([r['shakespeare_byte_accuracy'] for r in rr]),
            'training_seconds':stats([r['training_seconds'] for r in rr]),'peak_rss_bytes':stats([r['peak_rss_bytes'] for r in rr]),'total_parameters':rr[0]['total_trainable_parameters'],'memory_state_bytes':stats([r['memory_state_bytes'] for r in rr]),'parser_accuracy':stats([r['parser_field_accuracy'] for r in rr]),'memory_retrieval_accuracy':stats([r['memory_retrieval_accuracy'] for r in rr if r['memory_retrieval_accuracy'] is not None]),'decoder_inference_seconds':stats([r['qa']['seconds'] for r in rr])}
    pg=stats([x['confidence_minus_global'] for x in paired]);edpg=stats([x['edrn_minus_confidence'] for x in paired]);threshold=cfg['success_thresholds'];criterion=bool(pg['mean']>=threshold['min_gain_over_brn_global'] and sum(x>0 for x in pg['per_seed'])>=threshold['min_positive_seeds'] and summary['brn_confidence']['parser_accuracy']['mean']>=threshold['min_parser_accuracy'])
    edrn_gate=bool(edpg['mean']>=-cfg['edrn_noninferiority_margin'] and summary['edrn_v04_global']['memory_state_bytes']['mean']<summary['brn_confidence']['memory_state_bytes']['mean'] and summary['brn_confidence']['parser_accuracy']['mean']>=threshold['min_parser_accuracy'])
    stpg=stats([x['edrn_stability_minus_edrn_global'] for x in paired]);stability_wins=sum(x>0 for x in stpg['per_seed']);run_lookup={c:{r['seed']:r for r in records if r['condition']==c} for c in conditions};ppl_ratios=[run_lookup['edrn_v04_stability_confidence'][seed]['shakespeare_validation_perplexity']/run_lookup['edrn_v04_global'][seed]['shakespeare_validation_perplexity'] for seed in sorted(run_lookup['edrn_v04_stability_confidence'])]
    stability_criterion=bool(stpg['mean']>0 and stability_wins>=4 and np.mean(ppl_ratios)<=1.02 and summary['edrn_v04_stability_confidence']['parser_accuracy']['mean']>=threshold['min_parser_accuracy'])
    out={'experiment_id':run_exp,'timestamp':stamp,'config':cfg,'pilot_only':bool(args.pilot),'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'logical_cpus':8,'threads':cfg['cpu_threads'],'device':'cpu'},'dataset':{'path':cfg['shakespeare_dataset'],'domain_spec':str(domain_path.relative_to(ROOT)),'bytes':len(corpus),'train_bytes':split,'validation_bytes':len(corpus)-split,'split':cfg['shakespeare_split'],'task':'same Tiny Shakespeare stream plus parser-derived controlled relational QA; QA and prose metrics remain separate'},'parser_runs':parser_records,'runs':records,'paired':paired,'summary':summary,'criterion_met':False if args.pilot else criterion,'edrn_noninferiority_gate_met':False if args.pilot else edrn_gate,'edrn_stability_confidence_criterion_met':False if args.pilot else stability_criterion,'edrn_stability_confidence_perplexity_ratio_mean':float(np.mean(ppl_ratios))}
    rawdir=ROOT/'results/raw';rawdir.mkdir(parents=True,exist_ok=True);rawpath=rawdir/f'{run_exp}_{stamp}.json';rawpath.write_text(json.dumps(out,indent=2),encoding='utf-8')
    write_report(out,rawpath)
    print('RAW_RESULT='+str(rawpath),flush=True)

def write_report(out,rawpath):
    exp=out['experiment_id'];stamp=out['timestamp'];stem=f'{exp}_{stamp}';S=out['summary'];conds=('direct','last_write','brn_global','brn_confidence','edrn_v04_global','edrn_v04_stability_confidence')
    rows=[]
    for c in conds:
        s=S[c];rows.append(f"| {c.replace('_',' ')} | {s['exact_answer_accuracy']['mean']:.3f} ± {s['exact_answer_accuracy']['sd']:.3f} | {s['answer_byte_accuracy']['mean']:.3f} | {s['answer_byte_nll']['mean']:.3f} | {s['shakespeare_perplexity']['mean']:.2f} ± {s['shakespeare_perplexity']['sd']:.2f} | {s['total_parameters']:,} | {s['training_seconds']['mean']:.1f} | {s['peak_rss_bytes']['mean']/1e6:.1f} | {s['memory_state_bytes']['mean']:.0f} |")
    diffs=[]
    for label,key in [('confidence minus BRN global','confidence_minus_global'),('confidence minus last-write','confidence_minus_lastwrite'),('confidence minus no-memory','confidence_minus_direct'),('EDRN V0.4 minus confidence BRN','edrn_minus_confidence'),('EDRN V0.4 minus BRN global','edrn_minus_brn_global'),('EDRN V0.4 minus last-write','edrn_minus_lastwrite'),('EDRN V0.4 minus no-memory','edrn_minus_direct'),('EDRN stability-confidence minus EDRN global','edrn_stability_minus_edrn_global'),('EDRN stability-confidence minus BRN confidence','edrn_stability_minus_brn_confidence')]:
        vals=[p[key] for p in out['paired']];mean=float(np.mean(vals));sd=float(np.std(vals,ddof=1));wins=sum(v>0 for v in vals)
        diffs.append(f"- **{label}:** {mean*100:+.2f} ± {sd*100:.2f} percentage points; positive on {wins}/{len(vals)} seeds; per-seed `{[round(v*100,2) for v in vals]}`")
    diffs='\n'.join(diffs)
    lookup={c:{r['seed']:r for r in out['runs'] if r['condition']==c} for c in conds}
    prose_delta=[lookup['brn_confidence'][seed]['shakespeare_validation_perplexity']-lookup['brn_global'][seed]['shakespeare_validation_perplexity'] for seed in sorted(lookup['brn_confidence'])]
    prose_sd=float(np.std(prose_delta,ddof=1)) if len(prose_delta)>1 else 0.0
    bars='';top=84;scale=260
    for i,c in enumerate(conds):
        s=S[c]['exact_answer_accuracy'];x=115+i*165;h=s['mean']*scale;bars+=f'<rect x="{x}" y="{top+scale-h:.1f}" width="72" height="{h:.1f}" fill="{["#597c98","#c77942","#286c88","#6d5c9c","#3f8c6b","#d18a28"][i]}"/><text x="{x-25}" y="{top+scale+22}" font-size="9">{c.replace("_"," ")}</text><text x="{x+12}" y="{top+scale-h-8}" font-size="12">{s["mean"]*100:.1f}%</text>'
    graph=ROOT/'results/plots'/f'{stem}.svg';graph.parent.mkdir(parents=True,exist_ok=True);graph.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1170" height="430"><rect width="100%" height="100%" fill="white"/><text x="24" y="30" font-size="20">Relational memory routes in a byte decoder</text><text x="20" y="200" font-size="12" transform="rotate(-90 20 200)">Exact candidate answer selection</text><line x1="90" y1="{top+scale}" x2="1130" y2="{top+scale}" stroke="#444"/>{bars}<text x="24" y="405" font-size="12">Five paired seeds; held-out templates; ± sample SD in report. Shakespeare perplexity reported separately.</text></svg>',encoding='utf-8')
    report=f'''# {exp} — byte decoder and relational memory integration

- **Research question:** Does a state-derived stability-confidence hint improve EDRN V0.4 memory routing in a causal byte decoder, compared with EDRN's binary/global route, BRN, last-write, and no-memory controls?
- **Hypothesis:** Event confirmation may offer a compact memory with useful retrieval, but single-stream revisions and noise may reduce its answer quality. BRN confidence routing is retained as the strongest prior reference.
- **Predeclared criterion:** {out['config']['primary_success_criterion']}
- **Seeds:** {out['config']['seeds']}; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch ({out['config']['steps']} paired updates; CPU PyTorch {out['environment']['torch']}, {out['config']['cpu_threads']} threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as its answer bytes. At answer positions, a learned scalar or confidence-conditioned logit bias is applied to the retrieved candidate byte. No memory route is used for ordinary Shakespeare bytes.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar/confidence gate; EDRN V0.4 + global scalar; EDRN V0.4 + learned decoder gate conditioned on a state-derived stability hint (1.0 with no live pending revision, 0.5 with a live pending revision; 0 when no value is available). This two-level confidence is a hand-designed uncertainty proxy, not a calibrated probability.
- **Evaluation split:** chronological 90/10 Tiny Shakespeare bytes; generated held-out question templates and fresh episodes for controlled QA. Fact domain: `{out['config'].get('fact_domain','default')}`; text lexicon: `{out['config'].get('domain_spec','default')}`; held-out template variant: `{out['config'].get('heldout_template_variant','original')}`. Exact answer selection ranks all 48 candidate strings by length-normalized causal byte log-likelihood. Metrics are separated because the synthetic QA and prose streams test different capabilities.

## Results (mean ± sample SD across seeds)

| Condition | Exact answer selection | QA byte accuracy | QA byte NLL | Shakespeare byte perplexity | Total params | Train s/seed | Sampled training RSS MB | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Five-seed answer-byte comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)

## Paired effects

{diffs}

BRN confidence replication criterion met: **{out['criterion_met']}**. The prior EDRN-global non-inferiority gate against BRN confidence: **{out['edrn_noninferiority_gate_met']}**. New EDRN stability-confidence criterion met: **{out.get('edrn_stability_confidence_criterion_met', False)}** (mean paired gain {np.mean([p['edrn_stability_minus_edrn_global'] for p in out['paired']])*100:+.2f} pp, positive on {sum(p['edrn_stability_minus_edrn_global']>0 for p in out['paired'])}/{len(out['paired'])} seeds; mean prose-perplexity ratio vs EDRN-global {out.get('edrn_stability_confidence_perplexity_ratio_mean',float('nan')):.3f}; parser threshold {S['edrn_v04_stability_confidence']['parser_accuracy']['mean']*100:.2f}%). BRN retrieved the correct relation value on {S['brn_confidence']['memory_retrieval_accuracy']['mean']*100:.2f}% of test queries. EDRN global and stability-confidence routes use identical memory retrievals; the gain tests decoder routing from a pending-revision signal.

Confidence routing's estimated state was {S['brn_confidence']['memory_state_bytes']['mean']:.0f} B vs {S['last_write']['memory_state_bytes']['mean']:.0f} B for last-write. Confidence decoder training averaged {S['brn_confidence']['training_seconds']['mean']:.1f} s/seed vs {S['brn_global']['training_seconds']['mean']:.1f} s for BRN-global; candidate-ranking inference averaged {S['brn_confidence']['decoder_inference_seconds']['mean']:.2f} s/test set vs {S['brn_global']['decoder_inference_seconds']['mean']:.2f} s. There is no total speed win. RSS is process RSS sampled periodically during decoder training, not a per-model isolated peak. Parser training averaged {np.mean([p['training_seconds'] for p in out['parser_runs']]):.1f} s/seed and was common to all conditions.

Shakespeare byte perplexity measures ordinary prose prediction; answer-byte accuracy/NLL and constrained candidate selection measure controlled fact recall. They are separate capabilities. Confidence BRN's prose perplexity was {S['brn_confidence']['shakespeare_perplexity']['mean']:.2f} ± {S['brn_confidence']['shakespeare_perplexity']['sd']:.2f}; its paired difference from BRN-global was {np.mean(prose_delta):+.3f} ± {prose_sd:.3f}. This descriptive difference is not a preregistered prose-improvement claim. This is evidence for memory-assisted answer generation in a closed-vocabulary synthetic setting, not unrestricted generation, general language understanding, or overall LM superiority. The historical Tiny Shakespeare baseline used smaller decoders and a different target-byte budget, so it is context rather than a matched external comparison.

## Reproduction

- Config: `{out['config'].get('_config_path','experiment_configs/m09_brn_byte_lm_v01.json')}`
- Runner: `scripts/run_m09_edrn_byte_lm_v01.py`
- Raw per-seed result: `results/raw/{rawpath.name}`
- Re-run: `.venv\\Scripts\\python.exe scripts\\run_m09_edrn_byte_lm_v01.py --config {out['config'].get('_config_path','experiment_configs/m09_edrn_byte_lm_v03.json')}`
'''
    rep=ROOT/'experiments/milestone_08'/f'{stem}.md';rep.write_text(report,encoding='utf-8')
    board=ROOT/'results/leaderboard'/((('brn_byte_lm_'+exp.lower().replace('-','_')+'.csv') if exp!=EXP else ('brn_byte_lm_pilot.csv' if out.get('pilot_only') else 'brn_byte_lm.csv')));board.parent.mkdir(parents=True,exist_ok=True)
    fields=['experiment','condition','qa_answer_byte_accuracy_mean','qa_answer_byte_accuracy_sd','qa_answer_byte_nll','shakespeare_perplexity_mean','shakespeare_perplexity_sd','total_parameters','training_seconds','peak_rss_bytes','memory_state_bytes','parser_accuracy','memory_retrieval_accuracy','decoder_inference_seconds']
    with board.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for c in conds:
            s=out['summary'][c];w.writerow({'experiment':exp,'condition':c,'qa_answer_byte_accuracy_mean':s['answer_byte_accuracy']['mean'],'qa_answer_byte_accuracy_sd':s['answer_byte_accuracy']['sd'],'qa_answer_byte_nll':s['answer_byte_nll']['mean'],'shakespeare_perplexity_mean':s['shakespeare_perplexity']['mean'],'shakespeare_perplexity_sd':s['shakespeare_perplexity']['sd'],'total_parameters':s['total_parameters'],'training_seconds':s['training_seconds']['mean'],'peak_rss_bytes':s['peak_rss_bytes']['mean'],'memory_state_bytes':s['memory_state_bytes']['mean'],'parser_accuracy':s['parser_accuracy']['mean'],'memory_retrieval_accuracy':'' if c=='direct' else s['memory_retrieval_accuracy']['mean'],'decoder_inference_seconds':s['decoder_inference_seconds']['mean']})
    print('REPORT='+str(rep));print('PLOT='+str(graph));print('LEADERBOARD='+str(board))

if __name__=='__main__':main()
