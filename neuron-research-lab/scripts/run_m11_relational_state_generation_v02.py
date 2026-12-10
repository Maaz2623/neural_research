"""M11 V02: persistent relational-context byte generation, no answer-byte hints."""
from __future__ import annotations
import argparse, csv, difflib, importlib.util, json, math, platform, random, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import psutil
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('m10_runner',ROOT/'scripts/run_m10_edrn_free_byte_generation_v01.py')
m10=importlib.util.module_from_spec(spec);spec.loader.exec_module(m10)

class RelationalStateByteGRU(nn.Module):
    """A value embedding conditions recurrence through its initial state."""
    def __init__(self,hidden,route):
        super().__init__()
        self.emb=nn.Embedding(257,hidden,padding_idx=0)
        self.rnn=nn.GRU(hidden*2,hidden,batch_first=True)
        self.head=nn.Linear(hidden,256)
        self.value_embedding=nn.Embedding(49,hidden,padding_idx=0)
        self.value_projection=nn.Linear(hidden,hidden,bias=False)
        self.confidence_projection=nn.Sequential(nn.Linear(3,hidden),nn.Tanh()) if route=='brn_confidence_explicit' else None
        self.route=route

    def encode(self,values,confidence):
        if self.route=='direct':
            scale=torch.zeros_like(confidence)
        elif self.route in ('brn_confidence','brn_confidence_explicit','brn_confidence_late','edrn_v04_stability_confidence'):
            scale=confidence
        else:
            scale=(values>=0).to(confidence.dtype)
        ids=(values+1).clamp(0,48)
        memory=self.value_embedding(ids)*scale[:,None]
        if self.route=='brn_confidence_explicit':
            c=confidence.clamp(0.,1.)
            reliability=torch.stack([c,c.square(),(values>=0).to(c.dtype)],dim=-1)
            return torch.tanh(self.value_projection(memory)+self.confidence_projection(reliability))
        return torch.tanh(self.value_projection(memory))

    def forward(self,x,values,confidence,memory_mask=None):
        context=self.encode(values,confidence)
        if self.route=='brn_confidence_late':
            active=torch.ones(x.shape,dtype=context.dtype,device=context.device) if memory_mask is None else memory_mask.to(context.dtype)
            injected=context[:,None,:]*active[:,:,None]
        else:
            injected=context[:,None,:].expand(-1,x.shape[1],-1)
        recurrent_input=torch.cat([self.emb(x),injected],dim=-1)
        z,_=self.rnn(recurrent_input)
        return self.head(z)

def batch_rows(rows,indices):
    chosen=[rows[int(i)] for i in indices]
    width=max(len(r['prompt'])+len(r['target']) for r in chosen)
    x=torch.zeros((len(chosen),width-1),dtype=torch.long)
    y=torch.full((len(chosen),width-1),-100,dtype=torch.long)
    mask=torch.zeros_like(y,dtype=torch.bool)
    vals=[];confs=[]
    for b,r in enumerate(chosen):
        seq=list(r['prompt'])+r['target'];n=len(seq)
        x[b,:n-1]=torch.tensor(seq[:-1])+1;y[b,:n-1]=torch.tensor(seq[1:])
        start=len(r['prompt'])-1;mask[b,start:n-1]=True
        vals.append(int(r['memory_value']));confs.append(float(r['confidence']))
    return x,y,mask,torch.tensor(vals),torch.tensor(confs),chosen

def text_batch(data,cfg,g):
    length=cfg['context_length'];starts=torch.randint(0,len(data)-length-1,(cfg['batch_size'],),generator=g)
    seq=torch.stack([data[int(i):int(i)+length] for i in starts])
    return seq[:,:-1]+1,seq[:,1:]

def generate(model,rows,cfg):
    model.eval();exact=term=loop=total_bytes=0;sim=[];examples=[];t0=time.perf_counter();n=cfg['batch_size'];cap=cfg['generation_max_bytes']
    with torch.no_grad():
        for start in range(0,len(rows),n):
            rr=rows[start:start+n];B=len(rr);lens=[len(r['prompt']) for r in rr];W=max(lens)
            x=torch.zeros((B,W),dtype=torch.long)
            for i,r in enumerate(rr):x[i,:lens[i]]=torch.tensor(list(r['prompt']))+1
            values=torch.tensor([int(r['memory_value']) for r in rr]);conf=torch.tensor([float(r['confidence']) for r in rr])
            context=model.encode(values,conf);states=[];logits=[]
            for i,L in enumerate(lens):
                if model.route=='brn_confidence_late':
                    state=None
                    if L>1:
                        pre=torch.cat([model.emb(x[i:i+1,:L-1]),torch.zeros((1,L-1,context.shape[-1]))],dim=-1)
                        _,state=model.rnn(pre)
                    last=torch.cat([model.emb(x[i:i+1,L-1:L]),context[i:i+1,None,:]],dim=-1)
                    out,state=model.rnn(last,state)
                else:
                    rel=context[i:i+1,None,:].expand(1,L,-1);inp=torch.cat([model.emb(x[i:i+1,:L]),rel],dim=-1)
                    out,state=model.rnn(inp)
                states.append(state);logits.append(model.head(out[:,-1]))
            h=torch.cat(states,dim=1);logits=torch.cat(logits,0);active=[True]*B;finished=[False]*B;outputs=[bytearray() for _ in rr]
            for step in range(cap):
                token=logits.argmax(-1)
                for i,tok in enumerate(token.tolist()):
                    if not active[i]:continue
                    if tok==10:finished[i]=True;active[i]=False;continue
                    outputs[i].append(tok)
                    if len(outputs[i])>=8 and outputs[i][-4:]==outputs[i][-8:-4]:loop+=1;active[i]=False
                if not any(active):break
                inp=(token+1).unsqueeze(1);rel=context[:,None,:];out,h=model.rnn(torch.cat([model.emb(inp),rel],dim=-1),h);logits=model.head(out[:,0])
            for i,(r,out) in enumerate(zip(rr,outputs)):
                target=bytes(r['target']).decode('utf-8',errors='replace').strip();pred=out.decode('utf-8',errors='replace').strip()
                exact+=int(pred.casefold()==target.casefold());term+=int(finished[i]);total_bytes+=len(out);sim.append(difflib.SequenceMatcher(None,pred.casefold(),target.casefold()).ratio())
                if len(examples)<8:examples.append({'target':target,'generated':pred,'retrieved_value':r['memory_value'],'retrieval_correct':int(r['memory_value'])==int(r['target_value']),'terminated':finished[i]})
    sec=time.perf_counter()-t0
    return {'exact_match':exact/max(1,len(rows)),'char_similarity':float(np.mean(sim)),'termination_rate':term/max(1,len(rows)),'mean_bytes':total_bytes/max(1,len(rows)),'repetition_stops':loop,'seconds':sec,'queries_per_second':len(rows)/max(sec,1e-9),'examples':examples}

def teacher_metrics(model,rows,cfg):
    model.eval();losses=[];tok_ok=tok_n=0;t0=time.perf_counter()
    with torch.no_grad():
        for st in range(0,len(rows),cfg['batch_size']):
            x,y,mask,v,c,chosen=batch_rows(rows,range(st,min(st+cfg['batch_size'],len(rows))))
            logits=model(x,v,c,memory_mask=mask if model.route=='brn_confidence_late' else None);raw=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none',ignore_index=-100).reshape_as(y)
            for i,r in enumerate(chosen):
                a=len(r['prompt'])-1;b=a+len(r['target']);losses.append(float(raw[i,a:b].mean()));pred=logits[i,a:b].argmax(-1);tar=torch.tensor(r['target']);tok_ok+=int((pred==tar).sum());tok_n+=len(tar)
    return {'answer_byte_nll':float(np.mean(losses)),'answer_byte_perplexity':math.exp(float(np.mean(losses))),'byte_accuracy':tok_ok/max(1,tok_n),'seconds':time.perf_counter()-t0}

def train_one(route,cfg,seed,tr,te,train_bytes,valid_bytes):
    torch.manual_seed(seed+810000);model=RelationalStateByteGRU(cfg['hidden_size'],route);params=sum(x.numel() for x in model.parameters());opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);g=torch.Generator().manual_seed(seed+820000)
    process=psutil.Process();peak=process.memory_info().rss;t0=time.perf_counter()
    for step in range(cfg['steps']):
        idx=torch.randint(0,len(tr),(cfg['batch_size'],),generator=g);x,y,mask,v,c,_=batch_rows(tr,idx)
        logits=model(x,v,c,memory_mask=mask if route=='brn_confidence_late' else None);yy=y.clone();yy[~mask]=-100;loss=F.cross_entropy(logits.flatten(0,1),yy.flatten(),ignore_index=-100)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        xt,yt=text_batch(train_bytes,cfg,g);lt=F.cross_entropy(model(xt,torch.full((len(xt),),-1),torch.zeros(len(xt))).flatten(0,1),yt.flatten());opt.zero_grad(set_to_none=True);lt.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%25==0:peak=max(peak,process.memory_info().rss)
    train_sec=time.perf_counter()-t0;peak=max(peak,process.memory_info().rss)
    prose=[]
    model.eval();gtext=torch.Generator().manual_seed(seed+830000)
    with torch.no_grad():
        for _ in range(cfg['eval_batches']):
            xt,yt=text_batch(valid_bytes,cfg,gtext);z=model(xt,torch.full((len(xt),),-1),torch.zeros(len(xt)));prose.append(F.cross_entropy(z.flatten(0,1),yt.flatten()).item())
    qa=teacher_metrics(model,te,cfg);gen=generate(model,te,cfg)
    d=ROOT/'checkpoints'/cfg['_run_exp']/cfg['_stamp'];d.mkdir(parents=True,exist_ok=True);torch.save({'model':model.state_dict(),'config':cfg,'seed':seed,'route':route},d/f'{route}_seed_{seed}.pt')
    return {'condition':route,'seed':seed,'parameters':params,'training_seconds':train_sec,'peak_rss_bytes':peak,'teacher_forced':qa,'generation':gen,'prose_nll':float(np.mean(prose)),'prose_perplexity':math.exp(float(np.mean(prose)))}

def mean_sd(v):return {'mean':float(np.mean(v)),'sd':float(np.std(v,ddof=1)) if len(v)>1 else 0.} if len(v) else {'mean':None,'sd':None}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m11_relational_state_generation_v01.json');ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    cp=Path(args.config);cp=cp if cp.is_absolute() else ROOT/cp;cfg=json.loads(cp.read_text(encoding='utf-8-sig'))
    src=json.loads((ROOT/cfg['source_config']).read_text(encoding='utf-8-sig'));basecfg=src.copy();basecfg.update({'domain_spec':cfg['domain_spec'],'heldout_template_variant':cfg['template_variant'],'seeds':cfg['seeds'],'train_parser_examples':cfg['train_parser_examples'],'parser_epochs':cfg['parser_epochs'],'parser_batch_size':cfg['parser_batch_size'],'parser_learning_rate':cfg['parser_learning_rate'],'train_episodes':cfg['train_episodes'],'validation_episodes':cfg['validation_episodes'],'test_episodes':cfg['test_episodes'],'noise_rates':cfg['noise_rates'],'revision_probability':cfg['revision_probability'],'updates_per_episode':cfg['updates_per_episode'],'parser_augmentation':'balanced_role_paraphrases_v1','_run_exp':cfg['experiment_id']})
    if args.pilot:
        basecfg.update({'seeds':[62003],'train_parser_examples':256,'parser_epochs':1,'train_episodes':1,'validation_episodes':1,'test_episodes':1,'steps':2,'batch_size':4,'eval_batches':1,'updates_per_episode':72})
        cfg.update({'steps':2,'batch_size':4,'eval_batches':1,'experiment_id':cfg['experiment_id']+'-PILOT'})
    for k in ('steps','batch_size','context_length','hidden_size','learning_rate','weight_decay','eval_batches','generation_max_bytes','cpu_threads'):basecfg[k]=cfg[k]
    domain=json.loads((ROOT/cfg['domain_spec']).read_text(encoding='utf-8-sig'));txtcfg=json.loads((ROOT/basecfg['text_config']).read_text(encoding='utf-8-sig'))
    m10.configure_parser_augmentation(basecfg);m10.txt.SUBJECTS[:]=domain['subjects_text'];m10.txt.CONTEXTS[:]=domain['contexts_text'];m10.txt.RELATIONS[:]=domain['relations_text'];m10.txt.VALUES[:]=domain['values_by_relation'];m10.txt.configure_base()
    torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1)
    corpus=(ROOT/basecfg['shakespeare_dataset']).read_bytes();split=int(.9*len(corpus));trbytes=torch.tensor(list(corpus[:split]));vbytes=torch.tensor(list(corpus[split:]));routes=cfg['routes'];records=[];parser_rows=[];paired=[]
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');basecfg['_stamp']=stamp;cfg['_stamp']=stamp;cfg['_run_exp']=cfg['experiment_id'];vocab=m10.txt.make_vocab(domain)
    for seed in basecfg['seeds']:
        parser,pt,pl,_=m10.txt.base.train_parser({**domain,'train_parser_examples':basecfg['train_parser_examples'],'parser_epochs':basecfg['parser_epochs'],'batch_size':basecfg['parser_batch_size'],'learning_rate':basecfg['parser_learning_rate']},vocab,seed,torch.device('cpu'))
        parser_rows.append({'seed':seed,'seconds':pt,'parameters':sum(p.numel() for p in parser.parameters())})
        datasets={};stats={}
        for splitname,count,offset,heldout in [('train',basecfg['train_episodes'],0,False),('test',basecfg['test_episodes'],90000,True)]:
            datasets[splitname],stats[splitname]=m10.prepare_episodes(parser,vocab,basecfg,seed,count,offset,heldout,routes)
        rows_seed=[]
        for route in routes:
            rec=train_one(route,cfg,seed,datasets['train'][route],datasets['test'][route],trbytes,vbytes);rec['parser_accuracy']=stats['test'][route]['parser_field_accuracy'];rec['retrieval_accuracy']=stats['test'][route]['memory_retrieval_accuracy'];rec['memory_state_bytes']=stats['test'][route]['state_bytes'];rec['parser_seconds']=pt;records.append(rec);rows_seed.append(rec)
            print(json.dumps({'seed':seed,'condition':route,'generation':rec['generation'],'retrieval_accuracy':rec['retrieval_accuracy'],'training_seconds':rec['training_seconds']}),flush=True)
        by={r['condition']:r for r in rows_seed};paired.append({'seed':seed,'edrn_minus_global':by['edrn_v04_stability_confidence']['generation']['exact_match']-by['edrn_v04_global']['generation']['exact_match'],'edrn_minus_brn':by['edrn_v04_stability_confidence']['generation']['exact_match']-by['brn_confidence']['generation']['exact_match'],'edrn_minus_direct':by['edrn_v04_stability_confidence']['generation']['exact_match']-by['direct']['generation']['exact_match']})
        raw={'experiment_id':cfg['experiment_id'],'config':cfg,'timestamp':stamp,'runs':records,'paired':paired,'parser_runs':parser_rows};out=ROOT/'results/raw';out.mkdir(parents=True,exist_ok=True);(out/f"{cfg['experiment_id']}_PARTIAL_{stamp}.json").write_text(json.dumps(raw,indent=2),encoding='utf-8')
        print(f'completed paired seed {seed}',flush=True)
    summary={}
    for route in routes:
        rr=[r for r in records if r['condition']==route]
        summary[route]={'exact':mean_sd([r['generation']['exact_match'] for r in rr]),'char_similarity':mean_sd([r['generation']['char_similarity'] for r in rr]),'termination':mean_sd([r['generation']['termination_rate'] for r in rr]),'loop_stops':mean_sd([r['generation']['repetition_stops'] for r in rr]),'throughput':mean_sd([r['generation']['queries_per_second'] for r in rr]),'retrieval':mean_sd([r['retrieval_accuracy'] for r in rr if r['retrieval_accuracy'] is not None]),'state_bytes':mean_sd([r['memory_state_bytes'] for r in rr]),'parameters':rr[0]['parameters'],'train_seconds':mean_sd([r['training_seconds'] for r in rr]),'peak_rss':mean_sd([r['peak_rss_bytes'] for r in rr]),'prose_ppl':mean_sd([r['prose_perplexity'] for r in rr])}
    delta=mean_sd([x['edrn_minus_global'] for x in paired]);brnd=mean_sd([x['edrn_minus_brn'] for x in paired]);parsermean=float(np.mean([r['parser_accuracy'] for r in records if r['condition']=='direct']));gate=delta['mean']>=.05 and sum(x['edrn_minus_global']>0 for x in paired)>=4 and parsermean>=.95
    raw={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','threads':cfg['cpu_threads']},'runs':records,'parser_runs':parser_rows,'paired':paired,'summary':summary,'edrn_global_gate':gate,'parser_mean':parsermean,'edrn_minus_global':delta,'edrn_minus_brn':brnd}
    stem=cfg['experiment_id']+'_'+stamp;rawpath=ROOT/'results/raw'/f'{stem}.json';rawpath.write_text(json.dumps(raw,indent=2),encoding='utf-8')
    order=routes;lines=['# '+cfg['experiment_id']+' — generation from relational state','',f"Five paired seeds; parser field accuracy {parsermean*100:.2f}%. No answer-byte hints are provided. Retrieved value ID is represented only through a learned embedding added to the decoder initial state.",'','| Route | Exact generation | Similarity | Stop rate | Repetition stops | Retrieval | State B | Queries/s | PPL |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in order:
        s=summary[r];ret='—' if not s['retrieval']['mean'] else f"{s['retrieval']['mean']*100:.1f}%";lines.append(f"| {r} | {s['exact']['mean']*100:.2f}% ± {s['exact']['sd']*100:.2f} | {s['char_similarity']['mean']:.3f} | {s['termination']['mean']*100:.1f}% | {s['loop_stops']['mean']:.1f} | {ret} | {s['state_bytes']['mean']:.0f} | {s['throughput']['mean']:.0f} | {s['prose_ppl']['mean']:.2f} ± {s['prose_ppl']['sd']:.2f} |")
    lines+=['',f"EDRN stability-confidence minus EDRN-global: {delta['mean']*100:+.2f} ± {delta['sd']*100:.2f} pp; positive on {sum(x['edrn_minus_global']>0 for x in paired)}/5 seeds. EDRN minus BRN-confidence: {brnd['mean']*100:+.2f} ± {brnd['sd']*100:.2f} pp; positive on {sum(x['edrn_minus_brn']>0 for x in paired)}/5.",f"Predeclared EDRN-global gate: **{gate}**. Repetition counts are rows halted early by the simple repeated-four-byte-suffix diagnostic; this diagnostic does not alter model tokens in scoring.",'','Results are synthetic short-answer composition from a learned relation-value embedding, not natural-language modeling. The value identity is still an explicit conditioning signal, but its byte spelling is not supplied. Process and model costs are recorded in raw results.','']
    # compact graph: exact-answer rates
    bars='';top=60;scale=250
    for i,r in enumerate(routes):
        val=summary[r]['exact']['mean'];x=95+i*165;h=val*scale;bars+=f'<rect x="{x}" y="{top+scale-h:.1f}" width="70" height="{h:.1f}" fill="{["#536c82","#bf7546","#347f9f","#7860a8","#4b8b70","#d18420"][i]}"/><text x="{x-15}" y="{top+scale+18}" font-size="9">{r}</text><text x="{x+10}" y="{top+scale-h-5}" font-size="11">{val*100:.1f}%</text>'
    plot=ROOT/'results/plots'/f'{stem}.svg';plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="380"><rect width="100%" height="100%" fill="white"/><text x="20" y="28" font-size="19">M11: answer generation from relational state</text><line x1="70" y1="{top+scale}" x2="1090" y2="{top+scale}" stroke="#444"/>{bars}<text x="22" y="360" font-size="12">Five paired seeds; byte-GRU receives a learned value embedding, never retrieved answer bytes.</text></svg>',encoding='utf-8')
    report=ROOT/'experiments/milestone_08'/f'{stem}.md';report.parent.mkdir(parents=True,exist_ok=True);lines+=['![M11 exact generation comparison.]('+str(plot).replace('\\','/')+')','','## Reproduction','',f"- Config: {cp.relative_to(ROOT)}",'- Runner: scripts/run_m11_relational_state_generation_v01.py',f'- Raw results: results/raw/{stem}.json',f'- Plot: results/plots/{stem}.svg'];report.write_text('\n'.join(lines),encoding='utf-8')
    leaderboard=ROOT/'results/leaderboard'/f'{cfg["experiment_id"].lower()}.csv';leaderboard.parent.mkdir(parents=True,exist_ok=True)
    with leaderboard.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['route','exact_mean','exact_sd','termination','repetition_stops','retrieval','state_bytes','queries_per_second','parameters','training_seconds','peak_rss_bytes','prose_perplexity']);
        for r in order:
            s=summary[r];w.writerow([r,s['exact']['mean'],s['exact']['sd'],s['termination']['mean'],s['loop_stops']['mean'],s['retrieval']['mean'],s['state_bytes']['mean'],s['throughput']['mean'],s['parameters'],s['train_seconds']['mean'],s['peak_rss']['mean'],s['prose_ppl']['mean']])
    print(f'REPORT={report}\nPLOT={plot}\nRAW_RESULT={rawpath}\nLEADERBOARD={leaderboard}',flush=True)

if __name__=='__main__':main()
