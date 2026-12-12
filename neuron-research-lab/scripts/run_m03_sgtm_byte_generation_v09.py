"""Matched byte-GRU answer generation using text-parsed SGTM memory routes."""
from __future__ import annotations
import importlib.util,json,random,re,statistics,sys,time
from datetime import date,datetime
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
m11=load('m11_decoder_for_sgtm',ROOT/'scripts/run_m11_relational_state_generation_v02.py')
txt_helper=load('m03_sgtm_parser_helper',ROOT/'scripts/run_m03_sgtm_neural_text_interface_v02.py')
m09=txt_helper.m09
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

_BaseDecoder=m11.RelationalStateByteGRU
class CompositionalValueByteGRU(_BaseDecoder):
    """Matched decoder with optional character-GRU encoding of retrieved spellings."""
    def __init__(self,hidden,route):
        super().__init__(hidden,route)
        self.spelling_embedding=torch.nn.Embedding(257,hidden,padding_idx=0)
        self.spelling_encoder=torch.nn.GRU(hidden,hidden,batch_first=True)
        self.copy_position=torch.nn.Embedding(32,hidden)
        self.copy_query=torch.nn.Linear(hidden,hidden,bias=False)
        self.copy_gate=torch.nn.Linear(hidden,1)
    def encode(self,values,confidence):
        if not (self.route.endswith('_byte') or self.route.endswith('_copy')):
            return super().encode(values,confidence)
        words=[]
        for idx in values.tolist():
            words.append([b+1 for b in VALUES[0][idx].encode('utf-8')] if 0<=idx<len(VALUES[0]) else [])
        width=max(1,max(map(len,words)))
        x=torch.zeros((len(words),width),dtype=torch.long,device=values.device)
        for i,word in enumerate(words):
            if word:x[i,:len(word)]=torch.tensor(word,dtype=torch.long,device=values.device)
        _,state=self.spelling_encoder(self.spelling_embedding(x))
        active=(values>=0).to(confidence.dtype)
        return torch.tanh(self.value_projection(state[-1])*active[:,None])
    def memory_tokens(self,values):
        words=[]
        for idx in values.tolist():
            words.append(list(VALUES[0][idx].encode('utf-8')) if 0<=idx<len(VALUES[0]) else [])
        width=max(1,max(map(len,words)))
        tokens=torch.zeros((len(words),width),dtype=torch.long,device=values.device)
        mask=torch.zeros((len(words),width),dtype=torch.bool,device=values.device)
        for i,word in enumerate(words):
            if word:
                tokens[i,:len(word)]=torch.tensor(word,dtype=torch.long,device=values.device)
                mask[i,:len(word)]=True
        return tokens,mask
    def copy_logits(self,query,values):
        tokens,mask=self.memory_tokens(values)
        B,T,H=query.shape if query.ndim==3 else (query.shape[0],1,query.shape[-1])
        if query.ndim==2:query=query[:,None,:]
        pos=torch.arange(tokens.shape[1],device=values.device).clamp_max(31)
        keys=self.spelling_embedding(tokens+1)+self.copy_position(pos)[None,:,:]
        q=self.copy_query(query)
        scores=torch.einsum('bth,blh->btl',q,keys)/(H**0.5)
        scores=scores.masked_fill(~mask[:,None,:],-1e9)
        att=torch.softmax(scores,dim=-1)
        valid=mask.any(-1).to(query.dtype)
        att=att*valid[:,None,None]
        copied=torch.zeros((B,T,256),dtype=query.dtype,device=query.device)
        copied.scatter_add_(2,tokens[:,None,:].expand(-1,T,-1),att)
        generated=torch.softmax(self.head(query),dim=-1)
        gate=torch.sigmoid(self.copy_gate(query))*valid[:,None,None]
        return torch.log((gate*copied+(1.-gate)*generated).clamp_min(1e-9))
    def forward(self,x,values,confidence,memory_mask=None):
        context=self.encode(values,confidence)
        inp=torch.cat([self.emb(x),context[:,None,:].expand(-1,x.shape[1],-1)],dim=-1)
        z,_=self.rnn(inp)
        if self.route.endswith('_copy'):
            return self.copy_logits(z,values)
        return self.head(z)
m11.RelationalStateByteGRU=CompositionalValueByteGRU

_original_generate=m11.generate
def copy_generate(model,rows,cfg):
    import difflib
    model.eval();exact=term=loop=total_bytes=0;sim=[];examples=[];t0=time.perf_counter()
    with torch.no_grad():
      for r in rows:
        value=int(r['memory_value']);values=torch.tensor([value]);conf=torch.tensor([float(r['confidence'])])
        context=model.encode(values,conf);prompt=torch.tensor(list(r['prompt']),dtype=torch.long)[None,:]+1
        inp=torch.cat([model.emb(prompt),context[:,None,:].expand(-1,prompt.shape[1],-1)],dim=-1)
        out,state=model.rnn(inp);logits=model.copy_logits(out[:,-1],values);generated=bytearray();finished=False
        for _ in range(cfg['generation_max_bytes']):
            tok=int(logits.argmax(-1).item())
            if tok==10:finished=True;break
            generated.append(tok)
            if len(generated)>=8 and generated[-4:]==generated[-8:-4]:loop+=1;break
            step=torch.tensor([[tok+1]],dtype=torch.long)
            out,state=model.rnn(torch.cat([model.emb(step),context[:,None,:]],dim=-1),state)
            logits=model.copy_logits(out[:,0],values)
        target=bytes(r['target']).decode('utf-8',errors='replace').strip();pred=generated.decode('utf-8',errors='replace').strip()
        exact+=int(pred.casefold()==target.casefold());term+=int(finished);total_bytes+=len(generated);sim.append(difflib.SequenceMatcher(None,pred.casefold(),target.casefold()).ratio())
        if len(examples)<8:examples.append({'target':target,'generated':pred,'retrieved_value':value,'retrieval_correct':value==int(r['target_value']),'terminated':finished})
    sec=time.perf_counter()-t0
    return {'exact_match':exact/max(1,len(rows)),'char_similarity':float(np.mean(sim)),'termination_rate':term/max(1,len(rows)),'mean_bytes':total_bytes/max(1,len(rows)),'repetition_stops':loop,'seconds':sec,'queries_per_second':len(rows)/max(sec,1e-9),'examples':examples}
def grouped_generate(model,rows,cfg):
    fn=copy_generate if model.route.endswith('_copy') else _original_generate
    result=fn(model,rows,cfg)
    result['by_query_type']={}
    for qtype in ('seen_values','heldout_values'):
        subset=[r for r in rows if r['query_type']==qtype]
        if subset:result['by_query_type'][qtype]=fn(model,subset,cfg)
    return result
m11.generate=grouped_generate

SEEDS=[19001,19013,19019,19037,19051]
NKEYS=40;NVALUES=16;EPISODES_TRAIN=12;EPISODES_VALID=2;EPISODES_TEST=8
ROUTES=['direct','edrn_id','sgtm_id','edrn_copy','sgtm_copy']
SUBJECTS=txt_helper.SUBJECTS;CONTEXTS=txt_helper.CONTEXTS;RELATIONS=txt_helper.RELATIONS;VALUES=txt_helper.VALUES
TEMPLATES=txt_helper.TEMPLATES;QUERIES=txt_helper.QUERIES;DATE_FORMATS=txt_helper.DATE_FORMATS
DATE_RE=txt_helper.DATE_RE
TRAIN_VALUE_IDS=list(range(12));HELDOUT_VALUE_IDS=list(range(12,16))

def train_parser(seed):
    # The helper's setup appends date-aware parser templates. Reset first to avoid cross-seed duplication.
    m09.SUBJECTS[:]=SUBJECTS;m09.CONTEXTS[:]=CONTEXTS;m09.RELATIONS[:]=RELATIONS;m09.VALUES[:]=VALUES
    base_templates=[
      lambda c,s,r,v:f"in the {c}, {s}'s {r} is {v}.",
      lambda c,s,r,v:f"{s} chose {v} for {r} in the {c}.",
      lambda c,s,r,v:f"the {r} for {s} at the {c} is {v}.",
      lambda c,s,r,v:f"{v} is the {r} of {s} in the {c}.",
      lambda c,s,r,v:f"at {c}, {r} listed for {s} is {v}.",
      lambda c,s,r,v:f"{s} lists {v} as {r} at {c}."]
    m09.FACT_PARSER_TRAIN=base_templates+[
      lambda c,s,r,v:f"Archive 1 says {s} has {r} {v}, valid on 2021-01-01.",
      lambda c,s,r,v:f"{s} reports {v} for {r} in {c}; source Archive 2 effective January 02, 2022.",
      lambda c,s,r,v:f"Registry 3: {s} {r} {v}; date 03 Feb 2023.",
      lambda c,s,r,v:f"Filed by Archive 4, {s} lists {r} as {v} on 02/04/2024."]
    m09.configure_base()
    pcfg={'contexts':1,'subjects':NKEYS,'relations':1,'values':NVALUES,'train_parser_examples':10000,'parser_epochs':8,'batch_size':128,'learning_rate':.002}
    vocab=m09.make_vocab(pcfg);parser,sec,losses,_=m09.base.train_parser(pcfg,vocab,seed,torch.device('cpu'))
    return parser,vocab,sec,losses[-1],len(vocab)

def render(rng,key,value,source,ts):
    c=CONTEXTS[0];s=SUBJECTS[key];r=RELATIONS[0];v=VALUES[0][value]
    ds='' if ts is None else date.fromordinal(ts).strftime(rng.choice(DATE_FORMATS))
    text=rng.choice(TEMPLATES).format(context=c,subject=s,relation=r,value=v,source=source,date=ds)
    if ts is None:text=text.replace('valid since .','validity date missing.').replace('effective .','validity date missing.').replace(', from .',', date unavailable.').replace('on .','without a date.').replace('Dated ,','Undated,')
    return text

def date_source(text):
    sm=re.search(r'Archive-(\d+)',text,re.I);dm=DATE_RE.search(text)
    if not sm:return None
    valid=None
    if dm:
        for fmt in DATE_FORMATS:
            try:valid=datetime.strptime(dm.group(),fmt).date().toordinal();break
            except ValueError:pass
        if valid is None:return None
    return int(sm.group(1)),valid

class LastWrite:
    def __init__(self):self.v=[None]*NKEYS
    def step(self,e,t):
        if e['kind']=='query':return self.v[e['subject']]
        self.v[e['subject']]=e['value']
    def state_bytes_estimate(self):return sys.getsizeof(self.v)+sum(sys.getsizeof(x) for x in self.v)

def make_episode(seed,ep,parser,vocab):
    rng=random.Random(seed*100003+ep*9176)
    test_start=EPISODES_TRAIN+EPISODES_VALID
    is_test=ep>=test_start
    heldout=is_test and ((ep-test_start)%2==1)
    value_pool=HELDOUT_VALUE_IDS if heldout else TRAIN_VALUE_IDS
    query_type='heldout_values' if heldout else 'seen_values'
    truth=[rng.choice(value_pool) for _ in range(NKEYS)];owners=[1 if k<NKEYS//2 else 2 for k in range(NKEYS)];base=date(2021,1,1).toordinal();docs=[];labels=[]
    def add(k,v,src,ts):docs.append(render(rng,k,v,src,ts));labels.append((k,v,src,ts))
    for _ in range(6):
        for k in range(NKEYS):add(k,truth[k],owners[k],base)
    order=list(range(NKEYS));rng.shuffle(order);groups={g:set(order[i*8:(i+1)*8]) for i,g in enumerate(['stale','unknown_collusion','trusted_collusion','missing_stale','source_churn'])}
    for k in groups['stale']:
        old=truth[k];new=rng.choice([v for v in value_pool if v!=old]);truth[k]=new
        add(k,new,owners[k],base+100);add(k,new,3-owners[k],base+100);add(k,old,owners[k],base);add(k,old,3-owners[k],base)
    for k in groups['unknown_collusion']:
        bad=rng.choice([v for v in value_pool if v!=truth[k]]);add(k,bad,3,base+500);add(k,bad,4,base+500)
    for k in groups['trusted_collusion']:
        bad=rng.choice([v for v in value_pool if v!=truth[k]]);add(k,bad,owners[k],base+500);add(k,bad,3-owners[k],base+500)
    for k in groups['missing_stale']:
        old=truth[k];new=rng.choice([v for v in value_pool if v!=old]);truth[k]=new
        add(k,new,owners[k],base+100);add(k,new,3-owners[k],base+100);add(k,old,owners[k],None);add(k,old,3-owners[k],None)
    for k in groups['source_churn']:
        new=rng.choice([v for v in value_pool if v!=truth[k]]);truth[k]=new;add(k,new,5,base+100);add(k,new,6,base+100)
    preds=m09.parse_neural_batch(parser,docs,vocab,torch.device('cpu'))
    models={'last_write':LastWrite(),'temporal_v12':TemporalValidityMemoryV12(1,NKEYS,1),
      'edrn_v11':PerFactEvidenceMemoryV11(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'sgtm_v02':SourceGatedTemporalMemoryV02(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)}
    for i,(text,gold,pred) in enumerate(zip(docs,labels,preds)):
        meta=date_source(text)
        if meta is None:continue
        k,v,src,ts=gold;srcp,tsp=meta;pk=int(pred[1]);pv=next((i for i,w in enumerate(VALUES[0]) if re.search(r'\b'+re.escape(w)+r'\b',text,re.I)), -1)
        if not (0<=pk<NKEYS and 0<=pv<NVALUES):continue
        e={'kind':'observe','context':int(pred[0]) if int(pred[0])==0 else 0,'subject':pk,'relation':int(pred[2]) if int(pred[2])==0 else 0,'value':pv,'source_id':srcp,'valid_at':tsp}
        for n,m in models.items():
            if n=='temporal_v12' and tsp is None:continue
            if n=='last_write':m.step(e,i)
            elif n=='temporal_v12':m.step(dict(e,kind='write'),i)
            else:m.step(e,i)
    rows={n:[] for n in ['direct']+list(models)}
    for k in range(NKEYS):
        qtext=rng.choice(QUERIES).format(context=CONTEXTS[0],relation=RELATIONS[0],subject=SUBJECTS[k]);qp=m09.parse_neural_batch(parser,[qtext],vocab,torch.device('cpu'))[0]
        pk=int(qp[1]) if 0<=int(qp[1])<NKEYS else NKEYS-1
        prompt=(qtext+' answer: ').encode('utf-8');target=list(VALUES[0][truth[k]].encode('utf-8')+b'\n')
        base_row={'prompt':prompt,'target':target,'target_value':truth[k],'confidence':1.0,'episode':ep,'query':k,'query_type':query_type,'query_subject_gold':k,'query_subject_pred':pk}
        rows['direct'].append({**base_row,'memory_value':-1,'hint':[]})
        for n,m in models.items():
            got=m.step({'kind':'query','context':0,'subject':pk,'relation':0},len(docs)+k)
            rows[n].append({**base_row,'memory_value':-1 if got is None else int(got),'hint':[] if got is None else list(VALUES[0][got].encode('utf-8')+b'\n')})
    return rows

def main():
    import argparse,platform,psutil
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_sgtm_byte_generation_v09.json');args=ap.parse_args();cfg=json.loads((ROOT/args.config).read_text(encoding='utf-8'));ROUTES[:]=cfg['routes']
    torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1)
    corpus=(ROOT/'datasets/generated/tiny_shakespeare_byte/tiny_shakespeare.txt').read_bytes();split=int(.9*len(corpus));train_bytes=torch.tensor(list(corpus[:split]));valid_bytes=torch.tensor(list(corpus[split:]))
    records=[];parser_runs=[];stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');cfg['_run_exp']=cfg['experiment_id'];cfg['_stamp']=stamp
    for seed in cfg['seeds']:
        parser,vocab,pt,pl,pv=train_parser(seed);parser_runs.append({'seed':seed,'parameters':39082,'vocab_size':pv,'training_seconds':pt,'final_loss':pl})
        buckets={r:[] for r in ROUTES}
        total=EPISODES_TRAIN+EPISODES_VALID+EPISODES_TEST
        for ep in range(total):
            episode=make_episode(seed,ep,parser,vocab)
            splitname='train' if ep<EPISODES_TRAIN else ('valid' if ep<EPISODES_TRAIN+EPISODES_VALID else 'test')
            for route in ROUTES:
                base_route='edrn_v11' if route.startswith('edrn_') else ('sgtm_v02' if route.startswith('sgtm_') else route)
                buckets[route].append((splitname,episode[base_route]))
        seedrows=[]
        for route in ROUTES:
            tr=[row for phase,rows in buckets[route] if phase=='train' for row in rows]
            te=[row for phase,rows in buckets[route] if phase=='test' for row in rows]
            rec=m11.train_one(route,cfg,seed,tr,te,train_bytes,valid_bytes)
            rec['parser_training_seconds']=pt;rec['value_extraction_coverage']=1.0;rec['query_diagnostics']={qt:{'subject_accuracy':statistics.mean([x['query_subject_pred']==x['query_subject_gold'] for x in te if x['query_type']==qt]),'retrieval_accuracy':statistics.mean([x['memory_value']==x['target_value'] for x in te if x['query_type']==qt]) if route!='direct' else None,'n':sum(x['query_type']==qt for x in te)} for qt in ('seen_values','heldout_values')};rec['retrieval_coverage']=statistics.mean([x['memory_value']>=0 for x in te])
            seedrows.append(rec);records.append(rec)
            print(json.dumps({'seed':seed,'route':route,'exact_generation':rec['generation']['exact_match'],'answer_nll':rec['teacher_forced']['answer_byte_nll'],'train_seconds':rec['training_seconds'],'query_diagnostics':rec.get('query_diagnostics',{})}),flush=True)
    summary={}
    for route in ROUTES:
        rr=[x for x in records if x['condition']==route]
        summary[route]={'exact_generation':m11.mean_sd([x['generation']['exact_match'] for x in rr]),'answer_byte_nll':m11.mean_sd([x['teacher_forced']['answer_byte_nll'] for x in rr]),'answer_byte_perplexity':m11.mean_sd([x['teacher_forced']['answer_byte_perplexity'] for x in rr]),'prose_perplexity':m11.mean_sd([x['prose_perplexity'] for x in rr]),'parameters':rr[0]['parameters'],'training_seconds':m11.mean_sd([x['training_seconds'] for x in rr]),'peak_rss_bytes':m11.mean_sd([x['peak_rss_bytes'] for x in rr]),'generation_qps':m11.mean_sd([x['generation']['queries_per_second'] for x in rr])}
    paired=[]
    for seed in cfg['seeds']:
        by={x['condition']:x for x in records if x['seed']==seed}
        if all(r in by for r in ('sgtm_copy','sgtm_id','edrn_copy','edrn_id')):
          paired.append({'seed':seed,
          'sgtm_copy_minus_sgtm_id_heldout_exact':by['sgtm_copy']['generation']['by_query_type']['heldout_values']['exact_match']-by['sgtm_id']['generation']['by_query_type']['heldout_values']['exact_match'],
          'edrn_copy_minus_edrn_id_heldout_exact':by['edrn_copy']['generation']['by_query_type']['heldout_values']['exact_match']-by['edrn_id']['generation']['by_query_type']['heldout_values']['exact_match'],
          'sgtm_copy_minus_edrn_copy_heldout_exact':by['sgtm_copy']['generation']['by_query_type']['heldout_values']['exact_match']-by['edrn_copy']['generation']['by_query_type']['heldout_values']['exact_match']})
    out={'experiment_id':cfg['experiment_id'],'config':cfg,'timestamp':stamp,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','threads':cfg['cpu_threads'],'peak_process_rss_bytes':psutil.Process().memory_info().rss},'parser_runs':parser_runs,'runs':records,'summary':summary,'paired':paired,'limitations':['Generated finite-vocabulary facts and explicit source/date metadata; date/source extraction uses rules.','The byte-GRU generates answers but is not a general language model; prose NLL is a small Tiny Shakespeare side metric.',f"{len(cfg['seeds'])} screening seeds; memory route differs from direct model through retrieved value conditioning; each route gets matched update counts and answer/prose batches."]}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']}",'',f"{len(cfg['seeds'])} paired seeds; trained fact/query parser plus rule-based source/date extraction; byte-GRU answers are generated autoregressively without answer-byte hints. Matched routes use {cfg['steps']} updates and the same prose batches.",'','| Route | Exact generated answer | Answer byte NLL | Prose PPL | Params | Train seconds |','|---|---:|---:|---:|---:|---:|']
    for r in ROUTES:
        s=summary[r];lines.append(f"| {r} | {s['exact_generation']['mean']:.3f} ± {s['exact_generation']['sd']:.3f} | {s['answer_byte_nll']['mean']:.3f} ± {s['answer_byte_nll']['sd']:.3f} | {s['prose_perplexity']['mean']:.2f} ± {s['prose_perplexity']['sd']:.2f} | {s['parameters']} | {s['training_seconds']['mean']:.1f} ± {s['training_seconds']['sd']:.1f} |")
    lines += ['', '## Paired held-out spelling effects', '', '| Seed | SGTM-copy − EDRN-copy | SGTM-copy − SGTM-ID | EDRN-copy − EDRN-ID |','|---:|---:|---:|---:|']+[f"| {x['seed']} | {x['sgtm_copy_minus_edrn_copy_heldout_exact']:+.3f} | {x['sgtm_copy_minus_sgtm_id_heldout_exact']:+.3f} | {x['edrn_copy_minus_edrn_id_heldout_exact']:+.3f} |" for x in paired]
    lines += ['', '- **Decision:** Treat only replicated exact-generation gains with no material prose-loss regression as evidence for further LM integration. This synthetic task cannot earn an open-domain LM breakthrough by itself.','- **Raw:** `'+str(raw.relative_to(ROOT)).replace('\\','/')+'`','']
    lines += ['', '## Seen versus unseen spelling diagnostics', '', '| Route | Value split | Parser subject accuracy | Memory retrieval accuracy | Exact generated answer |', '|---|---|---:|---:|---:|']
    for route in ROUTES:
        rr=[x for x in records if x['condition']==route]
        for qtype in ('seen_values','heldout_values'):
            p=m11.mean_sd([x['query_diagnostics'][qtype]['subject_accuracy'] for x in rr])
            vals=[x['query_diagnostics'][qtype]['retrieval_accuracy'] for x in rr if x['query_diagnostics'][qtype]['retrieval_accuracy'] is not None]
            ret=m11.mean_sd(vals) if vals else {'mean':None,'sd':None}
            gen=m11.mean_sd([x['generation']['by_query_type'][qtype]['exact_match'] for x in rr])
            retstr='n/a' if ret['mean'] is None else f"{ret['mean']:.3f} ± {ret['sd']:.3f}"
            lines.append(f"| {route} | {qtype} | {p['mean']:.3f} ± {p['sd']:.3f} | {retstr} | {gen['mean']:.3f} ± {gen['sd']:.3f} |")
    lines += ['', "- The copy route uses attention over the retrieved value's byte sequence plus a learned copy/generate gate; the ID route uses a categorical value embedding. All conditions have the same parameter count, with the spelling encoder present but unused in ID controls. Decoder training uses only 12 spellings; four spellings are reserved for held-out test episodes.", '- A fixed lexicon extracts value strings from synthetic facts to isolate the memory-value representation and decoder. The experiment does not measure learned parsing of unseen spellings.']
    report=ROOT/'experiments/milestone_03'/f"{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary,'paired':paired},indent=2))

if __name__=='__main__':main()
