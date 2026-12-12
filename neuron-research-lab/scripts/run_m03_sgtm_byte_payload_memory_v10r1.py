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
from architectures.experimental.source_gated_byte_payload_memory_v01 import BytePayloadMemoryV01

_BaseDecoder=m11.RelationalStateByteGRU
class CompositionalValueByteGRU(_BaseDecoder):
    """Matched decoder with optional character-GRU encoding of retrieved spellings."""
    def __init__(self,hidden,route):
        super().__init__(hidden,route)
        self.spelling_embedding=torch.nn.Embedding(257,hidden,padding_idx=0)
        self.spelling_encoder=torch.nn.GRU(hidden,hidden,batch_first=True)
    def encode(self,values,confidence):
        if not self.route.endswith('_byte'):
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
m11.RelationalStateByteGRU=CompositionalValueByteGRU

_original_generate=m11.generate
def grouped_generate(model,rows,cfg):
    result=_original_generate(model,rows,cfg)
    result['by_query_type']={}
    for qtype in ('seen_values','heldout_values'):
        subset=[r for r in rows if r['query_type']==qtype]
        if subset:result['by_query_type'][qtype]=_original_generate(model,subset,cfg)
    return result
m11.generate=grouped_generate

SEEDS=[19001,19013,19019,19037,19051]
NKEYS=40;NVALUES=16;EPISODES_TRAIN=12;EPISODES_VALID=2;EPISODES_TEST=8
ROUTES=['direct','edrn_id','sgtm_id','edrn_byte','sgtm_byte']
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

class PayloadPerFactMemory(BytePayloadMemoryV01):
    def __init__(self,*args,**kwargs):
        super().__init__(PerFactEvidenceMemoryV11(*args,**kwargs),[w.encode('utf-8') for w in VALUES[0]])
class PayloadSGTMMemory(BytePayloadMemoryV01):
    def __init__(self,*args,**kwargs):
        super().__init__(SourceGatedTemporalMemoryV02(*args,**kwargs),[w.encode('utf-8') for w in VALUES[0]])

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
    models={'edrn_v11':PerFactEvidenceMemoryV11(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'sgtm_v02':SourceGatedTemporalMemoryV02(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'edrn_payload':PayloadPerFactMemory(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'sgtm_payload':PayloadSGTMMemory(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)}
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
            payload=getattr(m,'last_payload',None)
            rows[n].append({**base_row,'memory_value':-1 if got is None else int(got),'memory_bytes':payload,'memory_state_bytes':m.state_bytes_estimate(),'hint':[] if got is None else list(VALUES[0][got].encode('utf-8')+b'\n')})
    return rows

def main():
    import argparse,platform,psutil,csv
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_sgtm_byte_payload_memory_v10r1.json');args=ap.parse_args();cfg=json.loads((ROOT/args.config).read_text(encoding='utf-8'));torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1)
    records=[];parser_runs=[];stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');t_all=time.perf_counter()
    shared_lexicon_bytes=sys.getsizeof(VALUES[0])+sum(sys.getsizeof(x) for x in VALUES[0])+sys.getsizeof(tuple(w.encode('utf-8') for w in VALUES[0]))+sum(sys.getsizeof(w.encode('utf-8')) for w in VALUES[0])
    for seed in cfg['seeds']:
        parser,vocab,pt,pl,pv=train_parser(seed);parser_runs.append({'seed':seed,'parameters':39082,'vocab_size':pv,'training_seconds':pt,'final_loss':pl})
        for ep in range(EPISODES_TRAIN+EPISODES_VALID,EPISODES_TRAIN+EPISODES_VALID+EPISODES_TEST):
            t_episode=time.perf_counter();episode=make_episode(seed,ep,parser,vocab)
            for route in ['direct','edrn_v11','sgtm_v02','edrn_payload','sgtm_payload']:
                for row in episode[route]:
                    rid=int(row['memory_value']);target=bytes(row['target'])
                    t0=time.perf_counter();id_bytes=b'' if rid<0 else VALUES[0][rid].encode('utf-8')+b'\n';id_ok=id_bytes==target;id_s=time.perf_counter()-t0
                    payload=row.get('memory_bytes');t0=time.perf_counter();payload_bytes=b'' if payload is None else bytes(payload)+b'\n';payload_ok=payload_bytes==target;payload_s=time.perf_counter()-t0
                    records.append({'seed':seed,'episode':ep,'route':route,'value_split':row['query_type'],'query':row['query'],'target_value':row['target_value'],'retrieved_value':rid,'retrieval_correct':rid==int(row['target_value']) if rid>=0 else False,'parser_subject_correct':row['query_subject_pred']==row['query_subject_gold'],'id_lookup_copy_exact':id_ok,'payload_copy_exact':payload_ok,'payload_matches_id':payload is not None and rid>=0 and bytes(payload)==VALUES[0][rid].encode('utf-8'),'memory_state_bytes':row.get('memory_state_bytes',0),'id_copy_seconds':id_s,'payload_copy_seconds':payload_s,'payload_bytes':len(payload) if payload is not None else 0})
            print(json.dumps({'seed':seed,'episode':ep,'episode_seconds':time.perf_counter()-t_episode}),flush=True)
    routes=['direct','edrn_v11','sgtm_v02','edrn_payload','sgtm_payload'];groups=['seen_values','heldout_values'];summary={}
    for route in routes:
        summary[route]={}
        for group in groups:
            rr=[r for r in records if r['route']==route and r['value_split']==group]
            def ms(key):
                xs=[float(x[key]) for x in rr]
                return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs) if len(xs)>1 else 0.0}
            summary[route][group]={'n':len(rr),'retrieval_accuracy':ms('retrieval_correct'),'parser_subject_accuracy':ms('parser_subject_correct'),'id_lookup_copy_exact':ms('id_lookup_copy_exact'),'payload_copy_exact':ms('payload_copy_exact'),'payload_matches_id_rate':ms('payload_matches_id'),'memory_state_bytes':ms('memory_state_bytes'),'payload_length_bytes':ms('payload_bytes'),'id_lookup_copy_us':{'mean':ms('id_copy_seconds')['mean']*1e6,'sd':ms('id_copy_seconds')['sd']*1e6},'payload_copy_us':{'mean':ms('payload_copy_seconds')['mean']*1e6,'sd':ms('payload_copy_seconds')['sd']*1e6}}
    per_seed=[]
    for seed in cfg['seeds']:
      for group in groups:
        for route in ['direct','sgtm_v02','sgtm_payload','edrn_v11','edrn_payload']:
          rr=[r for r in records if r['seed']==seed and r['value_split']==group and r['route']==route]
          per_seed.append({'seed':seed,'value_split':group,'route':route,'retrieval_accuracy':statistics.mean([r['retrieval_correct'] for r in rr]),'id_lookup_copy_exact':statistics.mean([r['id_lookup_copy_exact'] for r in rr]),'payload_copy_exact':statistics.mean([r['payload_copy_exact'] for r in rr]),'memory_state_bytes':statistics.mean([r['memory_state_bytes'] for r in rr]),'parser_subject_accuracy':statistics.mean([r['parser_subject_correct'] for r in rr]),'payload_matches_id_rate':statistics.mean([r['payload_matches_id'] for r in rr])})
    # Report seed-level mean and SD (not per-query Bernoulli SD).
    for route in routes:
      for group in groups:
        ss=[r for r in per_seed if r['route']==route and r['value_split']==group]
        for key in ('retrieval_accuracy','parser_subject_accuracy','id_lookup_copy_exact','payload_copy_exact','payload_matches_id_rate','memory_state_bytes'):
          vals=[r[key] for r in ss]
          summary[route][group][key]={'mean':statistics.mean(vals),'sd':statistics.stdev(vals) if len(vals)>1 else 0.0}
    out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','threads':cfg['cpu_threads'],'peak_process_rss_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-t_all},'parser_runs':parser_runs,'summary':summary,'per_seed':per_seed,'n_query_records':len(records),'shared_value_lexicon_bytes':shared_lexicon_bytes,'limitations':['Deterministic retrieval/readout diagnostic, not a learned byte decoder or natural language model.','Value IDs are extracted with a fixed lexicon; source/date fields use rule-based parsing; the text parser predicts subject/query fields. Each committed payload is copied into a distinct bytes object per slot.','Byte payload sidecar mirrors committed IDs and therefore includes categorical arbitration state plus stored UTF-8 payload; it is not yet a replacement memory core.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']} — deterministic byte-payload readout",'',f"Five paired seeds; 8 test episodes per seed (four seen-value and four held-out-value episodes); 40 keys per episode. No answer decoder training was performed. The ID route maps the retrieved category through a shared value lexicon; the payload route owns a separate UTF-8 byte copy in each committed memory slot.",'',f"Shared static value lexicon size (Python object estimate): {shared_lexicon_bytes} bytes. Payload-memory state includes categorical arbitration state plus independently owned per-slot byte payloads. The byte schema table is reported separately from dynamic per-slot memory.",'','| Memory route | Value split | Parser subject accuracy | Retrieval accuracy | ID-to-lexicon copy exact | Stored-byte copy exact | State bytes |','|---|---|---:|---:|---:|---:|---:|']
    for route in routes:
      for group in groups:
        z=summary[route][group];fmt=lambda k:f"{z[k]['mean']:.3f} ± {z[k]['sd']:.3f}"
        lines.append(f"| {route} | {group} | {fmt('parser_subject_accuracy')} | {fmt('retrieval_accuracy')} | {fmt('id_lookup_copy_exact')} | {fmt('payload_copy_exact')} | {z['memory_state_bytes']['mean']:.0f} ± {z['memory_state_bytes']['sd']:.0f} |")
    lines += ['',f"Held-out readout operation mean (Python microbenchmark; excludes parsing/memory updates): ID-to-lexicon {summary['sgtm_v02']['heldout_values']['id_lookup_copy_us']['mean']:.2f} µs/query; payload byte copy {summary['sgtm_payload']['heldout_values']['payload_copy_us']['mean']:.2f} µs/query.",'','**Interpretation:** deterministic copy should track the same retrieval decisions. This tests whether storing the observed spelling beside each committed value removes the decoder bottleneck; it does not show learned spelling composition.','', '**Next:** if byte-payload copy reaches the retrieval ceiling reliably, implement a byte-valued SGTM core that removes the duplicate category-plus-payload state, then compare its size/runtime against ID storage. No language-model roadmap credit from this readout diagnostic.','',f"**Raw:** `{raw.relative_to(ROOT).as_posix()}`"]
    report=ROOT/'experiments/milestone_03'/f"{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8')
    leaderboard=[]
    for route in routes:
      for group in groups:
        z=summary[route][group];leaderboard.append({'route':route,'value_split':group,'n':z['n'],'retrieval_accuracy':z['retrieval_accuracy']['mean'],'id_lookup_copy_exact':z['id_lookup_copy_exact']['mean'],'payload_copy_exact':z['payload_copy_exact']['mean'],'memory_state_bytes':z['memory_state_bytes']['mean'],'payload_length_bytes':z['payload_length_bytes']['mean']})
    csvpath=ROOT/'results/leaderboard/m03_sgtm_byte_payload_memory.csv'
    with csvpath.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=leaderboard[0].keys());w.writeheader();w.writerows(leaderboard)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="480" viewBox="0 0 1000 480"><rect width="100%" height="100%" fill="white"/><text x="28" y="34" font-family="Arial" font-size="22" font-weight="bold">Held-out values: retrieval and deterministic copy</text><text x="50" y="70" font-family="Arial" font-size="14">Five seeds; exact rate on four spellings held out from decoder training</text>']
    colors={'retrieval_accuracy':'#4c78a8','id_lookup_copy_exact':'#f2a541','payload_copy_exact':'#27866e'}
    for i,route in enumerate(['edrn_v11','sgtm_v02','edrn_payload','sgtm_payload']):
      x=55+i*235;z=summary[route]['heldout_values'];svg.append(f'<text x="{x}" y="110" font-family="Arial" font-size="12">{route}</text>')
      for j,key in enumerate(colors):
        value=z[key]['mean'];height=value*220;y=385-height;xx=x+j*55
        svg.append(f'<rect x="{xx}" y="{y:.1f}" width="42" height="{height:.1f}" fill="{colors[key]}"/><text x="{xx+21}" y="{y-4:.1f}" text-anchor="middle" font-family="Arial" font-size="10">{value:.2f}</text>')
    svg.append('</svg>');plot=ROOT/'results/plots/M03-SGTM-BYTE-PAYLOAD-MEMORY-V10R1.svg';plot.write_text('\n'.join(svg),encoding='utf-8')
    print(json.dumps({'raw':str(raw),'report':str(report),'plot':str(plot),'summary':summary},indent=2))

if __name__=='__main__':main()
