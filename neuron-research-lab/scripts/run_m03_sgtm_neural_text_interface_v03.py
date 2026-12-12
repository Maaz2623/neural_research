"""Train a text parser, extract dated facts, and evaluate SGTM retrieval."""
from __future__ import annotations
import importlib.util,json,random,re,statistics,sys,time
from datetime import date,datetime
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('m09_text_parser_for_sgtm',ROOT/'scripts/run_m09_brn_text_relation_memory_v01.py')
m09=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m09;spec.loader.exec_module(m09)
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

SEEDS=[18013,18023,18041,18043,18047];NKEYS=40;NVALUES=16
SUBJECTS=[f'Aster{i:02d}' for i in range(NKEYS)];CONTEXTS=['Harbor Depot'];RELATIONS=['status']
VALUE_WORDS=['copper','nickel','titanium','cobalt','uranium','zinc','iridium','silicon','lithium','gallium','tellurium','rhodium','bismuth','tungsten']
VALUE_WORDS += ['indium','selenium']
VALUES=[VALUE_WORDS]
DATE_FORMATS=['%Y-%m-%d','%B %d, %Y','%d %b %Y','%m/%d/%Y']
DATE_RE=re.compile(r'\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|[A-Z][a-z]+ \d{1,2}, \d{4}|\d{1,2} [A-Z][a-z]{2} \d{4})\b')
TEMPLATES=[
 'In {context}, {subject} lists {relation} as {value}; Archive-{source} says valid since {date}.',
 'The {relation} recorded for {subject} in {context} is {value}. Archive-{source}: effective {date}.',
 'Archive-{source} reports {value} for {subject} {relation} at {context}, from {date}.',
 '{subject} / {context} / {relation} = {value}; filed at Archive-{source} on {date}.',
 'Dated {date}, Archive-{source} lists {relation} {value} under {subject} ({context}).']
QUERIES=[
 'At the {context}, which {relation} does {subject} list?',
 'For {subject} in {context}, what is the {relation}?',
 'Retrieve the {relation} linked to {subject} at {context}.']

def setup_parser(parser_seed):
    m09.SUBJECTS[:]=SUBJECTS;m09.CONTEXTS[:]=CONTEXTS;m09.RELATIONS[:]=RELATIONS;m09.VALUES[:]=VALUES
    # Train on ordinary text plus date/source suffixes; held-out sentence structures remain distinct.
    m09.FACT_PARSER_TRAIN=m09.FACT_PARSER_TRAIN+[
      lambda c,s,r,v:f"Archive 1 says {s} has {r} {v}, valid on 2021-01-01.",
      lambda c,s,r,v:f"{s} reports {v} for {r} in {c}; source Archive 2 effective January 02, 2022.",
      lambda c,s,r,v:f"Registry 3: {s} {r} {v}; date 03 Feb 2023.",
      lambda c,s,r,v:f"Filed by Archive 4, {s} lists {r} as {v} on 02/04/2024."]
    m09.configure_base()
    cfg={'contexts':1,'subjects':NKEYS,'relations':1,'values':NVALUES,'train_parser_examples':10000,'parser_epochs':8,'batch_size':128,'learning_rate':.002}
    vocab=m09.make_vocab(cfg)
    model,seconds,losses,dims=m09.base.train_parser(cfg,vocab,parser_seed,torch.device('cpu'))
    return cfg,vocab,model,seconds,losses

def render(rng,key,value,source,ts):
    context=CONTEXTS[0];subject=SUBJECTS[key];relation=RELATIONS[0];word=VALUES[0][value]
    dt='' if ts is None else date.fromordinal(ts).strftime(rng.choice(DATE_FORMATS))
    template=rng.choice(TEMPLATES)
    text=template.format(context=context,subject=subject,relation=relation,value=word,source=source,date=dt)
    if ts is None:
        text=text.replace('valid since .','validity date missing.').replace('effective .','validity date missing.')
        text=text.replace(', from .',', date unavailable.').replace('on .','without a date.')
        text=text.replace('Dated ,','Undated,')
    return text

def parse_meta(text):
    sm=re.search(r'Archive-(\d+)',text,re.I);dm=DATE_RE.search(text)
    if not sm:return None
    ts=None
    if dm:
        for fmt in DATE_FORMATS:
            try:ts=datetime.strptime(dm.group(),fmt).date().toordinal();break
            except ValueError:pass
        if ts is None:return None
    return int(sm.group(1)),ts

class LastWrite:
    def __init__(self):self.x=[None]*NKEYS
    def step(self,e,t):
        if e['kind']=='query':return self.x[e['subject']]
        self.x[e['subject']]=e['value']
    def state_bytes_estimate(self):return sys.getsizeof(self.x)+sum(sys.getsizeof(x) for x in self.x)

def one_seed(seed,parser,vocab):
    rng=random.Random(seed);truth=[rng.randrange(NVALUES) for _ in range(NKEYS)];owners=[1 if k<NKEYS//2 else 2 for k in range(NKEYS)];base=date(2021,1,1).toordinal()
    docs=[];labels=[];groups={}
    def add(k,v,src,ts):
        text=render(rng,k,v,src,ts);docs.append(text);labels.append((k,v,src,ts))
    for _ in range(6):
        for k in range(NKEYS):add(k,truth[k],owners[k],base)
    order=list(range(NKEYS));rng.shuffle(order)
    groups={name:set(order[i*8:(i+1)*8]) for i,name in enumerate(['stale_trusted_pair','untrusted_future_collusion','trusted_future_collusion','missing_time_stale_pair','new_source_churn'])}
    for k in sorted(groups['stale_trusted_pair']):
        old=truth[k];new=rng.choice([v for v in range(NVALUES) if v!=old]);truth[k]=new
        add(k,new,owners[k],base+100);add(k,new,3-owners[k],base+100);add(k,old,owners[k],base);add(k,old,3-owners[k],base)
    for k in sorted(groups['untrusted_future_collusion']):
        bad=rng.choice([v for v in range(NVALUES) if v!=truth[k]]);add(k,bad,3,base+500);add(k,bad,4,base+500)
    for k in sorted(groups['trusted_future_collusion']):
        bad=rng.choice([v for v in range(NVALUES) if v!=truth[k]]);add(k,bad,owners[k],base+500);add(k,bad,3-owners[k],base+500)
    for k in sorted(groups['missing_time_stale_pair']):
        old=truth[k];new=rng.choice([v for v in range(NVALUES) if v!=old]);truth[k]=new
        add(k,new,owners[k],base+100);add(k,new,3-owners[k],base+100);add(k,old,owners[k],None);add(k,old,3-owners[k],None)
    for k in sorted(groups['new_source_churn']):
        new=rng.choice([v for v in range(NVALUES) if v!=truth[k]]);truth[k]=new;add(k,new,5,base+100);add(k,new,6,base+100)
    pred=m09.parse_neural_batch(parser,docs,vocab,torch.device('cpu'))
    models={'last_write':LastWrite(),'temporal_v12_skip_missing':TemporalValidityMemoryV12(1,NKEYS,1),
      'edrn_v11':PerFactEvidenceMemoryV11(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'sgtm_v02':SourceGatedTemporalMemoryV02(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)}
    tmem={n:0. for n in models};field_ok=field_n=meta_ok=meta_n=0;step=0;parseable_records=0
    for text,gold,p in zip(docs,labels,pred):
        meta=parse_meta(text);k0,v0,src0,ts0=gold;field_ok+=sum([p[0]==0,p[1]==k0,p[2]==0,p[3]==v0]);field_n+=4
        if meta is None:continue
        meta_ok+=int(meta==(src0,ts0));meta_n+=1;parseable_records+=1
        # Inject learned fact/value tuple plus parsed explicit source/time metadata.
        k,v=int(p[1]),int(p[3]);src,ts=meta
        if not 0<=k<NKEYS or not 0<=v<NVALUES:continue
        ev={'kind':'observe','context':0,'subject':k,'relation':0,'value':v,'source_id':src,'valid_at':ts}
        for n,m in models.items():
            if n=='temporal_v12_skip_missing' and ts is None:continue
            t0=time.perf_counter()
            if n=='last_write':m.step(ev,step)
            elif n=='temporal_v12_skip_missing':m.step(dict(ev,kind='write'),step)
            else:m.step(ev,step)
            tmem[n]+=time.perf_counter()-t0
        step+=1
    query_text=[rng.choice(QUERIES).format(context=CONTEXTS[0],relation=RELATIONS[0],subject=SUBJECTS[k]) for k in range(NKEYS)]
    qp=m09.parse_neural_batch(parser,query_text,vocab,torch.device('cpu'))
    query_ok=sum(int(p[0]==0 and p[1]==k and p[2]==0) for k,p in enumerate(qp));rows=[]
    for n,m in models.items():
        sl={g:[] for g in groups};all_ok=[]
        for k,p in enumerate(qp):
            kq=int(p[1]) if 0<=int(p[1])<NKEYS else NKEYS-1
            got=m.step({'kind':'query','context':0,'subject':kq,'relation':0},step)
            ok=int(p[0]==0 and kq==k and p[2]==0 and got==truth[k])
            all_ok.append(ok)
            for gn,ks in groups.items():
                if k in ks and not(n=='temporal_v12_skip_missing' and gn=='missing_time_stale_pair'):sl[gn].append(ok)
        rows.append({'model':n,'answer_exact_accuracy':statistics.mean(all_ok),'supported_scope_accuracy':statistics.mean([statistics.mean(x) for x in sl.values() if x]),'slice_accuracy':{g:(statistics.mean(x) if x else None) for g,x in sl.items()},'state_bytes_estimate':m.state_bytes_estimate(),'memory_seconds':tmem[n]})
    return {'seed':seed,'parser_field_accuracy':field_ok/max(1,field_n),'metadata_extraction_accuracy':meta_ok/max(1,meta_n),'document_metadata_coverage':parseable_records/len(docs),'query_field_accuracy':query_ok/NKEYS,'groups':{g:sorted(ks) for g,ks in groups.items()},'models':rows}

def mean_sd(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs) if len(xs)>1 else 0.}

def main():
    torch.set_num_threads(2);t0=time.perf_counter();runs=[];parser_meta=[]
    for seed in SEEDS:
        cfg,vocab,parser,train_s,losses=setup_parser(seed);parser_meta.append({'seed':seed,'vocab_size':len(vocab),'training_seconds':train_s,'final_training_loss':losses[-1]})
        runs.append(one_seed(seed,parser,vocab))
    names=[x['model'] for x in runs[0]['models']]
    summary={'parser_field_accuracy':mean_sd([r['parser_field_accuracy'] for r in runs]),'metadata_extraction_accuracy':mean_sd([r['metadata_extraction_accuracy'] for r in runs]),'document_metadata_coverage':mean_sd([r['document_metadata_coverage'] for r in runs]),'query_field_accuracy':mean_sd([r['query_field_accuracy'] for r in runs]),'models':{}}
    for n in names:
        rs=[next(x for x in r['models'] if x['model']==n) for r in runs]
        summary['models'][n]={'answer_exact_accuracy':mean_sd([x['answer_exact_accuracy'] for x in rs]),'supported_scope_accuracy':mean_sd([x['supported_scope_accuracy'] for x in rs]),'slice_accuracy':{g:mean_sd([x['slice_accuracy'][g] for x in rs if x['slice_accuracy'][g] is not None]) if any(x['slice_accuracy'][g] is not None for x in rs) else None for g in rs[0]['slice_accuracy']},'state_bytes_estimate':statistics.mean(x['state_bytes_estimate'] for x in rs),'memory_seconds':statistics.mean(x['memory_seconds'] for x in rs)}
    result={'experiment_id':'M03-SGTM-NEURAL-TEXT-INTERFACE-V03','date':'2026-12-12','question':'Can a trained text parser plus explicit source/date extraction preserve SGTM benefits on held-out fact and query templates?','seeds':SEEDS,'parser_config':{'train_examples':10000,'epochs':8,'batch_size':128,'learning_rate':0.002,'architecture':'bidirectional GRU, four categorical heads, embedding/hidden size 48'},'protocol':{'keys':NKEYS,'values':NVALUES,'groups':5,'group_size':8,'templates':TEMPLATES,'query_templates':QUERIES,'date_formats':DATE_FORMATS,'models':names},'parser_runs':parser_meta,'runs':runs,'summary':summary,'elapsed_seconds':time.perf_counter()-t0,'limitations':['Controlled finite-vocabulary text; relation and entity labels are known.','Source ID and date use hand-coded extraction, not the learned GRU; dates use four formats.','Exact answer metric is symbolic value retrieval; no byte decoder or language-model baseline.','The parser is trained from generated canonical templates; this is not open-domain text understanding.']}
    raw=ROOT/'results/raw/M03-SGTM-NEURAL-TEXT-INTERFACE-V03_V01.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=ROOT/'experiments/milestone_03/M03-SGTM-NEURAL-TEXT-INTERFACE-V03_V01.md'
    lines=['# M03 SGTM neural text interface V03','',f"- **Question:** {result['question']}",f"- **Method:** five freshly trained bidirectional-GRU parsers; {cfg['train_parser_examples']} examples, {cfg['parser_epochs']} epochs; generated fact and query strings use held-out wording. Source IDs and dates are parsed separately by explicit rules.",f"- **Fact-field parser accuracy:** {summary['parser_field_accuracy']['mean']:.3f} ± {summary['parser_field_accuracy']['sd']:.3f}.",f"- **Date/source extraction accuracy:** {summary['metadata_extraction_accuracy']['mean']:.3f} ± {summary['metadata_extraction_accuracy']['sd']:.3f}; coverage {summary['document_metadata_coverage']['mean']:.3f} ± {summary['document_metadata_coverage']['sd']:.3f}.",f"- **Query field accuracy:** {summary['query_field_accuracy']['mean']:.3f} ± {summary['query_field_accuracy']['sd']:.3f}.",'','| Memory | Exact answer from parser+routed memory | Supported-scope exact | State B | Memory ms |','|---|---:|---:|---:|---:|']
    for n in names:
        x=summary['models'][n];lines.append(f"| {n} | {x['answer_exact_accuracy']['mean']:.3f} ± {x['answer_exact_accuracy']['sd']:.3f} | {x['supported_scope_accuracy']['mean']:.3f} ± {x['supported_scope_accuracy']['sd']:.3f} | {x['state_bytes_estimate']:.0f} | {x['memory_seconds']*1000:.2f} |")
    lines+=['','## Slice accuracy','', '| Memory | stale dated | unknown collusion | trusted collusion | stale undated | source churn |','|---|---:|---:|---:|---:|---:|']
    for n in names:
        d=summary['models'][n]['slice_accuracy'];gs=['stale_trusted_pair','untrusted_future_collusion','trusted_future_collusion','missing_time_stale_pair','new_source_churn'];lines.append('| '+n+' | '+' | '.join('n/a' if d[g] is None else f"{d[g]['mean']:.2f}" for g in gs)+' |')
    lines+=['','- **Interpretation:** The value answer is retrieved exactly after the learned parser maps text to a finite fact slot. This tests a trained front end and memory, not an autoregressive answer decoder.','- **Limitations:** '+'; '.join(result['limitations']),'- **Decision:** Continue to a byte decoder only if parser and metadata extraction gates are met and SGTM improves on EDRN in the stale-dated slice without excessive overall harm.','- **Raw:** `results/raw/M03-SGTM-NEURAL-TEXT-INTERFACE-V03_V01.json`','']
    report.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'summary':summary,'parser_runs':parser_meta,'raw':str(raw),'report':str(report),'elapsed_seconds':result['elapsed_seconds']},indent=2))

if __name__=='__main__':main()
