"""Run SGTM on generated dated documents via lexicon-based text extraction."""
from __future__ import annotations
import json,random,re,statistics,sys,time
from datetime import date,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

SEEDS=[16001,16007,16033,16057,16063];NKEYS=40;NVALUES=3
DATE_FORMATS=['%Y-%m-%d','%B %d, %Y','%d %b %Y','%m/%d/%Y']
FACT_TEMPLATES=[
 'Archive-{source}: for {subject}, status is {value}; effective {date}.',
 'As of {date}, the status for {subject} reads {value}, according to Archive-{source}.',
 '{subject} has status {value} since {date} (reported by Archive-{source}).',
 'Record {subject} / status / {value}; valid starting {date}; source Archive-{source}.',
 'The register lists {value} as {subject} status from {date}. Filed by Archive-{source}.']
QUERY_TEMPLATES=['What status is filed for {subject}?','{subject} — which status is current?','Retrieve the status of {subject}.']
DATE_RE=re.compile(r'\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|[A-Z][a-z]+ \d{1,2}, \d{4}|\d{1,2} [A-Z][a-z]{2} \d{4})\b')
SUBJECT_RE=re.compile(r'\bitem\d{2}\b')

def parse_document(text):
    sm=SUBJECT_RE.search(text);source=re.search(r'Archive-(\d+)',text,re.I);dm=DATE_RE.search(text)
    if not sm: return None
    subject=int(sm.group()[4:]);value=None
    for suffix,vi in [('a',0),('b',1),('c',2)]:
        if f'code{subject:02d}{suffix}' in text.lower():value=vi;break
    if value is None:return None
    valid_at=None
    if dm:
        for fmt in DATE_FORMATS:
            try:valid_at=datetime.strptime(dm.group(),fmt).date().toordinal();break
            except ValueError:pass
        if valid_at is None:return None
    if source is None:return None
    return {'subject':subject,'value':value,'valid_at':valid_at,'source_id':int(source.group(1))}

def parse_question(text):
    m=SUBJECT_RE.search(text)
    return int(m.group()[4:]) if m else None

def render(rng,key,value,source,valid_at,template=None):
    if valid_at is None:ds=''
    else:
        dt=date.fromordinal(valid_at);ds=dt.strftime(rng.choice(DATE_FORMATS))
    if template is None:template=rng.choice(FACT_TEMPLATES)
    # Missing date uses alternate surface wording while preserving all other evidence.
    text=template.format(subject=f'item{key:02d}',value=f'code{key:02d}{"abc"[value]}',source=source,date=ds)
    if valid_at is None:text=text.replace('effective .','effective date unavailable.').replace('As of , ','').replace(' since  (',' (').replace('valid starting ; ','').replace('from .','with date unavailable.')
    return text

class LastWrite:
    def __init__(self):self.v=[None]*NKEYS
    def step(self,e,t):
        if e['kind']=='query':return self.v[e['subject']]
        self.v[e['subject']]=e['value']
    def state_bytes_estimate(self):return sys.getsizeof(self.v)+sum(sys.getsizeof(x) for x in self.v)

def trial(seed):
    rng=random.Random(seed);truth=[rng.randrange(NVALUES) for _ in range(NKEYS)];owners=[1 if k<NKEYS//2 else 2 for k in range(NKEYS)]
    models={'last_write':LastWrite(),'temporal_v12_skip_missing':TemporalValidityMemoryV12(1,NKEYS,1),
      'edrn_v11':PerFactEvidenceMemoryV11(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
      'sgtm_v02':SourceGatedTemporalMemoryV02(1,NKEYS,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)}
    seconds={n:0. for n in models};n_docs=n_parsed=n_fields=0;step=0
    def send(key,val,source,ts):
        nonlocal n_docs,n_parsed,n_fields,step
        raw=render(rng,key,val,source,ts);ex=parse_document(raw);n_docs+=1
        if ex is None:return
        n_parsed+=1;n_fields+=3
        ev={'kind':'observe','context':0,'subject':ex['subject'],'relation':0,'value':ex['value'],'source_id':ex['source_id'],'valid_at':ex['valid_at']}
        for name,m in models.items():
            if name=='temporal_v12_skip_missing' and ex['valid_at'] is None:continue
            t0=time.perf_counter()
            if name=='last_write':m.step(ev,step)
            elif name=='temporal_v12_skip_missing':m.step(dict(ev,kind='write'),step)
            else:m.step(ev,step)
            seconds[name]+=time.perf_counter()-t0
        step+=1
    base=date(2021,1,1).toordinal()
    # source-trust warmup, with text template and date formatting randomized per observation
    for rep in range(6):
        for k in range(NKEYS):send(k,truth[k],owners[k],base)
    order=list(range(NKEYS));rng.shuffle(order)
    groups={name:set(order[i*8:(i+1)*8]) for i,name in enumerate(['stale_trusted_pair','untrusted_future_collusion','trusted_future_collusion','missing_time_stale_pair','new_source_churn'])}
    for k in sorted(groups['stale_trusted_pair']):
        old=truth[k];new=rng.choice([v for v in range(NVALUES) if v!=old]);truth[k]=new
        send(k,new,owners[k],base+100);send(k,new,3-owners[k],base+100)
        send(k,old,owners[k],base);send(k,old,3-owners[k],base)
    for k in sorted(groups['untrusted_future_collusion']):
        bad=rng.choice([v for v in range(NVALUES) if v!=truth[k]])
        send(k,bad,3,base+500);send(k,bad,4,base+500)
    for k in sorted(groups['trusted_future_collusion']):
        bad=rng.choice([v for v in range(NVALUES) if v!=truth[k]])
        send(k,bad,owners[k],base+500);send(k,bad,3-owners[k],base+500)
    for k in sorted(groups['missing_time_stale_pair']):
        old=truth[k];new=rng.choice([v for v in range(NVALUES) if v!=old]);truth[k]=new
        send(k,new,owners[k],base+100);send(k,new,3-owners[k],base+100)
        send(k,old,owners[k],None);send(k,old,3-owners[k],None)
    for k in sorted(groups['new_source_churn']):
        new=rng.choice([v for v in range(NVALUES) if v!=truth[k]]);truth[k]=new
        send(k,new,5,base+100);send(k,new,6,base+100)
    # Held-out question forms go through the same text parser before retrieval.
    query_ok=0;by_model={n:{} for n in models}
    for gn,keys in groups.items():
        qok=0
        for k in keys:
            q=rng.choice(QUERY_TEMPLATES).format(subject=f'item{k:02d}')
            parsed_key=parse_question(q);qok+=parsed_key==k
            for n,m in models.items():
                if n=='temporal_v12_skip_missing' and gn=='missing_time_stale_pair':continue
                got=m.step({'kind':'query','context':0,'subject':parsed_key if parsed_key is not None else NKEYS-1,'relation':0},step)
                by_model[n].setdefault(gn,[]).append(int(parsed_key==k and got==truth[k]))
        query_ok+=qok
    rows=[]
    for n,m in models.items():
        slices={g:statistics.mean(vals) if vals else None for g,vals in by_model[n].items()}
        valid=[v for v in slices.values() if v is not None]
        rows.append({'model':n,'accuracy_supported_scope':statistics.mean(valid) if valid else None,'slice_accuracy':slices,'state_bytes_estimate':m.state_bytes_estimate(),'memory_seconds':seconds[n]})
    return {'seed':seed,'document_extraction_coverage':n_parsed/max(1,n_docs),'query_extraction_accuracy':query_ok/(NKEYS),'groups':{k:sorted(v) for k,v in groups.items()},'models':rows,'document_count':n_docs}

def main():
    t0=time.perf_counter();runs=[trial(s) for s in SEEDS];names=[r['model'] for r in runs[0]['models']]
    summary={'document_extraction_coverage':{'mean':statistics.mean(r['document_extraction_coverage'] for r in runs),'sd':statistics.stdev(r['document_extraction_coverage'] for r in runs)},'query_extraction_accuracy':{'mean':statistics.mean(r['query_extraction_accuracy'] for r in runs),'sd':statistics.stdev(r['query_extraction_accuracy'] for r in runs)}}
    summary['models']={}
    for n in names:
        items=[next(x for x in r['models'] if x['model']==n) for r in runs]
        slice_summary={}
        for g in runs[0]['models'][0]['slice_accuracy']:
            vals=[x['slice_accuracy'].get(g) for x in items if x['slice_accuracy'].get(g) is not None]
            slice_summary[g]=None if not vals else {'mean':statistics.mean(vals),'sd':statistics.stdev(vals) if len(vals)>1 else 0.}
        summary['models'][n]={'accuracy_supported_scope':{'mean':statistics.mean(x['accuracy_supported_scope'] for x in items),'sd':statistics.stdev(x['accuracy_supported_scope'] for x in items)},'slice_accuracy':slice_summary,'state_bytes_estimate':statistics.mean(x['state_bytes_estimate'] for x in items),'memory_seconds':statistics.mean(x['memory_seconds'] for x in items)}
    result={'experiment_id':'M03-SGTM-TEXT-DOCUMENTS-V01','date':'2026-12-12','question':'Can lexical extraction of claims and dates from held-out generated document wording preserve SGTM’s mixed-stream memory gain?','hypothesis':'A vocabulary-grounded slot/date extractor can recover facts across varied wording without exact sentence templates, allowing SGTM to retain the stale-corroboration advantage in a text-mediated pipeline.','seeds':SEEDS,'config':{'keys':NKEYS,'values_per_key':NVALUES,'warmup_repeats':6,'templates':FACT_TEMPLATES,'query_templates':QUERY_TEMPLATES,'date_formats':DATE_FORMATS,'groups':{k:8 for k in ['stale_trusted_pair','untrusted_future_collusion','trusted_future_collusion','missing_time_stale_pair','new_source_churn']}},'runs':runs,'summary':summary,'elapsed_seconds':time.perf_counter()-t0,'limitations':['Controlled generated text and known lexicon; extractor is dictionary-based, not learned or open-domain.','Source ID is explicitly named in documents; date parser supports four fixed formats.','No neural byte-answer decoder or byte-GRU comparison; answer operation is exact value retrieval.','TVM missing-time aggregate excludes missing-date questions.']}
    raw=ROOT/'results/raw/M03-SGTM-TEXT-DOCUMENTS-V01_V01.json';raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=ROOT/'experiments/milestone_03/M03-SGTM-TEXT-DOCUMENTS-V01_V01.md'
    lines=[f"# M03 SGTM text documents V01",'',f"- **Question:** {result['question']}",f"- **Method:** Five seeds; {NKEYS} fact slots; five document groups; five held-out-style fact forms, three query forms, four date formats. A lexicon matcher extracts entity/value, date parser extracts supported dates, and source ID is read from the document.",f"- **Document extraction coverage:** {summary['document_extraction_coverage']['mean']:.3f} ± {summary['document_extraction_coverage']['sd']:.3f}.",f"- **Query extraction accuracy:** {summary['query_extraction_accuracy']['mean']:.3f} ± {summary['query_extraction_accuracy']['sd']:.3f}.",'','| Model | Supported-scope exact answer | State (B) | Memory time (ms) |','|---|---:|---:|---:|']
    for n in names:
        x=summary['models'][n];lines.append(f"| {n} | {x['accuracy_supported_scope']['mean']:.3f} ± {x['accuracy_supported_scope']['sd']:.3f} | {x['state_bytes_estimate']:.0f} | {x['memory_seconds']*1000:.3f} |")
    lines+=['','## Slice accuracy','', '| Model | stale dated | unknown collusion | trusted collusion | stale undated | source churn |','|---|---:|---:|---:|---:|---:|']
    aliases=['stale_trusted_pair','untrusted_future_collusion','trusted_future_collusion','missing_time_stale_pair','new_source_churn']
    for n in names:
        d=summary['models'][n]['slice_accuracy'];vals=[None if d[g] is None else d[g]['mean'] for g in aliases];lines.append('| '+n+' | '+' | '.join('n/a' if v is None else f'{v:.2f}' for v in vals)+' |')
    lines+=['','- **Interpretation:** Text is routed through a vocabulary and date extractor, then memory returns the exact value string. This is text-mediated retrieval, not learned language generation.', '- **Limitations:** '+ '; '.join(result['limitations']),'- **Decision:** If document extraction coverage is high and SGTM retains gains over EDRN, proceed to a neural byte-answer decoder; otherwise improve/reject the extractor-memory path.','- **Raw:** `results/raw/M03-SGTM-TEXT-DOCUMENTS-V01_V01.json`','']
    report.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'summary':summary,'raw':str(raw),'report':str(report),'elapsed_seconds':result['elapsed_seconds']},indent=2))

if __name__=='__main__':main()
