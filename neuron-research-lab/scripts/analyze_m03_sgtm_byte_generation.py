"""Aggregate the two fresh-seed SGTM byte-generation blocks."""
import csv, json, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
files=[]
for ver in ('02','03'):
    files.extend(sorted((ROOT/'results/raw').glob(f'M03-SGTM-BYTE-GENERATION-V{ver}_*.json')))
runs=[]
for p in files:runs.extend(json.loads(p.read_text(encoding='utf-8'))['runs'])
routes=['direct','last_write','edrn_v11','sgtm_v02']
def ms(xs):return {'mean':statistics.mean(xs),'sd':statistics.stdev(xs)}
summary={}
for route in routes:
    rr=[r for r in runs if r['condition']==route]
    summary[route]={'exact':ms([r['generation']['exact_match'] for r in rr]),
      'answer_nll':ms([r['teacher_forced']['answer_byte_nll'] for r in rr]),
      'prose_ppl':ms([r['prose_perplexity'] for r in rr]),
      'train_sec':ms([r['training_seconds'] for r in rr])}
by_seed={}
for seed in sorted({r['seed'] for r in runs}):
    m={r['condition']:r for r in runs if r['seed']==seed}
    by_seed[seed]={'nll_gain':m['edrn_v11']['teacher_forced']['answer_byte_nll']-m['sgtm_v02']['teacher_forced']['answer_byte_nll'],
      'exact_gain':m['sgtm_v02']['generation']['exact_match']-m['edrn_v11']['generation']['exact_match'],
      'prose_ppl_delta':m['sgtm_v02']['prose_perplexity']-m['edrn_v11']['prose_perplexity']}
nll=ms([x['nll_gain'] for x in by_seed.values()]); exact=ms([x['exact_gain'] for x in by_seed.values()]); prose=ms([x['prose_ppl_delta'] for x in by_seed.values()])
out={'n_seeds':len(by_seed),'summary':summary,'paired_sgtm_minus_edrn':{'answer_nll_gain':nll,'exact_generation_gain':exact,'prose_ppl_delta':prose,'nll_positive_seeds':sum(x['nll_gain']>0 for x in by_seed.values()),'exact_positive_seeds':sum(x['exact_gain']>0 for x in by_seed.values())},'by_seed':by_seed}
processed=ROOT/'results/processed/M03-SGTM-BYTE-GENERATION-COMBINED_V01.json';processed.parent.mkdir(parents=True,exist_ok=True);processed.write_text(json.dumps(out,indent=2),encoding='utf-8')
rows=[]
for route in routes:
    s=summary[route];rows.append({'route':route,'seeds':len([r for r in runs if r['condition']==route]),'exact_generation_mean':s['exact']['mean'],'exact_generation_sd':s['exact']['sd'],'answer_byte_nll_mean':s['answer_nll']['mean'],'answer_byte_nll_sd':s['answer_nll']['sd'],'prose_ppl_mean':s['prose_ppl']['mean'],'prose_ppl_sd':s['prose_ppl']['sd'],'train_seconds_mean':s['train_sec']['mean'],'decoder_parameters':77568,'parser_parameters':39082})
with (ROOT/'results/leaderboard/m03_sgtm_byte_generation.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
table='\n'.join(f"| {r} | {summary[r]['exact']['mean']:.3f} ± {summary[r]['exact']['sd']:.3f} | {summary[r]['answer_nll']['mean']:.3f} ± {summary[r]['answer_nll']['sd']:.3f} | {summary[r]['prose_ppl']['mean']:.2f} ± {summary[r]['prose_ppl']['sd']:.2f} |" for r in routes)
report=ROOT/'experiments/milestone_03/M03-SGTM-BYTE-GENERATION-COMBINED_V01.md'
report.write_text(f'''# M03 SGTM byte generation — two fresh-seed blocks

- **Method:** Two independent five-seed blocks; four matched routes; 120 decoder updates per route; 77,568 decoder parameters plus a shared 39,082-parameter trained parser. Generated finite-vocabulary facts use rule-based source/date metadata extraction. Decoder receives a learned value embedding, with no answer-byte hints. Each route receives identical Tiny Shakespeare prose batches.

| Route | Exact free generation | Teacher-forced answer-byte NLL | Prose perplexity |
|---|---:|---:|---:|
{table}

Paired SGTM minus EDRN: answer-NLL improvement **{nll['mean']:.3f} ± {nll['sd']:.3f} nats/byte**, positive on **{out['paired_sgtm_minus_edrn']['nll_positive_seeds']}/10 seeds**. Exact-generation gain **{exact['mean']*100:+.2f} ± {exact['sd']*100:.2f} pp**, positive on **{out['paired_sgtm_minus_edrn']['exact_positive_seeds']}/10 seeds**. Paired prose-PPL delta {prose['mean']:+.3f} ± {prose['sd']:.3f}.

**Interpretation:** SGTM consistently improves teacher-forced answer likelihood, but exact free-generation remains near zero. This does not demonstrate a usable generation gain. The 250-step V01 CPU pilot was stopped after two routes and is preserved separately.

**Limitations:** Controlled generated facts; source/date parser is rule-based; no open-domain generation. Structured memory state bytes were not captured in this decoder runner; see prior stress reports. The byte-GRU routes use matched steps and prose batches.

**Decision:** Keep the conditional-likelihood signal as a hypothesis, but do not call this a byte-generation breakthrough. Next improve decoder learning/conditioning and require nontrivial exact free generation before claiming text-generation progress.

Combined raw summary: `results/processed/M03-SGTM-BYTE-GENERATION-COMBINED_V01.json`; per-block raw files: `results/raw/M03-SGTM-BYTE-GENERATION-V02_20261212_134148.json` and `...V03_20261212_135309.json`.
''',encoding='utf-8')
# Dependency-free two-panel SVG: exact generation and teacher-forced NLL.
W,H=920,500;colors=['#8995a3','#4c78a8','#f2a541','#27866e'];labels=['Direct','Last-write','EDRN V1.1','SGTM V0.2'];svg=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="500" viewBox="0 0 920 500">','<rect width="100%" height="100%" fill="#fff"/>','<text x="32" y="34" font-family="Arial" font-size="22" font-weight="bold">SGTM byte decoder: 10 paired seeds</text>']
for panel,(metric,title,y0,maxv) in enumerate([('exact','Exact free-generation match',85,.10),('answer_nll','Teacher-forced answer-byte NLL',300,1.6)]):
    svg.append(f'<text x="60" y="{y0-18}" font-family="Arial" font-size="15">{title}</text>')
    for tick in range(5):
        val=maxv*tick/4;y=y0+125*(1-tick/4);svg += [f'<line x1="85" y1="{y}" x2="850" y2="{y}" stroke="#dce2e8"/>',f'<text x="74" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{val:.2f}</text>']
    for i,r in enumerate(routes):
        x=120+i*180;v=summary[r]['exact']['mean'] if metric=='exact' else summary[r]['answer_nll']['mean'];h=v/maxv*125;y=y0+125-h
        svg.append(f'<rect x="{x}" y="{y:.1f}" width="100" height="{h:.1f}" fill="{colors[i]}"/>')
        svg.append(f'<text x="{x+50}" y="{y-5:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{v:.3f}</text>')
        if panel==1:svg.append(f'<text x="{x+50}" y="{y0+145}" text-anchor="middle" font-family="Arial" font-size="12">{labels[i]}</text>')
svg.append('</svg>');plot=ROOT/'results/plots/M03-SGTM-BYTE-GENERATION-COMBINED_V01.svg';plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text('\n'.join(svg),encoding='utf-8')
print(json.dumps({'paired':out['paired_sgtm_minus_edrn'],'report':str(report),'plot':str(plot)},indent=2))
