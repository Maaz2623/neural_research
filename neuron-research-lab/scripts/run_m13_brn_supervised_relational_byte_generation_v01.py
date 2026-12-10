"""M13: test BRN as primary memory with clean/mixed value-rendering training."""
from __future__ import annotations
import csv, importlib.util, json, platform, random, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
EXP="M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01"

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def mean_sd(xs):
    if not xs:return {"mean":None,"sd":None,"per_seed":[]}
    return {"mean":float(np.mean(xs)),"sd":float(np.std(xs,ddof=1)) if len(xs)>1 else 0.,"per_seed":[float(x) for x in xs]}

def value_rows(rows,mode,seed,fraction):
    out=[];rng=random.Random(seed+734009)
    for row in rows:
        r=dict(row);oracle=int(r["target_value"]);retrieved=int(r["memory_value"])
        if mode=="clean":r["memory_value"]=oracle
        elif mode in ("mixed","mixed80") and rng.random()<(0.8 if mode=="mixed80" else fraction):r["memory_value"]=oracle
        out.append(r)
    return out

def corrupted_clean_rows(rows,seed,fraction):
    rng=random.Random(seed+99871);out=[]
    for row in rows:
        r=dict(row);target=int(r["target_value"]);r["memory_value"]=target
        if rng.random()<fraction:
            observed=int(row["memory_value"])
            r["memory_value"]=observed if observed>=0 and observed!=target else rng.choice([v for v in range(48) if v!=target])
        out.append(r)
    return out

def uncertainty_rows(rows,seed,fraction=.25):
    rng=random.Random(seed+32191);out=[]
    for row in rows:
        r=dict(row);target=int(r["target_value"]);actual=int(r["memory_value"])
        if rng.random()<fraction:
            wrong=actual if actual>=0 and actual!=target else rng.choice([v for v in range(48) if v!=target])
            r["memory_value"]=wrong;r["confidence"]=0.05
        else:
            r["memory_value"]=target;r["confidence"]=1.0
        out.append(r)
    return out

def matched_corruption_rows(rows,seed,fraction=.25,mark_uncertain=False):
    """Identical target-clean/corrupt values; only the confidence marker differs."""
    rng=random.Random(seed+32191);out=[]
    for row in rows:
        r=dict(row);target=int(r['target_value']);actual=int(r['memory_value']);corrupt=rng.random()<fraction
        if corrupt:
            wrong=actual if actual>=0 and actual!=target else rng.choice([v for v in range(48) if v!=target])
            r['memory_value']=wrong
        else:
            r['memory_value']=target
        r['confidence']=0.05 if (corrupt and mark_uncertain) else 1.0
        r['synthetic_corruption']=bool(corrupt)
        out.append(r)
    return out

def actual_retrieval_corruption_rows(rows,seed,fraction=.25,mark_uncertain=False):
    """Corrupt actual retrievals in place; no target-clean ID is injected."""
    rng=random.Random(seed+482917);out=[]
    for row in rows:
        r=dict(row);target=int(r['target_value']);corrupt=rng.random()<fraction
        if corrupt:
            r['memory_value']=rng.choice([v for v in range(48) if v!=target])
            if mark_uncertain:r['confidence']=0.05
        r['synthetic_corruption']=bool(corrupt)
        out.append(r)
    return out

def fit_confidence_calibrator(rows, bins=10, prior=2.0):
    """Fit a smoothed empirical P(retrieval correct | reported confidence)."""
    edges=np.linspace(0.,1.,bins+1);counts=np.zeros(bins);correct=np.zeros(bins)
    for r in rows:
        c=float(np.clip(r['confidence'],0.,1.));b=min(bins-1,int(c*bins))
        counts[b]+=1;correct[b]+=int(int(r['memory_value'])==int(r['target_value']))
    rates=[]
    for b in range(bins):
        # Beta(1,1) prior prevents empty/small bins becoming hard certainty.
        rates.append((correct[b]+prior*.5)/(counts[b]+prior))
    return edges,rates,counts.tolist(),correct.tolist()

def calibrated_rows(rows, calibrator, hard=False):
    edges,rates,_,_=calibrator;out=[]
    for row in rows:
        r=dict(row);b=min(len(rates)-1,int(np.clip(float(r['confidence']),0.,1.)*len(rates)))
        p=float(rates[b]);r['confidence']=float(p >= .5) if hard else p;out.append(r)
    return out

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--config",default="experiment_configs/m13_brn_supervised_relational_byte_generation_v01.json");ap.add_argument("--pilot",action="store_true");args=ap.parse_args()
    cp=Path(args.config);cp=cp if cp.is_absolute() else ROOT/cp;cfg=json.loads(cp.read_text(encoding="utf-8-sig"))
    exp=cfg.get("experiment_id",EXP)
    m11=load_module("m11_runner_for_m13",ROOT/"scripts/run_m11_relational_state_generation_v02.py")
    m10=m11.m10;txt=m10.txt
    src=json.loads((ROOT/cfg["source_config"]).read_text(encoding="utf-8-sig"));domain=json.loads((ROOT/cfg["domain_spec"]).read_text(encoding="utf-8-sig"))
    basecfg=src.copy();basecfg.update({"domain_spec":cfg["domain_spec"],"heldout_template_variant":cfg["template_variant"],"seeds":cfg["seeds"],"train_parser_examples":cfg["train_parser_examples"],"parser_epochs":cfg["parser_epochs"],"parser_batch_size":cfg["parser_batch_size"],"parser_learning_rate":cfg["parser_learning_rate"],"train_episodes":cfg["train_episodes"],"test_episodes":cfg["test_episodes"],"noise_rates":cfg["noise_rates"],"revision_probability":cfg["revision_probability"],"updates_per_episode":cfg["updates_per_episode"],"parser_augmentation":"balanced_role_paraphrases_v1","_run_exp":EXP})
    for k in ("steps","batch_size","context_length","hidden_size","learning_rate","weight_decay","eval_batches","generation_max_bytes","cpu_threads"):basecfg[k]=cfg[k]
    txt.SUBJECTS[:]=domain["subjects_text"];txt.CONTEXTS[:]=domain["contexts_text"];txt.RELATIONS[:]=domain["relations_text"];txt.VALUES[:]=domain["values_by_relation"]
    if cfg.get('template_variant','ledger_v2')=='fieldnotes_v04':
        txt.FACT_HELDOUT=[lambda c,s,r,v:f"{c} docket: {s} // classification {r} — {v}.",lambda c,s,r,v:f"{s} reports {v} as {r} within {c}."]
        txt.QUERY_HELDOUT=[lambda c,s,r:f"{c} index: retrieve {r} linked with {s}.",lambda c,s,r:f"for {s}, what value is registered for {r} at {c}?"]
    elif cfg.get('template_variant')=='dispatch_v05':
        txt.FACT_HELDOUT=[lambda c,s,r,v:f"dispatch record :: {s} @ {c} carries {r} = {v}.",lambda c,s,r,v:f"{c} registry lists {v} under {r} for {s}."]
        txt.QUERY_HELDOUT=[lambda c,s,r:f"lookup {s} {r} / {c}; respond with stored value.",lambda c,s,r:f"which {r} is filed for {s} at {c}?"]
    else:
        txt.FACT_HELDOUT=[lambda c,s,r,v:f"ledger entry: {s} | {r} => {v} | site: {c}.",lambda c,s,r,v:f"at site {c}, record for {s} lists {r} as {v}."]
        txt.QUERY_HELDOUT=[lambda c,s,r:f"ledger lookup / site {c} / {s} / {r} ?",lambda c,s,r:f"retrieve the recorded {r} for {s} at {c}."]
    m10.configure_parser_augmentation(basecfg);txt.configure_base()
    torch.set_num_threads(cfg["cpu_threads"]);torch.set_num_interop_threads(1)
    corpus=(ROOT/basecfg["shakespeare_dataset"]).read_bytes();cut=int(.9*len(corpus));train_bytes=torch.tensor(list(corpus[:cut]));valid_bytes=torch.tensor(list(corpus[cut:]));vocab=txt.make_vocab(domain)
    routes=cfg["baseline_routes"];default_conditions=[("direct","direct",None),("last_write","last_write",None),("brn_global_retrieved","brn_global","retrieved"),("brn_confidence","brn_confidence",None),("edrn_stability_confidence","edrn_v04_stability_confidence",None),("brn_clean_value_warmstart","brn_global","clean"),("brn_half_clean_half_retrieved","brn_global","mixed"),("brn_80clean_20retrieved","brn_global","mixed80"),("brn_corrupt_10","brn_global","corrupt10"),("brn_corrupt_25","brn_global","corrupt25"),("brn_corrupt_40","brn_global","corrupt40"),("brn_uncertainty_25","brn_confidence","uncertainty25"),("brn_calibrated_confidence","brn_confidence","calibrated"),("brn_hard_confidence_gate","brn_confidence","calibrated_hard")]
    conditions=[tuple(x) for x in cfg.get('conditions',default_conditions)]
    seeds=[cfg["seeds"][0]] if args.pilot else cfg["seeds"]
    if args.pilot:
        basecfg.update({"seeds":seeds,"train_parser_examples":256,"parser_epochs":1,"train_episodes":1,"test_episodes":1,"steps":2,"batch_size":4,"eval_batches":1,"updates_per_episode":72})
        cfg.update({"steps":2,"batch_size":4,"eval_batches":1,"experiment_id":EXP+"-PILOT"})
    cfg["_stamp"]=datetime.now().astimezone().strftime("%Y%m%d_%H%M%S");cfg["_config_path"]=str(cp.relative_to(ROOT));cfg["pilot_only"]=bool(args.pilot)
    records=[];parser_rows=[];paired=[]
    for seed in seeds:
        parser,pt,pl,_=txt.base.train_parser({**domain,"train_parser_examples":basecfg["train_parser_examples"],"parser_epochs":basecfg["parser_epochs"],"batch_size":basecfg["parser_batch_size"],"learning_rate":basecfg["parser_learning_rate"]},vocab,seed,torch.device("cpu"))
        parser_params=sum(p.numel() for p in parser.parameters());parser_rows.append({"seed":seed,"seconds":pt,"parameters":parser_params,"final_loss":pl[-1] if pl else None})
        datasets={};dstats={}
        for split,count,offset,heldout in [("train",basecfg["train_episodes"],0,False),("test",basecfg["test_episodes"],90000,True)]:
            datasets[split],dstats[split]=m10.prepare_episodes(parser,vocab,basecfg,seed,count,offset,heldout,tuple(routes))
        train_brn=datasets["train"]["brn_global"];test_brn=datasets["test"]["brn_global"]
        # Reserve entire training episodes for calibration so the decoder never
        # trains on the examples used to estimate confidence reliability.
        confidence_train=datasets["train"]["brn_confidence"]
        has_calibrated_condition=any(mode in ('calibrated','calibrated_hard') for _,_,mode in conditions)
        calibration_count=max(1,basecfg['train_episodes']//4) if (not args.pilot and has_calibrated_condition) else 0
        calibration_eps=set(sorted({int(r['episode']) for r in confidence_train})[-calibration_count:]) if calibration_count else set()
        cal_rows=[r for r in confidence_train if int(r['episode']) in calibration_eps]
        dec_rows=[r for r in confidence_train if int(r['episode']) not in calibration_eps]
        calibrator=fit_confidence_calibrator(cal_rows,int(cfg.get('calibration_bins',10)),float(cfg.get('calibration_prior',2.0)))
        calibrated_train=calibrated_rows(dec_rows,calibrator)
        calibrated_test=calibrated_rows(datasets['test']['brn_confidence'],calibrator)
        hard_train=calibrated_rows(dec_rows,calibrator,hard=True)
        hard_test=calibrated_rows(datasets['test']['brn_confidence'],calibrator,hard=True)
        seed_runs=[]
        for name,model_route,mode in conditions:
            if mode in ('actual_corrupt_marked','actual_corrupt_unmarked'):
                tr=actual_retrieval_corruption_rows(dec_rows,seed,.25,mark_uncertain=(mode=='actual_corrupt_marked'))
            elif mode in ('matched_marked','matched_unmarked'):
                tr=matched_corruption_rows(dec_rows,seed,.25,mark_uncertain=(mode=='matched_marked'))
            elif mode=="clean":tr=value_rows(train_brn,mode,seed,cfg["mixed_clean_fraction"])
            elif mode in ("corrupt10","corrupt25","corrupt40"):tr=corrupted_clean_rows(train_brn,seed,int(mode[7:])/100.)
            elif mode=="uncertainty25":tr=uncertainty_rows(dec_rows,seed,.25)
            elif mode in ("calibrated","calibrated_hard"):tr=calibrated_train if mode=="calibrated" else hard_train
            elif mode in ("mixed","mixed80"):tr=value_rows(train_brn,mode,seed,cfg["mixed_clean_fraction"])
            elif mode=="retrieved":tr=train_brn
            elif model_route=="direct":tr=datasets["train"]["direct"]
            elif model_route=="last_write":tr=datasets["train"]["last_write"]
            elif model_route in ("brn_confidence","brn_confidence_late"):tr=dec_rows
            else:tr=datasets["train"]["edrn_v04_stability_confidence"]
            local=cfg.copy();local["_run_exp"]=f"{cfg['experiment_id']}-{name}"
            evaluation_route="brn_global" if name in ("brn_clean_value_warmstart","brn_half_clean_half_retrieved") else ("brn_confidence" if model_route in ('brn_confidence_explicit','brn_confidence_late') else model_route)
            te=calibrated_test if mode=="calibrated" else hard_test if mode=="calibrated_hard" else datasets["test"].get(evaluation_route,test_brn)
            rec=m11.train_one(model_route,local,seed,tr,te,train_bytes,valid_bytes)
            rec["condition"]=name;rec["model_route"]=model_route;rec["training_value_source"]=mode or model_route;rec["evaluation_memory_route"]=evaluation_route
            rec["retrieval_accuracy"]=dstats["test"][evaluation_route]["memory_retrieval_accuracy"]
            if mode in ("calibrated","calibrated_hard"):
                rec['confidence_calibration']={'edges':calibrator[0].tolist(),'reliability':calibrator[1],'bin_counts':calibrator[2],'bin_correct':calibrator[3],'heldout_calibration_episodes':sorted(calibration_eps)}
            rec["memory_state_bytes"]=dstats["test"][evaluation_route]["state_bytes"]
            rec["parser_accuracy"]=dstats["test"]["brn_global"]["parser_field_accuracy"]
            rec["parser_training_seconds"]=pt;rec["parser_parameters"]=parser_params;records.append(rec);seed_runs.append(rec)
            print(json.dumps({"seed":seed,"condition":name,"generation":rec["generation"],"retrieval_accuracy":rec["retrieval_accuracy"],"training_seconds":rec["training_seconds"]}),flush=True)
        by={r["condition"]:r for r in seed_runs};pair_row={"seed":seed}
        for lhs,rhs in cfg.get('paired_comparisons',[]):
            pair_row[f'{lhs}_minus_{rhs}']=by[lhs]['generation']['exact_match']-by[rhs]['generation']['exact_match']
        paired.append(pair_row)
        partial={"experiment_id":cfg["experiment_id"],"timestamp":cfg["_stamp"],"config":cfg,"completed_seeds":[x["seed"] for x in paired],"runs":records,"parser_runs":parser_rows,"paired":paired}
        (ROOT/"results/raw").mkdir(parents=True,exist_ok=True);(ROOT/"results/raw"/f"{cfg['experiment_id']}_PARTIAL_{cfg['_stamp']}.json").write_text(json.dumps(partial,indent=2),encoding="utf-8")
        print(f"completed paired seed {seed}",flush=True)
    names=[c[0] for c in conditions];summary={}
    for name in names:
        rr=[r for r in records if r["condition"]==name]
        summary[name]={"exact":mean_sd([r["generation"]["exact_match"] for r in rr]),"similarity":mean_sd([r["generation"]["char_similarity"] for r in rr]),"termination":mean_sd([r["generation"]["termination_rate"] for r in rr]),"throughput":mean_sd([r["generation"]["queries_per_second"] for r in rr]),"retrieval":mean_sd([r["retrieval_accuracy"] for r in rr if r["retrieval_accuracy"] is not None]),"state_bytes":mean_sd([r["memory_state_bytes"] for r in rr]),"parameters":rr[0]["parameters"],"training_seconds":mean_sd([r["training_seconds"] for r in rr]),"peak_rss_bytes":mean_sd([r["peak_rss_bytes"] for r in rr]),"prose_ppl":mean_sd([r["prose_perplexity"] for r in rr])}
        summary[name]["parameters_total_including_parser"]=rr[0]["parameters"]+int(np.mean([r["parser_parameters"] for r in rr]))
    effects={k:mean_sd([x[k] for x in paired]) for k in paired[0] if k!='seed'}
    run_lookup={}
    for r in records:run_lookup[(r["condition"],r["seed"])]=r
    primary_key=cfg.get('primary_comparison_key')
    primary_effect=effects.get(primary_key,{"mean":0.0,"per_seed":[]})
    baseline_name=cfg.get('primary_baseline')
    candidate_name=cfg.get('primary_candidate')
    ppl_ok=all(run_lookup[(candidate_name,seed)]["prose_perplexity"]<=run_lookup[(baseline_name,seed)]["prose_perplexity"]*1.02 for seed in seeds) if baseline_name and candidate_name else False
    screen_met=not args.pilot and primary_effect['mean']>=float(cfg.get('primary_min_gain',.05)) and sum(v>0 for v in primary_effect['per_seed'])>=int(cfg.get('primary_min_positive_seeds',3)) and ppl_ok
    raw={"experiment_id":cfg["experiment_id"],"timestamp":cfg["_stamp"],"config":cfg,"pilot_only":args.pilot,"environment":{"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),"cpu":platform.processor(),"device":"cpu","threads":cfg["cpu_threads"]},"dataset":{"domain":cfg["domain_spec"],"heldout_templates":cfg["template_variant"],"train_bytes":cut,"validation_bytes":len(corpus)-cut,"decoder_inputs_at_evaluation":"actual retrieved value IDs for all BRN variants; no oracle target IDs, answer bytes, or candidates"},"runs":records,"parser_runs":parser_rows,"paired":paired,"summary":summary,"paired_effects":effects,"decision_rule_screen_met":screen_met}
    stem=cfg["experiment_id"]+"_"+cfg["_stamp"]+("_PILOT" if args.pilot else "");rawpath=ROOT/"results/raw"/f"{stem}.json";rawpath.write_text(json.dumps(raw,indent=2),encoding="utf-8")
    if args.pilot:print(f"PILOT_RAW={rawpath}");return
    order=names;cols={"direct":"#596b7a","last_write":"#9b7d55","brn_global_retrieved":"#2563eb","brn_confidence":"#60a5fa","edrn_stability_confidence":"#d97706","brn_clean_value_warmstart":"#059669","brn_half_clean_half_retrieved":"#7c3aed","brn_80clean_20retrieved":"#14b8a6","brn_corrupt_10":"#f97316","brn_corrupt_25":"#dc2626","brn_corrupt_40":"#9333ea","brn_uncertainty_25":"#0f766e","brn_calibrated_confidence":"#0891b2","brn_hard_confidence_gate":"#be123c","brn_corrupt_25_unmarked":"#64748b","brn_corrupt_25_marked":"#10b981","brn_corrupt_actual_25_unmarked":"#64748b","brn_corrupt_actual_25_marked":"#10b981","brn_corrupt_actual_25_marked_explicit":"#d97706","brn_confidence_late":"#7c3aed","brn_actual_late":"#7c3aed","brn_corrupt_actual_25_late":"#d97706","brn_confidence_static":"#60a5fa","brn_corrupt_actual_25_static":"#64748b"}
    W,H=1200,500;left,right,top,bottom=80,30,65,100;ch=H-top-bottom;maxval=max(.4,max(summary[n]["exact"]["mean"]+summary[n]["exact"]["sd"] for n in order)*1.2);bits=[]
    for i,n in enumerate(order):
        x=left+(i+.5)*(W-left-right)/len(order);v=summary[n]["exact"]["mean"];sd=summary[n]["exact"]["sd"];y=top+ch*(1-v/maxval);bh=ch*v/maxval;er=ch*sd/maxval
        label=n.replace("_"," ")
        bits.append(f'<rect x="{x-38:.1f}" y="{y:.1f}" width="76" height="{bh:.1f}" fill="{cols[n]}"/><line x1="{x:.1f}" x2="{x:.1f}" y1="{y-er:.1f}" y2="{y+er:.1f}" stroke="#111" stroke-width="2"/><text x="{x:.1f}" y="{y-10:.1f}" font-size="13" text-anchor="middle">{v*100:.1f}%</text><text x="{x:.1f}" y="{H-bottom+18}" font-size="11" text-anchor="middle">{label}</text>')
    grid=[]
    for j in range(5):
        v=maxval*j/4;y=top+ch*(1-v/maxval);grid.append(f'<line x1="{left}" x2="{W-right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e7eb"/><text x="{left-10}" y="{y+4:.1f}" font-size="12" text-anchor="end">{v*100:.0f}%</text>')
    template_name=cfg.get("template_variant","configured")
    plot=ROOT/"results/plots"/f"{stem}.svg";plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="30" text-anchor="middle" font-size="20" font-family="Arial">BRN relational byte generation (mean Â± SD, {len(seeds)} seeds)</text>{"".join(grid)}{"".join(bits)}<text x="{W/2}" y="{H-18}" text-anchor="middle" font-size="12">Held-out {template_name} queries; answer values are not supplied at evaluation</text></svg>',encoding="utf-8")
    rowlines=[]
    for n in order:
        retrieval=summary[n]["retrieval"]["mean"]
        retrieval_text="â€”" if retrieval is None else f"{retrieval*100:.1f}%"
        rowlines.append(f"| {n} | {summary[n]['exact']['mean']*100:.2f} Â± {summary[n]['exact']['sd']*100:.2f}% | {summary[n]['similarity']['mean']:.3f} | {retrieval_text} | {summary[n]['prose_ppl']['mean']:.2f} Â± {summary[n]['prose_ppl']['sd']:.2f} | {summary[n]['training_seconds']['mean']:.1f} | {summary[n]['throughput']['mean']:.1f} | {summary[n]['peak_rss_bytes']['mean']/1e6:.1f} | {summary[n]['parameters']} | {summary[n]['state_bytes']['mean']:.0f} |")
    rows="\n".join(rowlines)
    report=ROOT/"experiments/milestone_08"/f"{stem}.md";report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(f'''# {exp}

- Date/time: {cfg['_stamp']}; seeds: {seeds}; CPU-only PyTorch {torch.__version__}; hardware/platform are recorded in raw JSON.
- Research question: {cfg.get('research_question', 'BRN relational byte-generation training ablation')}
- Architecture change: {cfg.get('architecture_change', 'BRN remains the external memory; decoder consumes a learned relation-value embedding during recurrent byte generation; no answer spelling is supplied.')}
- Training conditions: {', '.join(names)}.
- Evaluation firewall: {cfg.get('evaluation_rule', 'Evaluation uses held-out actual retrieval; no answer characters/bytes or candidate lists are supplied.')}
- Shared task: {cfg.get('domain_description', 'Parser-predicted relational memory events and the same Tiny Shakespeare byte corpus; seeds are paired.')}

## Results (mean Â± sample SD, {len(seeds)} seeds)

| Training/evaluation route | Exact free generation | Character similarity | BRN retrieval | Shakespeare PPL | Decoder train s/seed | Generation queries/s | Peak RSS MB | Decoder params | State B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{rows}

![BRN-centered generation comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)

## Paired differences

{chr(10).join(f"- {k}: {v['mean']*100:+.2f} Â± {v['sd']*100:.2f} pp; per-seed {[round(a*100,2) for a in v['per_seed']]}" for k,v in effects.items())}

## Interpretation

The primary contrast is `{primary_key}` (candidate vs baseline). {cfg.get('report_interpretation', 'Evaluation uses held-out episodes with actual retrieval. Report retrieval, generation, prose perplexity, compute, and memory separately; no language-model superiority claim is made.')} The parameter count is {summary[names[0]]['parameters']} decoder parameters plus {summary[names[0]]['parameters_total_including_parser']-summary[names[0]]['parameters']} parser parameters. Peak RSS includes Python/the ML stack and does not equal per-model allocation. The predeclared screening gate was **{screen_met}**. Fresh-domain/template replication is still required.

## Reproduction

- Config: `{cfg['_config_path']}`
- Runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`
- Raw per-seed: `results/raw/{stem}.json`
- Plot: `results/plots/{stem}.svg`
''',encoding="utf-8")
    with report.open("a",encoding="utf-8") as f:
        f.write("\n\n## Relation to conventional byte-LM baselines\n\nM09 measured pure-prose byte-model validation cross-entropy of 3.028 nats/byte for Transformer, 3.105 for RNN, 3.183 for GRU, and 3.305 for LSTM. Those models have about 12–14k parameters and used 250 prose-only optimizer updates. M13 uses a 77,568-parameter relational byte-GRU and alternates 250 QA updates with 250 prose updates. Its Shakespeare values are within-M13 side metrics, not a parameter- or total-compute-matched comparison against M09; M13 does not claim to beat those language models.\n")
    board_name=cfg.get("leaderboard_file", "m13_brn_relational_byte_generation.csv" if exp==EXP else exp.lower().replace("-","_")+".csv")
    board=ROOT/"results/leaderboard"/board_name;board.parent.mkdir(parents=True,exist_ok=True)
    with board.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["experiment","condition","exact_mean","exact_sd","retrieval","prose_ppl","training_seconds","generation_queries_per_second","peak_rss_bytes","decoder_parameters","parameters_total_including_parser","state_bytes"]);w.writeheader()
        for n in order:w.writerow({"experiment":exp,"condition":n,"exact_mean":summary[n]["exact"]["mean"],"exact_sd":summary[n]["exact"]["sd"],"retrieval":summary[n]["retrieval"]["mean"],"prose_ppl":summary[n]["prose_ppl"]["mean"],"training_seconds":summary[n]["training_seconds"]["mean"],"generation_queries_per_second":summary[n]["throughput"]["mean"],"peak_rss_bytes":summary[n]["peak_rss_bytes"]["mean"],"decoder_parameters":summary[n]["parameters"],"parameters_total_including_parser":summary[n]["parameters_total_including_parser"],"state_bytes":summary[n]["state_bytes"]["mean"]})
    print(f"REPORT={report}\nRAW={rawpath}\nPLOT={plot}\nLEADERBOARD={board}",flush=True)

if __name__=="__main__":main()
