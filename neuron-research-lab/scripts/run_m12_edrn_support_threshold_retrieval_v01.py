"""M12: screen EDRN support thresholds on matched held-out relational episodes."""
from __future__ import annotations
import csv, importlib.util, json, platform, statistics, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXP = "M12-EDRN-SUPPORT-THRESHOLD-RETRIEVAL-V01"

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def stats(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "per_seed": [float(x) for x in values]}

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiment_configs/m12_edrn_support_threshold_retrieval_v01.json")
    ap.add_argument("--pilot", action="store_true", help="One small plumbing run; excluded from evidence.")
    args = ap.parse_args()
    cpath = Path(args.config); cpath = cpath if cpath.is_absolute() else ROOT / cpath
    cfg = json.loads(cpath.read_text(encoding="utf-8-sig"))
    m10 = load_module("m10_runner_for_m12", ROOT / "scripts/run_m10_edrn_free_byte_generation_v01.py")
    txt, edrn = m10.txt, m10.edrn
    source = json.loads((ROOT / cfg["parser_config"]).read_text(encoding="utf-8-sig"))
    domain_path = ROOT / cfg["domain_spec"]
    domain = json.loads(domain_path.read_text(encoding="utf-8-sig"))
    txt.SUBJECTS[:] = domain["subjects_text"]
    txt.CONTEXTS[:] = domain["contexts_text"]
    txt.RELATIONS[:] = domain["relations_text"]
    txt.VALUES[:] = domain["values_by_relation"]
    variant = cfg["heldout_template_variant"]
    if variant == "ledger_v2":
        txt.FACT_HELDOUT = [lambda c,s,r,v:f"ledger entry: {s} | {r} => {v} | site: {c}.", lambda c,s,r,v:f"at site {c}, record for {s} lists {r} as {v}."]
        txt.QUERY_HELDOUT = [lambda c,s,r:f"ledger lookup / site {c} / {s} / {r} ?", lambda c,s,r:f"retrieve the recorded {r} for {s} at {c}."]
    m10.configure_parser_augmentation(source)
    txt.configure_base()
    torch.set_num_threads(source["cpu_threads"])
    torch.set_num_interop_threads(1)
    vocab = txt.make_vocab(domain)
    cfg.update({k: source[k] for k in ("train_parser_examples", "parser_epochs", "parser_batch_size", "parser_learning_rate", "contexts", "subjects", "relations", "values", "revision_probability", "noise_rates", "switch_fraction", "updates_per_episode", "edrn_evidence_window")})
    cfg["edrn_evidence_window"] = cfg["evidence_window"]
    cfg["_run_exp"] = EXP + ("-PILOT" if args.pilot else "")
    cfg["_stamp"] = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    cfg["_config_path"] = str(cpath.relative_to(ROOT))
    seeds = [cfg["seeds"][0]] if args.pilot else cfg["seeds"]
    episodes = 1 if args.pilot else cfg["episodes_per_seed"]
    conditions = tuple(cfg["conditions"])
    original_make_memory = m10.make_memory
    def memory_factory(name, local_cfg):
        if name.startswith("edrn_t"):
            threshold = int(name.removeprefix("edrn_t"))
            return edrn.EventDrivenRelationalNeuronV04(local_cfg["contexts"], local_cfg["subjects"], local_cfg["relations"], threshold, local_cfg["edrn_evidence_window"])
        return original_make_memory(name, local_cfg)
    m10.make_memory = memory_factory
    per_seed = []
    for seed in seeds:
        t0 = time.perf_counter()
        parser, parser_seconds, parser_losses, _ = txt.base.train_parser(
            {"contexts": cfg["contexts"], "subjects": cfg["subjects"], "relations": cfg["relations"], "values": cfg["values"],
             "train_parser_examples": cfg["train_parser_examples"], "parser_epochs": cfg["parser_epochs"],
             "batch_size": cfg["parser_batch_size"], "learning_rate": cfg["parser_learning_rate"]},
            vocab, seed, torch.device("cpu"))
        _, measured = m10.prepare_episodes(parser, vocab, cfg, seed, episodes, cfg["episode_offset"], True, conditions)
        seed_row = {"seed": seed, "parser_seconds": parser_seconds, "parser_parameters": sum(p.numel() for p in parser.parameters()),
                    "parser_train_final_loss": parser_losses[-1] if parser_losses else None, "conditions": measured}
        per_seed.append(seed_row)
        print(json.dumps(seed_row), flush=True)
        partial = {"experiment_id": cfg["_run_exp"], "timestamp": cfg["_stamp"], "config": cfg, "completed_seeds": [x["seed"] for x in per_seed], "per_seed": per_seed}
        (ROOT / "results/raw").mkdir(parents=True, exist_ok=True)
        (ROOT / "results/raw" / f"{cfg['_run_exp']}_PARTIAL_{cfg['_stamp']}.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")
        print(f"seed {seed} complete in {time.perf_counter()-t0:.1f}s", flush=True)
    names = list(conditions)
    summary = {name: {metric: stats([x["conditions"][name][metric] for x in per_seed]) for metric in ("memory_retrieval_accuracy", "state_bytes", "parser_field_accuracy", "memory_seconds_per_episode")} for name in names}
    paired = {}
    for name in names:
        if name == "brn_global": continue
        paired[name + "_minus_brn_global"] = stats([x["conditions"][name]["memory_retrieval_accuracy"] - x["conditions"]["brn_global"]["memory_retrieval_accuracy"] for x in per_seed])
    paired["edrn_t1_minus_last_write"] = stats([x["conditions"]["edrn_t1"]["memory_retrieval_accuracy"] - x["conditions"]["last_write"]["memory_retrieval_accuracy"] for x in per_seed])
    out = {"experiment_id": cfg["_run_exp"], "timestamp": cfg["_stamp"], "config": cfg, "pilot_only": bool(args.pilot),
           "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": 8, "threads": source["cpu_threads"], "device": "cpu"},
           "dataset": {"domain": cfg["domain_spec"], "heldout_template_variant": variant, "episodes_per_seed": episodes, "queries_per_episode": cfg["contexts"]*cfg["subjects"]*cfg["relations"], "memory_gets_parser_predictions": True},
           "per_seed": per_seed, "summary": summary, "paired_differences": paired}
    stem = f"{EXP}_{cfg['_stamp']}" + ("_PILOT" if args.pilot else "")
    raw = ROOT / "results/raw" / f"{stem}.json"; raw.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.pilot:
        print(f"PILOT_RAW={raw}"); return
    plot = ROOT / "results/plots" / f"{stem}.svg"; plot.parent.mkdir(parents=True, exist_ok=True)
    colors = {"last_write":"#777777", "brn_global":"#2563eb", "edrn_t1":"#d97706", "edrn_t2":"#059669", "edrn_t3":"#7c3aed"}
    W,H=900,450; left,right,top,bottom=90,30,50,70; chart_h=H-top-bottom
    ymax=max(.5, max(summary[n]["memory_retrieval_accuracy"]["mean"]+summary[n]["memory_retrieval_accuracy"]["sd"] for n in names)*1.2)
    bars=[]
    for i,n in enumerate(names):
        val=summary[n]["memory_retrieval_accuracy"]["mean"]; sd=summary[n]["memory_retrieval_accuracy"]["sd"]
        x=left+(i+.5)*(W-left-right)/len(names); y=top+chart_h*(1-val/ymax); bh=chart_h*val/ymax
        ey=chart_h*sd/ymax
        bars.append(f'<rect x="{x-45:.1f}" y="{y:.1f}" width="90" height="{bh:.1f}" fill="{colors[n]}"/><line x1="{x:.1f}" y1="{y-ey:.1f}" x2="{x:.1f}" y2="{y+ey:.1f}" stroke="#111827" stroke-width="2"/><line x1="{x-8:.1f}" y1="{y-ey:.1f}" x2="{x+8:.1f}" y2="{y-ey:.1f}" stroke="#111827"/><line x1="{x-8:.1f}" y1="{y+ey:.1f}" x2="{x+8:.1f}" y2="{y+ey:.1f}" stroke="#111827"/><text x="{x:.1f}" y="{H-bottom+28}" text-anchor="middle" font-size="14">{n}</text><text x="{x:.1f}" y="{y-10:.1f}" text-anchor="middle" font-size="14">{val*100:.1f}%</text>')
    ticks=[]
    for k in range(5):
        v=ymax*k/4;y=top+chart_h*(1-v/ymax);ticks.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W-right}" y2="{y:.1f}" stroke="#e5e7eb"/><text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-size="13">{v*100:.0f}%</text>')
    plot.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/><text x="{W/2}" y="28" text-anchor="middle" font-size="20" font-family="Arial">M12 retrieval accuracy by memory rule (mean ± SD, 5 seeds)</text>{"".join(ticks)}{"".join(bars)}<text x="{W/2}" y="{H-15}" text-anchor="middle" font-size="14">Memory condition</text></svg>', encoding="utf-8")
    report = ROOT / "experiments/milestone_08" / f"{stem}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    table = "\n".join(f"| {n} | {summary[n]['memory_retrieval_accuracy']['mean']*100:.2f} ± {summary[n]['memory_retrieval_accuracy']['sd']*100:.2f}% | {summary[n]['state_bytes']['mean']:.0f} | {summary[n]['memory_seconds_per_episode']['mean']*1000:.2f} |" for n in names)
    report.write_text(f'''# {EXP}

- Date/time: {cfg['_stamp']}; seeds: {seeds}; CPU: {platform.processor()}, PyTorch {torch.__version__}.
- Question: is the EDRN support threshold responsible for retrieval loss relative to BRN?
- Change: retrieval-only test of packed EDRN thresholds 1, 2, and 3, with BRN-global and last-write controls. All use a shared trained parser and identical held-out Domain D episodes per seed; the memories consume parser predictions, never gold fields.
- Episodes: {episodes} per seed, {cfg['updates_per_episode']} updates each, {cfg['contexts']*cfg['subjects']*cfg['relations']} queries/episode, noise schedule {cfg['noise_rates']}, revision probability {cfg['revision_probability']}, evidence window {cfg['evidence_window']}.
- Parser field accuracy (EDRN shared): {summary['edrn_t2']['parser_field_accuracy']['mean']*100:.2f} ± {summary['edrn_t2']['parser_field_accuracy']['sd']*100:.2f}%.

## Results (mean ± sample SD across {len(seeds)} seeds)

| Condition | Exact retrieval accuracy | State estimate (B) | Memory pass ms/episode |
|---|---:|---:|---:|
{table}

![Retrieval comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)

## Paired deltas vs BRN-global (percentage points)

{chr(10).join(f"- {name}: {v['mean']*100:+.2f} ± {v['sd']*100:.2f} pp; per-seed deltas {[round(x*100,2) for x in v['per_seed']]}" for name,v in paired.items())}

## Interpretation and decision

This screening identifies whether support threshold changes retrieval under the same parser and episode stream. It is not a decoder or language-model result. The full M11 oracle gap still includes both imperfect memory lookup and output rendering; this experiment isolates lookup. Any selected threshold must be reproduced on fresh seeds and followed by separate revision/noise slices before it can replace the current rule.

## Reproduction

- Config: `{cfg['_config_path']}`
- Runner: `scripts/run_m12_edrn_support_threshold_retrieval_v01.py`
- Raw results: `results/raw/{stem}.json`
''', encoding="utf-8")
    board = ROOT / "results/leaderboard/edrn_retrieval_threshold.csv"; board.parent.mkdir(parents=True, exist_ok=True)
    with board.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=["experiment","condition","accuracy_mean","accuracy_sd","state_bytes","memory_ms_per_episode"]);w.writeheader()
        for n in names: w.writerow({"experiment":EXP,"condition":n,"accuracy_mean":summary[n]["memory_retrieval_accuracy"]["mean"],"accuracy_sd":summary[n]["memory_retrieval_accuracy"]["sd"],"state_bytes":summary[n]["state_bytes"]["mean"],"memory_ms_per_episode":summary[n]["memory_seconds_per_episode"]["mean"]*1000})
    print(f"REPORT={report}\nRAW={raw}\nPLOT={plot}\nLEADERBOARD={board}")

if __name__ == "__main__": main()
