"""BRN-centered online continual relational-memory comparison (M03 V02)."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from architectures.experimental.event_driven_relational_v02 import (
    AdaptiveSparseBayesianRelationalNeuronV11,
    LastWriteRelationalMemory,
    SparseBayesianRelationalNeuronV10,
)
from architectures.experimental.brn_v12_revision_aware import RevisionAwareSparseBRNV12


class OnlineMLP(nn.Module):
    def __init__(self, keys: int, values: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(keys, hidden), nn.Tanh(), nn.Linear(hidden, values))

    def forward(self, x):
        return self.net(x)


def summary(values):
    return {
        "mean": float(statistics.mean(values)),
        "sd": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "per_seed": [float(value) for value in values],
    }


def make_stream(seed: int, cfg: dict):
    rng = random.Random(seed * cfg["seed_stream_multiplier"])
    truth = [rng.randrange(cfg["values"]) for _ in range(cfg["keys"])]
    never_revised = set(range(cfg["keys"]))
    stages = []
    for stage in range(cfg["stages"]):
        changed = set()
        if stage:
            n = round(cfg["keys"] * cfg["revision_fraction_per_stage"])
            changed = set(rng.sample(range(cfg["keys"]), n))
            for key in changed:
                choices = [value for value in range(cfg["values"]) if value != truth[key]]
                truth[key] = rng.choice(choices)
                never_revised.discard(key)

        observations = []
        revision_repeats = {}
        revision_noise = cfg["noise_rate_by_stage"][stage]
        if stage == 0:
            for key, value in enumerate(truth):
                for _ in range(cfg["initial_repeats"]):
                    label = value
                    if rng.random() < revision_noise:
                        label = rng.choice([x for x in range(cfg["values"]) if x != value])
                    observations.append((key, label, label != value, "initial"))
        else:
            for key in changed:
                repeats = rng.choice(cfg["revision_repeat_choices"])
                revision_repeats[key] = repeats
                for _ in range(repeats):
                    value = truth[key]
                    label = value
                    if rng.random() < revision_noise:
                        label = rng.choice([x for x in range(cfg["values"]) if x != value])
                    observations.append((key, label, label != value, "revision"))
            stable = [key for key in range(cfg["keys"]) if key not in changed]
            n_conflicts = round(len(stable) * cfg["stable_conflict_fraction_per_stage"])
            for key in rng.sample(stable, n_conflicts):
                wrong = rng.choice([x for x in range(cfg["values"]) if x != truth[key]])
                observations.append((key, wrong, True, "stable_conflict"))

        rng.shuffle(observations)
        stages.append({
            "observations": observations,
            "truth": list(truth),
            "changed": changed,
            "never_revised": set(never_revised),
            "noise_rate": revision_noise,
            "revision_repeat_counts": revision_repeats,
        })
    return stages


def one_hot(keys: int, key_ids):
    x = torch.zeros((len(key_ids), keys), dtype=torch.float32)
    x[torch.arange(len(key_ids)), torch.as_tensor(key_ids, dtype=torch.long)] = 1.0
    return x


def model_prediction(model, key_ids, cfg):
    with torch.inference_mode():
        return model(one_hot(cfg["keys"], key_ids)).argmax(-1).tolist()


def optimizer_bytes(opt):
    total = 0
    for state in opt.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                total += value.nelement() * value.element_size()
    return total


def run_seed(seed, cfg):
    stream = make_stream(seed, cfg)
    fixed = SparseBayesianRelationalNeuronV10(
        1, cfg["keys"], 1, cfg["values"], cfg["brn_revision_prior"], cfg["brn_initial_noise_prior"]
    )
    adaptive = AdaptiveSparseBayesianRelationalNeuronV11(
        1, cfg["keys"], 1, cfg["values"], cfg["brn_revision_prior"],
        cfg["brn_initial_noise_prior"], cfg["brn_noise_rate_step"]
    )
    last_write = LastWriteRelationalMemory()

    # Same random initialization for both gradient-trained conditions.
    torch.manual_seed(seed + 10000)
    online = OnlineMLP(cfg["keys"], cfg["values"], cfg["mlp_hidden"])
    torch.manual_seed(seed + 10000)
    replay_model = OnlineMLP(cfg["keys"], cfg["values"], cfg["mlp_hidden"])
    online_opt = torch.optim.AdamW(online.parameters(), lr=cfg["mlp_learning_rate"], weight_decay=cfg["mlp_weight_decay"])
    replay_opt = torch.optim.AdamW(replay_model.parameters(), lr=cfg["mlp_learning_rate"], weight_decay=cfg["mlp_weight_decay"])
    replay_items = []
    replay_seen = 0
    replay_rng = random.Random(seed + 739391)
    models = {"brn_fixed_v10": fixed, "brn_adaptive_v11": adaptive, "last_write": last_write}
    if cfg.get("include_revision_aware_v12", False):
        models["brn_revision_aware_v12"] = RevisionAwareSparseBRNV12(
            1, cfg["keys"], 1, cfg["values"], cfg["brn_revision_prior"],
            cfg["brn_initial_noise_prior"], cfg.get("candidate_support_threshold", 2),
            cfg.get("candidate_evidence_window", 512), cfg.get("candidate_probability", 0.85)
        )
    update_seconds = {name: 0.0 for name in (*models, "mlp_online_adamw", "mlp_reservoir_replay_adamw")}
    processed_examples = {"mlp_online_adamw": 0, "mlp_reservoir_replay_adamw": 0}
    optimizer_steps = {"mlp_online_adamw": 0, "mlp_reservoir_replay_adamw": 0}
    records = []
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    event_index = 0

    for stage_index, stage in enumerate(stream):
        for key, value, is_noise, kind in stage["observations"]:
            event = {"kind": "observe", "context": 0, "subject": key, "relation": 0, "value": value}
            for name, memory in models.items():
                t0 = time.perf_counter()
                if name == "last_write":
                    memory.observe(event)
                else:
                    memory.step(event, event_index)
                update_seconds[name] += time.perf_counter() - t0

            t0 = time.perf_counter()
            x = one_hot(cfg["keys"], [key])
            y = torch.tensor([value], dtype=torch.long)
            online_loss = F.cross_entropy(online(x), y)
            online_opt.zero_grad(set_to_none=True)
            online_loss.backward()
            online_opt.step()
            update_seconds["mlp_online_adamw"] += time.perf_counter() - t0
            processed_examples["mlp_online_adamw"] += 1
            optimizer_steps["mlp_online_adamw"] += 1

            t0 = time.perf_counter()
            replay_rng_for_event = replay_rng
            if replay_items:
                sample_n = min(cfg["replay_batch_size"], len(replay_items))
                replay_batch = replay_rng_for_event.sample(replay_items, sample_n)
                replay_keys = [key] + [item[0] for item in replay_batch]
                replay_values = [value] + [item[1] for item in replay_batch]
            else:
                replay_keys, replay_values = [key], [value]
            replay_loss = F.cross_entropy(replay_model(one_hot(cfg["keys"], replay_keys)), torch.tensor(replay_values))
            replay_opt.zero_grad(set_to_none=True)
            replay_loss.backward()
            replay_opt.step()
            processed_examples["mlp_reservoir_replay_adamw"] += len(replay_keys)
            optimizer_steps["mlp_reservoir_replay_adamw"] += 1

            replay_seen += 1
            if len(replay_items) < cfg["replay_capacity"]:
                replay_items.append((key, value))
            else:
                slot = replay_rng.randrange(replay_seen)
                if slot < cfg["replay_capacity"]:
                    replay_items[slot] = (key, value)
            update_seconds["mlp_reservoir_replay_adamw"] += time.perf_counter() - t0
            event_index += 1
            peak_rss = max(peak_rss, process.memory_info().rss)

        key_ids = list(range(cfg["keys"]))
        read_seconds = {}
        predictions = {}
        for name, memory in models.items():
            t0 = time.perf_counter()
            out = []
            for key in key_ids:
                query = {"kind": "query", "context": 0, "subject": key, "relation": 0}
                if name == "last_write":
                    out.append(memory.query(query))
                else:
                    out.append(memory.step(query, event_index))
            read_seconds[name] = time.perf_counter() - t0
            predictions[name] = out
        t0 = time.perf_counter()
        predictions["mlp_online_adamw"] = model_prediction(online, key_ids, cfg)
        read_seconds["mlp_online_adamw"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        predictions["mlp_reservoir_replay_adamw"] = model_prediction(replay_model, key_ids, cfg)
        read_seconds["mlp_reservoir_replay_adamw"] = time.perf_counter() - t0
        truth = stage["truth"]
        changed = stage["changed"]
        stable_now = set(range(cfg["keys"])) - changed
        never_revised = stage["never_revised"]
        for name, pred in predictions.items():
            correct = [pred[k] == truth[k] for k in key_ids]
            records.append({
                "seed": seed, "stage": stage_index + 1, "model": name,
                "accuracy": sum(correct) / cfg["keys"],
                "stable_current_accuracy": sum(correct[k] for k in stable_now) / max(1, len(stable_now)),
                "revision_accuracy": sum(correct[k] for k in changed) / max(1, len(changed)) if changed else None,
                "never_revised_retention": sum(correct[k] for k in never_revised) / max(1, len(never_revised)),
                "stable_count": len(stable_now), "revision_count": len(changed),
                "never_revised_count": len(never_revised),
                "observations_stage": len(stage["observations"]),
                "noise_rate_stage": stage["noise_rate"],
                "revision_repeat_mean": statistics.mean(stage["revision_repeat_counts"].values()) if stage["revision_repeat_counts"] else None,
                "update_seconds_cumulative": update_seconds[name],
                "query_seconds": read_seconds[name],
                "estimated_state_bytes": None,
                "adaptive_noise_estimate": getattr(models.get(name), "p_noise", None),
            })
        peak_rss = max(peak_rss, process.memory_info().rss)

    parameter_bytes = sum(p.nelement() * p.element_size() for p in online.parameters())
    replay_state_bytes = sys.getsizeof(replay_items) + sum(sys.getsizeof(item) for item in replay_items)
    state = {
        "brn_fixed_v10": fixed.state_bytes_estimate(),
        "brn_adaptive_v11": adaptive.state_bytes_estimate(),
        "last_write": last_write.state_bytes_estimate(),
        "mlp_online_adamw_parameters": parameter_bytes,
        "mlp_online_adamw_optimizer_state": optimizer_bytes(online_opt),
        "mlp_reservoir_replay_adamw_parameters": sum(p.nelement() * p.element_size() for p in replay_model.parameters()),
        "mlp_reservoir_replay_adamw_optimizer_state": optimizer_bytes(replay_opt),
        "mlp_reservoir_replay_adamw_buffer": replay_state_bytes,
        "mlp_online_adamw": sum(p.nelement() * p.element_size() for p in online.parameters()),
        "mlp_reservoir_replay_adamw": sum(p.nelement() * p.element_size() for p in replay_model.parameters()) + replay_state_bytes,
    }
    if "brn_revision_aware_v12" in models:
        state["brn_revision_aware_v12"] = models["brn_revision_aware_v12"].state_bytes_estimate()
    for row in records:
        row["estimated_state_bytes"] = state[row["model"]] if row["model"] in state else None
    return records, {
        "seed": seed, "estimated_persistent_state_bytes": state,
        "update_seconds": update_seconds, "optimizer_steps": optimizer_steps,
        "processed_examples": processed_examples, "replay_entries": len(replay_items),
        "peak_process_rss_bytes_shared_run": peak_rss,
    }


def write_outputs(out):
    stamp = out["timestamp"]
    exp = out["experiment_id"]
    raw_path = ROOT / "results/raw" / f"{exp}_{stamp}.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    models = list(out["summary"])
    rows = []
    for model in models:
        s = out["summary"][model]
        rows.append(f"| {model} | {s['late_accuracy']['mean']:.3f} ± {s['late_accuracy']['sd']:.3f} | {s['late_stable_accuracy']['mean']:.3f} ± {s['late_stable_accuracy']['sd']:.3f} | {s['late_revision_accuracy']['mean']:.3f} ± {s['late_revision_accuracy']['sd']:.3f} | {s['never_revised_retention']['mean']:.3f} ± {s['never_revised_retention']['sd']:.3f} | {s['update_seconds']['mean']:.3f} | {s['state_bytes']['mean']:.0f} |")
    v12_resource = ""
    if "brn_revision_aware_v12" in out["summary"]:
        v12_resource = f"| BRN V0.12 | {out['summary']['brn_revision_aware_v12']['state_bytes']['mean']:.0f} | 0 | 0 |"

    colors = {"brn_adaptive_v11": "#176B87", "brn_fixed_v10": "#4F8A5B", "brn_revision_aware_v12": "#216E39", "last_write": "#C27532", "mlp_online_adamw": "#8266A8", "mlp_reservoir_replay_adamw": "#B64E5A"}
    chart_top, chart_height, chart_left, chart_width = 55, 300, 95, 780
    chart_parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="470"><rect width="100%" height="100%" fill="white"/><text x="24" y="28" font-size="19">Sequential relational learning: accuracy by stage</text>']
    for tick in (0, .25, .5, .75, 1):
        y = chart_top + chart_height * (1 - tick)
        chart_parts.append(f'<line x1="{chart_left}" y1="{y:.1f}" x2="{chart_left + chart_width}" y2="{y:.1f}" stroke="#dddddd"/><text x="50" y="{y + 4:.1f}" font-size="12">{tick:.2f}</text>')
    for stage in range(1, out["config"]["stages"] + 1):
        x = chart_left + (stage - 1) * chart_width / (out["config"]["stages"] - 1)
        chart_parts.append(f'<text x="{x - 4:.1f}" y="{chart_top + chart_height + 22}" font-size="11">{stage}</text>')
    for model in models:
        points = []
        for stage in range(1, out["config"]["stages"] + 1):
            seed_values = [r["accuracy"] for r in out["runs"] if r["model"] == model and r["stage"] == stage]
            value = statistics.mean(seed_values)
            x = chart_left + (stage - 1) * chart_width / (out["config"]["stages"] - 1)
            y = chart_top + chart_height * (1 - value)
            points.append(f"{x:.1f},{y:.1f}")
        chart_parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[model]}" stroke-width="3"/><text x="{chart_left + 10}" y="{420 + models.index(model) * 15}" fill="{colors[model]}" font-size="11">{model}</text>')
    chart_parts.append('<text x="430" y="450" font-size="12">Sequential stage</text><text x="20" y="220" font-size="12" transform="rotate(-90 20 220)">Exact relation accuracy (mean of five seeds)</text></svg>')
    plot_path = ROOT / "results/plots" / f"{exp}_{stamp}.svg"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.write_text("".join(chart_parts), encoding="utf-8")

    docs = ROOT / "experiments/milestone_03"
    docs.mkdir(parents=True, exist_ok=True)
    report = docs / f"{exp}_{stamp}.md"
    report.write_text(f"""# {exp} — BRN online continual relational learning

- **Question:** {out['config']['research_question']}
- **Hypothesis:** {out['config']['hypothesis']}
- **Seeds:** {out['config']['seeds']}; identical input event stream per seed for every condition.
- **Protocol:** {out['config']['keys']} relation keys, {out['config']['values']} values, {out['config']['stages']} sequential stages. Initial mappings repeat {out['config']['initial_repeats']} times. Each later stage revises {out['config']['revision_fraction_per_stage']:.0%} of keys with either one or three observations, selected independently per key; {out['config']['stable_conflict_fraction_per_stage']:.0%} of currently stable keys receive one wrong observation. Observation noise shifts according to the checked-in config. Only observed key/value events update learners; gold current values are used for stage-end scoring.
- **Conditions:** fixed sparse BRN V0.10; adaptive sparse BRN V0.11; {out['config'].get('candidate_display_name', 'BRN candidate')} candidate; last-write; online AdamW MLP; reservoir-replay AdamW MLP. Neural variants share initialization per seed and take one optimizer step per observation. Replay draws up to {out['config']['replay_batch_size']} stored examples in addition to the current example; examples and wall time are reported.
- **Hardware/software:** {out['environment']['device']}, {out['environment']['torch_threads']} Torch threads, Python {out['environment']['python_version']}, PyTorch {out['environment']['torch']}, NumPy {out['environment']['numpy']}, CPU {out['environment']['cpu']}.
- **Limit:** this is a parser-free synthetic associative-learning benchmark. It measures the memory/update primitive, not language generation or document extraction.

![Accuracy by stage](../../results/plots/{exp}_{stamp}.svg)

## Late-stage results (stages 7–12, mean ± sample SD across seeds)

| Model | Overall accuracy | Current stable facts | Current revisions | Never-revised retention | Update sec/stream | Estimated persistent bytes |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The process peak RSS is measured for the shared multi-condition run per seed and is not attributed to individual models. Optimizer-state and replay-buffer estimates are reported separately in the raw JSON. Timings are CPU-only wall-clock samples; interpretation should be bounded to this machine and implementation.

### Resource detail

| System | Model/state bytes | AdamW optimizer-state bytes | Replay-buffer bytes |
|---|---:|---:|---:|
| BRN V0.10 / V0.11 | {out['summary']['brn_adaptive_v11']['state_bytes']['mean']:.0f} | 0 | 0 |
{v12_resource}
| Last-write | {out['summary']['last_write']['state_bytes']['mean']:.0f} | 0 | 0 |
| Online MLP | {out['summary']['mlp_online_adamw']['state_bytes']['mean']:.0f} | {statistics.mean(x['estimated_persistent_state_bytes']['mlp_online_adamw_optimizer_state'] for x in out['seed_metadata']):.0f} | 0 |
| Replay MLP | {out['summary']['mlp_reservoir_replay_adamw']['state_bytes']['mean'] - statistics.mean(x['estimated_persistent_state_bytes']['mlp_reservoir_replay_adamw_buffer'] for x in out['seed_metadata']):.0f} | {statistics.mean(x['estimated_persistent_state_bytes']['mlp_reservoir_replay_adamw_optimizer_state'] for x in out['seed_metadata']):.0f} | {statistics.mean(x['estimated_persistent_state_bytes']['mlp_reservoir_replay_adamw_buffer'] for x in out['seed_metadata']):.0f} |

The model/state column estimates serving state; optimizer state is training-only. Replay adds stored observations for future updates. Peak RSS was **{statistics.mean(x['peak_process_rss_bytes_shared_run'] for x in out['seed_metadata']) / 1_000_000:.1f} MB** on average for the shared process and includes Python, PyTorch and all comparison models. Full runner elapsed wall time was not recorded as a separate metric; the per-condition update times above exclude model initialization and query evaluation.

## Decisions

- Paired contrasts and the preregistered gate: see this report's results section below and `results/raw/{raw_path.name}`.
- A win on one memory metric is not a language-model breakthrough. Continue to a natural-text/decoder integration only if BRN shows a useful retention/update-cost tradeoff here.

## Reproduction

`python scripts/run_m03_brn_continual_stream_v02.py --config experiment_configs/{exp.lower().replace('-', '_')}.json`
""", encoding="utf-8")

    # Add the numerical paired contrasts after raw serialization so source of truth stays complete.
    contrast_lines = []
    candidate_model = out["config"].get("candidate_model", "brn_adaptive_v11")
    candidate_label = out["config"].get("candidate_display_name", "BRN V0.11")
    for control in ("last_write", "mlp_online_adamw", "mlp_reservoir_replay_adamw"):
        effect = out["paired_late_accuracy"][f"{candidate_model}_minus_{control}"]
        contrast_lines.append(f"- {candidate_label} minus `{control}` late accuracy: **{effect['mean'] * 100:+.2f} ± {effect['sd'] * 100:.2f} pp**, positive on {sum(x > 0 for x in effect['per_seed'])}/{len(effect['per_seed'])} seeds.")
    for control in ("last_write", "mlp_reservoir_replay_adamw"):
        effect = out["paired_late_revision_accuracy"][f"{candidate_model}_minus_{control}"]
        contrast_lines.append(f"- {candidate_label} minus `{control}` late revision accuracy: **{effect['mean'] * 100:+.2f} ± {effect['sd'] * 100:.2f} pp**, positive on {sum(x > 0 for x in effect['per_seed'])}/{len(effect['per_seed'])} seeds.")
    time_ratio = out["update_time_ratio_brn_vs_online_mlp"]
    with report.open("a", encoding="utf-8") as f:
        f.write("\n## Paired contrasts and predeclared gate\n\n" + "\n".join(contrast_lines) + f"\n- {candidate_label} / online MLP update wall-time ratio: **{time_ratio['mean']:.4f} ± {time_ratio['sd']:.4f}**.\n\nPredeclared Pareto gate met: **{out['criterion_met']}**. Gate requires the candidate to be within 5 pp of replay on late accuracy in at least 4/5 seeds, improve late revision accuracy over last-write by at least 2 pp in at least 4/5 seeds, and use no more than half the online MLP's update time on average. Parser was excluded by design; all conditions see identical structured observations.\n")
    leaderboard = ROOT / "results/leaderboard" / "brn_continual_stream.csv"
    leaderboard.parent.mkdir(parents=True, exist_ok=True)
    with leaderboard.open("w", newline="", encoding="utf-8") as f:
        columns = ["experiment", "model", "late_accuracy_mean", "late_accuracy_sd", "late_stable_mean", "late_revision_mean", "never_revised_retention_mean", "update_seconds_mean", "state_bytes_mean", "criterion_met"]
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for model in models:
            s = out["summary"][model]
            writer.writerow({"experiment": exp, "model": model, "late_accuracy_mean": s["late_accuracy"]["mean"], "late_accuracy_sd": s["late_accuracy"]["sd"], "late_stable_mean": s["late_stable_accuracy"]["mean"], "late_revision_mean": s["late_revision_accuracy"]["mean"], "never_revised_retention_mean": s["never_revised_retention"]["mean"], "update_seconds_mean": s["update_seconds"]["mean"], "state_bytes_mean": s["state_bytes"]["mean"], "criterion_met": out["criterion_met"]})
    print(json.dumps({"report": str(report), "raw": str(raw_path), "plot": str(plot_path), "leaderboard": str(leaderboard)}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiment_configs/m03_brn_continual_stream_v02.json")
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    torch.set_num_threads(cfg["torch_threads"])
    torch.set_num_interop_threads(1)
    all_runs = []
    seed_meta = []
    for seed in cfg["seeds"]:
        records, meta = run_seed(seed, cfg)
        all_runs.extend(records)
        seed_meta.append(meta)
        by_model = {m: statistics.mean(r["accuracy"] for r in records if r["model"] == m and r["stage"] >= 7) for m in sorted({r["model"] for r in records})}
        print(json.dumps({"seed": seed, "late_accuracy": by_model, "peak_rss_bytes": meta["peak_process_rss_bytes_shared_run"]}), flush=True)

    model_names = sorted({r["model"] for r in all_runs})
    summary_out = {}
    for model in model_names:
        by_seed = {seed: [r for r in all_runs if r["seed"] == seed and r["model"] == model] for seed in cfg["seeds"]}
        late_rows = {seed: [r for r in by_seed[seed] if r["stage"] >= 7] for seed in cfg["seeds"]}
        summary_out[model] = {
            "late_accuracy": summary([statistics.mean(r["accuracy"] for r in late_rows[seed]) for seed in cfg["seeds"]]),
            "late_stable_accuracy": summary([statistics.mean(r["stable_current_accuracy"] for r in late_rows[seed]) for seed in cfg["seeds"]]),
            "late_revision_accuracy": summary([statistics.mean(r["revision_accuracy"] for r in late_rows[seed] if r["revision_accuracy"] is not None) for seed in cfg["seeds"]]),
            "never_revised_retention": summary([statistics.mean(r["never_revised_retention"] for r in by_seed[seed]) for seed in cfg["seeds"]]),
            "state_bytes": summary([next(r["estimated_state_bytes"] for r in by_seed[seed] if r["estimated_state_bytes"] is not None) for seed in cfg["seeds"]]),
            "update_seconds": summary([seed_meta[i]["update_seconds"][model] for i, seed in enumerate(cfg["seeds"])]),
        }
    candidate_model = cfg.get("candidate_model", "brn_adaptive_v11")
    paired = {}
    paired_revision = {}
    for control in ("last_write", "mlp_online_adamw", "mlp_reservoir_replay_adamw"):
        effects = []
        revision_effects = []
        for seed in cfg["seeds"]:
            brn_rows = [r for r in all_runs if r["seed"] == seed and r["model"] == candidate_model and r["stage"] >= 7]
            ctrl_rows = [r for r in all_runs if r["seed"] == seed and r["model"] == control and r["stage"] >= 7]
            brn_late = statistics.mean(r["accuracy"] for r in brn_rows)
            ctrl_late = statistics.mean(r["accuracy"] for r in ctrl_rows)
            effects.append(brn_late - ctrl_late)
            if control != "mlp_online_adamw":
                brn_revision = statistics.mean(r["revision_accuracy"] for r in brn_rows if r["revision_accuracy"] is not None)
                ctrl_revision = statistics.mean(r["revision_accuracy"] for r in ctrl_rows if r["revision_accuracy"] is not None)
                revision_effects.append(brn_revision - ctrl_revision)
        paired[f"{candidate_model}_minus_{control}"] = summary(effects)
        if control != "mlp_online_adamw":
            paired_revision[f"{candidate_model}_minus_{control}"] = summary(revision_effects)
    threshold = cfg["success_thresholds"]
    within_replay = paired[f"{candidate_model}_minus_mlp_reservoir_replay_adamw"]["per_seed"]
    revision_gain = paired_revision[f"{candidate_model}_minus_last_write"]["per_seed"]
    time_ratios = [seed_meta[i]["update_seconds"][candidate_model] / max(1e-12, seed_meta[i]["update_seconds"]["mlp_online_adamw"]) for i in range(len(cfg["seeds"]))]
    time_ratio = summary(time_ratios)
    criterion = (
        sum(gap >= -threshold["max_accuracy_gap_below_replay"] for gap in within_replay) >= threshold["min_positive_seeds_within_5pp_of_replay"]
        and sum(gain >= threshold["min_revision_gain_over_last_write"] for gain in revision_gain) >= threshold["min_positive_seeds_revision_gain"]
        and time_ratio["mean"] <= threshold["max_update_time_ratio_vs_online_mlp"]
    )
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    out = {
        "experiment_id": cfg["experiment_id"], "timestamp": stamp, "config": cfg,
        "environment": {"python_version": sys.version.split()[0], "torch": torch.__version__, "numpy": __import__("numpy").__version__, "platform": platform.platform(), "cpu": platform.processor(), "device": "cpu", "torch_threads": cfg["torch_threads"]},
        "seed_metadata": seed_meta, "runs": all_runs, "summary": summary_out,
        "paired_late_accuracy": paired, "paired_late_revision_accuracy": paired_revision,
        "update_time_ratio_brn_vs_online_mlp": time_ratio, "criterion_met": bool(criterion),
        "criterion_definition": threshold,
    }
    write_outputs(out)


if __name__ == "__main__":
    main()
