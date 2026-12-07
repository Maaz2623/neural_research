from __future__ import annotations
import argparse, json, os, platform, sys, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from architectures.baselines.markov import MarkovModel
from datasets.synthetic.sequences import generate

def run(cfg):
    rows = []
    started = datetime.now(timezone.utc).isoformat()
    for seed in cfg["seeds"]:
        train = generate(seed, cfg["train_examples"], cfg["sequence_length"], cfg["vocab_size"])
        test = generate(seed + 100000, cfg["test_examples"], cfg["sequence_length"], cfg["vocab_size"])
        model = MarkovModel(cfg["vocab_size"], cfg["alpha"])
        t0 = time.perf_counter(); model.fit(train); train_s = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = model.predict(test); infer_s = time.perf_counter() - t0
        correct = sum(int(np.sum(p == seq[1:])) for p, seq in zip(pred, test))
        total = cfg["test_examples"] * (cfg["sequence_length"] - 1)
        rows.append({"seed": seed, "token_accuracy": correct / total,
                     "majority_baseline_accuracy": 1 / cfg["vocab_size"],
                     "parameters": model.parameter_count, "train_seconds": train_s,
                     "inference_seconds": infer_s, "peak_rss_bytes": None,
                     "raw_correct_tokens": correct, "total_tokens": total})
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])),
                   "std": float(np.std([r[k] for r in rows], ddof=1))}
               for k in ["token_accuracy", "train_seconds", "inference_seconds"]}
    return {"config": cfg, "started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
                            "numpy": np.__version__, "torch_available": False, "cuda_available": False},
            "runs": rows, "summary": summary}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="experiment_configs/m00_markov_next_symbol.json")
    args = ap.parse_args(); cfg = json.loads((ROOT / args.config).read_text(encoding="utf-8")); result = run(cfg)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw = ROOT / "results/raw" / f"{cfg['experiment_id']}_{stamp}.json"
    raw.write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = ROOT / "experiments/milestone_00" / f"{cfg['experiment_id']}_{stamp}.md"
    report.write_text(make_report(result, raw.relative_to(ROOT)), encoding="utf-8")
    (ROOT / "results/leaderboard" / "learning_capability.csv").write_text(
        "architecture,version,benchmark,mean_token_accuracy,std_token_accuracy,parameters,mean_train_seconds,mean_inference_seconds\n"
        f"markov,1,{cfg['benchmark']},{result['summary']['token_accuracy']['mean']},"
        f"{result['summary']['token_accuracy']['std']},{result['runs'][0]['parameters']},"
        f"{result['summary']['train_seconds']['mean']},{result['summary']['inference_seconds']['mean']}\n",
        encoding="utf-8")
    write_plot(result)
    print(json.dumps({"raw": str(raw.relative_to(ROOT)), "report": str(report.relative_to(ROOT)), "summary": result["summary"], "runs": result["runs"]}, indent=2))

def make_report(r, raw):
    c, s = r["config"], r["summary"]
    return (f"# {c['experiment_id']}\n\n- Date (UTC): {r['started_utc']}\n- Milestone: {c['milestone']}\n"
            f"- Question: Does a first-order model beat the uniform marginal predictor on independent tokens?\n"
            f"- Hypothesis: No; conditional information is absent from this data generator.\n"
            f"- Architecture/version: Empirical Markov v1; add-one-smoothed transition counts.\n"
            f"- Dataset/config: `{json.dumps(c)}`; independent generated test seeds.\n- Seeds: {c['seeds']}\n"
            f"- Environment: `{json.dumps(r['environment'])}`; peak memory unavailable.\n"
            f"- State size: {r['runs'][0]['parameters']} transition counts (not trainable weights).\n"
            f"- Training seconds mean±sample SD: {s['train_seconds']['mean']:.6f} ± {s['train_seconds']['std']:.6f}.\n"
            f"- Inference seconds mean±sample SD: {s['inference_seconds']['mean']:.6f} ± {s['inference_seconds']['std']:.6f}.\n"
            f"- Token accuracy mean±sample SD: {s['token_accuracy']['mean']:.4f} ± {s['token_accuracy']['std']:.4f}; uniform reference 0.125.\n"
            f"- Per-seed raw results: `{json.dumps(r['runs'])}`.\n- Baseline comparison: no neural baselines executed.\n"
            f"- Interpretation/limitations: diagnostic synthetic task only; does not test memory or prove representation superiority.\n"
            f"- Decision: retain as an elementary reference. Next: implement trainable recurrent baselines on delayed recall.\n"
            f"- Raw record: `{raw}`\n")

def write_plot(result):
    """Write a dependency-free SVG plot of seed-level accuracies."""
    values = [r["token_accuracy"] for r in result["runs"]]
    width, height, left, top, plot_h = 640, 300, 70, 30, 190
    low, high = 0.10, 0.15
    def y(v): return top + (high - v) / (high - low) * plot_h
    marks = [f'<line x1="{left}" y1="{y(v):.1f}" x2="600" y2="{y(v):.1f}" stroke="#ddd"/>\n'
             f'<text x="30" y="{y(v)+4:.1f}" font-size="12">{v:.3f}</text>' for v in [0.10,0.11,0.12,0.13,0.14,0.15]]
    points = []
    for i, (seed, value) in enumerate(zip(result["config"]["seeds"], values)):
        x = left + 65 + i * 135
        points.append(f'<circle cx="{x}" cy="{y(value):.1f}" r="6" fill="#176b87"/><text x="{x-20}" y="250" font-size="12">seed {seed}</text>')
    baseline_y = y(1/result["config"]["vocab_size"])
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
           '<rect width="100%" height="100%" fill="white"/><text x="70" y="20" font-size="15">Seed-level token accuracy</text>'
           + ''.join(marks) + f'<line x1="70" y1="{baseline_y:.1f}" x2="600" y2="{baseline_y:.1f}" stroke="#bb5533" stroke-dasharray="5,4"/>'
           + '<text x="400" y="285" font-size="12" fill="#bb5533">uniform reference = 1/V</text>'
           + ''.join(points) + '</svg>')
    (ROOT / "results/plots" / f"{result['config']['experiment_id']}.svg").write_text(svg, encoding="utf-8")

if __name__ == "__main__": main()
