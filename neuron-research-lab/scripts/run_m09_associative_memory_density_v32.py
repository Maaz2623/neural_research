"""Calibration-only global bank-density diagnostic on saved V31R2 checkpoints."""
from __future__ import annotations

import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from architectures.baselines.pytorch_sequence import RecurrentBaseline
from architectures.experimental.learned_associative_byte_lm_v01 import LearnedAssociativeByteLM
import run_m09_learned_associative_byte_lm_v01 as v31


def mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0}


def render_svg(summary: dict, path: Path) -> None:
    strides = summary["strides"]
    width, height, left, top, plot_w, plot_h = 900, 480, 90, 45, 740, 320
    values = [summary["by_stride"][str(s)]["test_nll"]["mean"] for s in strides]
    low, high = min(values) - 0.02, max(values) + 0.02
    def x(i: int) -> float:
        return left + i * plot_w / max(1, len(strides) - 1)
    def y(val: float) -> float:
        return top + (high - val) * plot_h / max(1e-9, high - low)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="450" y="24" text-anchor="middle" font-family="Arial" font-size="17">V32 Frankenstein bank-density diagnostic</text>',
             f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#333"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333"/>']
    baseline = summary["joint_none_nll"]
    yb = y(baseline["mean"])
    lines += [f'<line x1="{left}" y1="{yb:.2f}" x2="{left+plot_w}" y2="{yb:.2f}" stroke="#777" stroke-dasharray="6 5"/>',
              f'<text x="{left+plot_w-5}" y="{yb-6:.2f}" text-anchor="end" font-family="Arial" font-size="11">joint-no-memory {baseline["mean"]:.3f}</text>']
    pts = []
    for i, stride in enumerate(strides):
        row = summary["by_stride"][str(stride)]
        m, sd = row["test_nll"]["mean"], row["test_nll"]["sd"]
        xx, yy = x(i), y(m)
        pts.append(f"{xx:.2f},{yy:.2f}")
        lines.append(f'<line x1="{xx:.2f}" y1="{y(m+sd):.2f}" x2="{xx:.2f}" y2="{y(m-sd):.2f}" stroke="#244b74" stroke-width="2"/>')
        lines.append(f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="6" fill="#246b8e"/>')
        lines.append(f'<text x="{xx:.2f}" y="{yy-12:.2f}" text-anchor="middle" font-family="Arial" font-size="11">{m:.3f} ± {sd:.3f}</text>')
        lines.append(f'<text x="{xx:.2f}" y="{top+plot_h+22}" text-anchor="middle" font-family="Arial" font-size="12">{stride}</text>')
    lines += [f'<polyline points="{" ".join(pts)}" fill="none" stroke="#246b8e" stroke-width="2"/>',
              f'<text x="450" y="{height-20}" text-anchor="middle" font-family="Arial" font-size="13">global bank write stride (bytes); lower NLL is better</text>',
              '<text transform="translate(23 225) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="13">test NLL (nats/byte)</text>', '</svg>']
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    cfg_path = ROOT / "experiment_configs/m09_associative_memory_density_v32.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    source = json.loads((ROOT / cfg["source_raw"]).read_text(encoding="utf-8"))
    model_cfg = source["config"]
    torch.set_num_threads(model_cfg["cpu_threads"])
    torch.set_num_interop_threads(1)

    raw = (ROOT / cfg["dataset"]).read_bytes()
    n = len(raw)
    train_end, calibration_end = int(n * 0.8), int(n * 0.9)
    context = model_cfg["context_length"]
    calibration_positions = np.arange(train_end + context, calibration_end,
                                      model_cfg["evaluation_stride"], dtype=np.int64)
    test_positions = np.arange(calibration_end + context, n,
                               model_cfg["evaluation_stride"], dtype=np.int64)
    source_runs = {int(row["seed"]): row for row in source["runs"]}
    runs = []

    for seed in cfg["seeds"]:
        torch.manual_seed(seed + 51000)
        model = LearnedAssociativeByteLM(
            RecurrentBaseline(256, model_cfg["base_hidden_size"], cell="gru"),
            key_dim=model_cfg["key_dim"], top_k=model_cfg["top_k"],
            logit_scale=model_cfg["logit_scale"], gate_width=model_cfg["gate_width"],
        )
        checkpoint = (ROOT / cfg["checkpoint_root"] / f"seed_{seed}" / "joint.pt")
        loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(loaded["model"])
        model.eval()

        row = {"seed": seed, "strides": {}, "checkpoint": str(checkpoint.relative_to(ROOT))}
        for stride in cfg["bank_write_strides"]:
            local_cfg = dict(model_cfg)
            local_cfg["memory_write_stride"] = stride
            bank_keys, bank_values, build_seconds, state_bytes = v31.build_global_bank(
                model, raw, train_end, local_cfg
            )
            cal_components, cal_query_seconds = v31.collect_global_components(
                model, (bank_keys, bank_values), raw, calibration_positions, local_cfg
            )
            scale, scale_cal = v31.calibrate_assoc_components(cal_components, "global", local_cfg)
            test_components, test_query_seconds = v31.collect_global_components(
                model, (bank_keys, bank_values), raw, test_positions, local_cfg
            )
            test_metrics = v31.apply_global_components(test_components, scale)
            row["strides"][str(stride)] = {
                "scale": scale,
                "calibration_nll": min(x["nll"] for x in scale_cal["grid_nll"]),
                "test": test_metrics,
                "entries": int(bank_values.numel()),
                "state_bytes": int(state_bytes),
                "build_seconds": float(build_seconds),
                "calibration_query_seconds": float(cal_query_seconds),
                "test_query_seconds": float(test_query_seconds),
            }
            del bank_keys, bank_values, cal_components, test_components
        # Calibration-only density choice. The final test is used only to score this rule.
        selected = min(cfg["bank_write_strides"],
                       key=lambda stride: row["strides"][str(stride)]["calibration_nll"])
        row["selected_stride_by_calibration"] = int(selected)
        runs.append(row)
        print(json.dumps({"seed": seed,
                          "selected_stride_by_calibration": selected,
                          "test_by_stride": {s: row["strides"][str(s)]["test"]["nll"]
                                             for s in cfg["bank_write_strides"]}}), flush=True)

    def summarize_stride(stride: int) -> dict:
        items = [r["strides"][str(stride)] for r in runs]
        metrics = [x["test"]["nll"] for x in items]
        accuracy = [x["test"]["accuracy"] for x in items]
        top1 = [x["test"]["retrieval_top1_accuracy"] for x in items]
        mean_gate = [x["test"]["mean_gate"] for x in items]
        nll_none = [source_runs[r["seed"]]["routes"]["joint_none"]["test"]["nll"] for r in runs]
        nll_r64 = [source_runs[r["seed"]]["routes"]["joint_global"]["test"]["nll"] for r in runs]
        diff_none = [metrics[i] - nll_none[i] for i in range(len(runs))]
        diff_r64 = [metrics[i] - nll_r64[i] for i in range(len(runs))]
        out = {
            "test_nll": mean_sd(metrics), "test_accuracy": mean_sd(accuracy),
            "retrieval_top1_accuracy": mean_sd(top1), "effective_gate": mean_sd(mean_gate),
            "entries_mean": statistics.mean(x["entries"] for x in items),
            "state_bytes_mean": statistics.mean(x["state_bytes"] for x in items),
            "build_seconds_mean": statistics.mean(x["build_seconds"] for x in items),
            "test_query_seconds_mean": statistics.mean(x["test_query_seconds"] for x in items),
            "scale_mean": statistics.mean(x["scale"] for x in items),
            "minus_joint_none_nll": mean_sd(diff_none),
            "minus_stride64_nll": mean_sd(diff_r64),
            "wins_vs_joint_none": sum(x < 0 for x in diff_none),
            "wins_vs_stride64": sum(x < 0 for x in diff_r64),
            "per_seed_test_nll": metrics,
        }
        return out

    by_stride = {str(s): summarize_stride(s) for s in cfg["bank_write_strides"]}
    selected_test = [r["strides"][str(r["selected_stride_by_calibration"])]["test"]["nll"] for r in runs]
    selected_base = [source_runs[r["seed"]]["routes"]["joint_none"]["test"]["nll"] for r in runs]
    selected_vs_none = [a - b for a, b in zip(selected_test, selected_base)]
    summary = {
        "strides": cfg["bank_write_strides"], "by_stride": by_stride,
        "joint_none_nll": mean_sd(selected_base),
        "stride64_v31_nll": mean_sd([source_runs[r["seed"]]["routes"]["joint_global"]["test"]["nll"] for r in runs]),
        "calibration_selected_stride_counts": {str(s): sum(r["selected_stride_by_calibration"] == s for r in runs)
                                               for s in cfg["bank_write_strides"]},
        "calibration_selected_test_nll": mean_sd(selected_test),
        "calibration_selected_minus_joint_none_nll": mean_sd(selected_vs_none),
        "calibration_selected_wins_vs_joint_none": sum(x < 0 for x in selected_vs_none),
    }
    out = {
        "experiment_id": cfg["experiment_id"],
        "timestamp": datetime.now().astimezone().strftime("%Y%m%d_%H%M%S"),
        "config": cfg,
        "dataset": {"path": cfg["dataset"], "bytes": n, "train_bytes": train_end,
                    "calibration_bytes": calibration_end - train_end,
                    "test_bytes": n - calibration_end,
                    "sha256": __import__("hashlib").sha256(raw).hexdigest()},
        "environment": {"python": __import__("platform").python_version(),
                        "torch": torch.__version__, "device": "CPU",
                        "threads": torch.get_num_threads()},
        "runs": runs, "summary": summary,
        "limitations": [
            "This is a post-hoc diagnostic on saved V31R2 models; no model parameters were retrained.",
            "The same final test block was already used in V31R2 and is reused here, so V32 is exploratory and not fresh confirmation.",
            "Stride selection is per-seed using only calibration NLL; all density variants are reported transparently.",
            "A lower next-byte NLL does not establish coherent free generation or a BRN/EDRN result.",
        ],
    }
    stamp = out["timestamp"]
    raw_path = ROOT / "results/raw" / f"{cfg['experiment_id']}_{stamp}.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_path = ROOT / "results/plots" / f"{cfg['experiment_id']}_{stamp}.svg"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    render_svg(summary, plot_path)
    report_path = ROOT / "experiments/milestone_08" / f"{cfg['experiment_id']}_{stamp}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {cfg['experiment_id']} — post-hoc bank-density diagnostic", "",
        "This experiment reuses the five V31R2 Frankenstein joint-memory checkpoints. No model was retrained. The final 10% was already scored in V31R2 and is reused here; treat all V32 test results as exploratory, not a fresh confirmation.", "",
        "## Question and protocol", "",
        "Does thinning the global latent key/value bank reduce distractors enough to improve held-out next-byte NLL while cutting memory and query cost? For each saved seed, build banks with byte write strides 64/128/256/512/1024; choose the retrieval-scale multiplier using only the middle calibration split; then score every fixed stride and the calibration-selected stride on the reused final tail. Baselines use the identical per-seed V31R2 scores.", "",
        "## Results by bank stride", "",
        "| Stride bytes | NLL | Accuracy | Top-1 retrieval | Effective gate | Entries | State bytes | Build s | Test query s | Scale | Δ NLL vs no-memory |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in cfg["bank_write_strides"]:
        z = by_stride[str(s)]
        lines.append(f"| {s} | {z['test_nll']['mean']:.5f} ± {z['test_nll']['sd']:.5f} | {z['test_accuracy']['mean']:.4f} ± {z['test_accuracy']['sd']:.4f} | {z['retrieval_top1_accuracy']['mean']:.4f} ± {z['retrieval_top1_accuracy']['sd']:.4f} | {z['effective_gate']['mean']:.4f} | {z['entries_mean']:.0f} | {z['state_bytes_mean']:.0f} | {z['build_seconds_mean']:.3f} | {z['test_query_seconds_mean']:.3f} | {z['scale_mean']:.2f} | {z['minus_joint_none_nll']['mean']:+.5f} ± {z['minus_joint_none_nll']['sd']:.5f} ({z['wins_vs_joint_none']}/5) |")
    lines += ["", f"![NLL by bank density](../../results/plots/{plot_path.name})", "",
              "## Calibration-selected density", "",
              f"Per-seed calibration chose strides {summary['calibration_selected_stride_counts']}. On the reused test tail, selected-stride NLL was {summary['calibration_selected_test_nll']['mean']:.5f} ± {summary['calibration_selected_test_nll']['sd']:.5f}; paired difference vs joint-no-memory was {summary['calibration_selected_minus_joint_none_nll']['mean']:+.5f} ± {summary['calibration_selected_minus_joint_none_nll']['sd']:.5f}, lower on {summary['calibration_selected_wins_vs_joint_none']}/5 seeds.", "",
              "## Interpretation", "",
              "V31R2 found only a small external-bank increment and a low learned gate. This diagnostic asks whether the bank contains too many distractor keys. A sparsity win would be an inference/storage tradeoff for this checkpoint, not a new architecture claim. Since the final test block has prior exposure, even a positive result needs a fresh-seed/corpus confirmation before it can earn a roadmap gate.", "",
              "## Reproduction and artifacts", "",
              f"Run `.venv\\Scripts\\python.exe scripts\\run_m09_associative_memory_density_v32.py`. Config: `{cfg_path.relative_to(ROOT).as_posix()}`; source: `{cfg['source_raw']}`; raw: `{raw_path.relative_to(ROOT).as_posix()}`; plot: `{plot_path.relative_to(ROOT).as_posix()}`.", ""]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"raw": str(raw_path), "report": str(report_path),
                      "plot": str(plot_path), "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
