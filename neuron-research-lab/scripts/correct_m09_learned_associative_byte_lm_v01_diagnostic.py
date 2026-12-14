"""Correct the non-primary nearest-neighbor top-1 diagnostic in V01 raw data."""
from __future__ import annotations

import copy
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from architectures.baselines.pytorch_sequence import RecurrentBaseline
from architectures.experimental.learned_associative_byte_lm_v01 import LearnedAssociativeByteLM
from architectures.experimental.compact_open_address_byte_ngram_v01 import CompactOpenAddressByteNgramV01
from run_m09_learned_associative_byte_lm_v01 import (
    apply_global_components,
    apply_local_components,
    build_global_bank,
    collect_global_components,
    collect_local_components,
    score_backbone,
    summarize,
    write_report,
    render_svg,
)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: correct_m09_learned_associative_byte_lm_v01_diagnostic.py <raw.json>")
    source = Path(sys.argv[1]).resolve()
    raw_result = json.loads(source.read_text(encoding="utf-8"))
    cfg = raw_result["config"]
    torch.set_num_threads(cfg["cpu_threads"])
    torch.set_num_interop_threads(1)
    text = (ROOT / cfg["dataset"]).read_bytes()
    train_end = int(len(text) * 0.8)
    calibration_end = int(len(text) * 0.9)
    positions = np.arange(
        calibration_end + cfg["context_length"], len(text), cfg["evaluation_stride"], dtype="int64"
    )
    corrected = copy.deepcopy(raw_result)
    checkpoint_root = ROOT / "checkpoints" / cfg["experiment_id"] / cfg["run_stamp"]
    rss_before_index = psutil.Process().memory_info().rss
    index = CompactOpenAddressByteNgramV01(cfg["ngram_order"], 1)
    index.build(text[:train_end])
    index_rss_delta = max(0, psutil.Process().memory_info().rss - rss_before_index)
    for row in corrected["runs"]:
        seed = row["seed"]
        for route in ("frozen", "joint"):
            base = RecurrentBaseline(256, cfg["base_hidden_size"], cell="gru")
            model = LearnedAssociativeByteLM(
                base, key_dim=cfg["key_dim"], top_k=cfg["top_k"],
                logit_scale=cfg["logit_scale"], gate_width=cfg["gate_width"]
            )
            checkpoint = checkpoint_root / f"seed_{seed}" / f"{route}.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(payload["model"])
            bank_keys, bank_values, _build_seconds, _state_bytes = build_global_bank(model, text, train_end, cfg)
            bank = (bank_keys, bank_values)
            components, global_seconds = collect_global_components(
                model, bank, text, positions, cfg
            )
            metric = components["retrieval_top1_accuracy"]
            global_scale = row["routes"][f"{route}_global"]["scale_multiplier"]
            row["routes"][f"{route}_global"]["test"] = apply_global_components(components, global_scale)
            row["inference_seconds"][f"{route}_global"] = global_seconds

            local_components, local_seconds = collect_local_components(model, text, positions, cfg)
            local_scale = row["routes"][f"{route}_local"]["scale_multiplier"]
            row["routes"][f"{route}_local"]["test"] = apply_local_components(local_components, local_scale)
            row["inference_seconds"][f"{route}_local"] = local_seconds

            none_metric, none_seconds = score_backbone(model.backbone, text, positions, cfg)
            row["routes"][f"{route}_none"]["test"] = none_metric
            row["inference_seconds"][f"{route}_none"] = none_seconds
            print(json.dumps({"seed": seed, "route": f"{route}_global",
                              "corrected_retrieval_top1_accuracy": metric,
                              "test_inference_seconds": global_seconds}), flush=True)

    corrected["summary"] = summarize(corrected["runs"], cfg)
    joint_acc_diffs = [row["routes"]["joint_global"]["test"]["accuracy"] -
                       row["routes"]["joint_none"]["test"]["accuracy"] for row in corrected["runs"]]
    corrected["summary"]["paired"]["joint_global"]["minus_joint_none_accuracy"] = {
        "mean": statistics.mean(joint_acc_diffs), "sd": statistics.stdev(joint_acc_diffs),
        "per_seed": joint_acc_diffs,
    }
    corrected["environment"]["ngram_index_rss_delta_bytes"] = index_rss_delta
    corrected["environment"]["ngram_index_rss_delta_method"] = "Measured after library imports, before and after one index build in this correction process; process baseline is not the original training run."
    corrected["diagnostic_correction"] = {
        "source_raw": source.relative_to(ROOT).as_posix(),
        "issue": "The original runner used the softmax-weight index within top-k (0..K-1) to index the full bank labels. It also omitted inference timing for the no-memory ablations and captured the n-gram RSS baseline after index construction.",
        "correction": "Recomputed global/local/no-memory test metrics and timings from saved per-seed checkpoints on the identical test positions; fixed the nearest-neighbor label selection; measured n-gram RSS delta in a fresh correction process.",
        "primary_metrics_changed": False,
        "scope": "Training runs, held-out NLL, byte accuracy, and parameter counts remain the original measurements. Diagnostic retrieval top-1, memory-route scoring times, no-memory ablation times, and a fresh-process n-gram index RSS estimate are corrected.",
        "corrected_ngram_index_rss_delta_bytes": index_rss_delta,
        "corrected_ngram_index_estimated_payload_bytes": index.estimated_payload_bytes,
    }
    destination = source.with_name(source.stem + "_DIAGNOSTIC_CORRECTED.json")
    destination.write_text(json.dumps(corrected, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_path = ROOT / "results/plots" / (source.stem + "_DIAGNOSTIC_CORRECTED.svg")
    report_path = ROOT / "experiments/milestone_08" / (source.stem + "_DIAGNOSTIC_CORRECTED.md")
    render_svg(corrected["summary"], plot_path)
    write_report(corrected, destination, report_path, plot_path)
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write("\n## Post-run diagnostic correction\n\n")
        handle.write("The original raw file is preserved. A top-1 label-indexing error affected only the auxiliary global-memory retrieval-accuracy diagnostic; the primary NLL and byte-accuracy computations were correct. The original report also omitted inference time for no-memory ablations and recorded zero RSS delta for the n-gram index because its baseline was sampled after construction. This corrected report reuses saved checkpoints, recomputes held-out evaluation, and measures index RSS in a fresh process. No training results were changed.\n")
        d = corrected["summary"]["paired"]["joint_global"]["minus_joint_none_accuracy"]
        handle.write(f"\nJoint global memory minus the same jointly trained model without external retrieval: byte accuracy {d['mean']:+.4f} ± {d['sd']:.4f} across five seeds; per-seed {d['per_seed']}.\n")
    print(json.dumps({"corrected_raw": str(destination),
                      "joint_global_top1": corrected["summary"]["routes"]["joint_global"]["retrieval_top1_accuracy"],
                      "frozen_global_top1": corrected["summary"]["routes"]["frozen_global"]["retrieval_top1_accuracy"],
                      "report": str(report_path), "plot": str(plot_path)}, indent=2))


if __name__ == "__main__":
    main()
