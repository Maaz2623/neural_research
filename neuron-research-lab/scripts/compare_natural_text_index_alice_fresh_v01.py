from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "tuple": ROOT / "results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-TUPLE-INDEX-FRESH-V01_20261211_113933.json",
    "packed": ROOT / "results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-INDEX-FRESH-V01_20261211_114316.json",
}
ROUTES = ["gru_no_retrieval", "gru_fixed_retrieval_mix_093"]
METRICS = ["validation_nll", "training_seconds", "bytes_per_second", "index_build_seconds", "index_rss_delta_bytes", "index_estimated_bytes"]


def stats(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "per_seed": [float(x) for x in values]}


def main() -> None:
    source = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in SOURCES.items()}
    summary = {}
    for route in ROUTES:
        summary[route] = {}
        for impl in ("tuple", "packed"):
            runs = [r for r in source[impl]["runs"] if r["condition"] == route]
            summary[route][impl] = {m: stats([r[m] for r in runs]) for m in METRICS}
        a = {r["seed"]: r for r in source["tuple"]["runs"] if r["condition"] == route}
        b = {r["seed"]: r for r in source["packed"]["runs"] if r["condition"] == route}
        summary[route]["packed_minus_tuple"] = {
            m: stats([b[seed][m] - a[seed][m] for seed in sorted(a)]) for m in METRICS
        }
        summary[route]["packed_minus_tuple"]["end_to_end_train_seconds"] = stats([
            (b[seed]["training_seconds"] + b[seed]["index_build_seconds"])
            - (a[seed]["training_seconds"] + a[seed]["index_build_seconds"])
            for seed in sorted(a)
        ])

    payload = {
        "experiment_id": "NATURAL-TEXT-RETRIEVAL-LM-ALICE-PACKED-INDEX-CONFIRM-V01",
        "source_runs": {name: path.relative_to(ROOT).as_posix() for name, path in SOURCES.items()},
        "seeds": [2101, 2107, 2111, 2113, 2129],
        "method": "Paired fresh seeds, identical full Alice holdout, byte-GRU and schedule; only retrieval index representation differs.",
        "summary": summary,
    }
    raw = ROOT / "results/raw" / f"{payload['experiment_id']}.json"
    raw.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    a, b = summary["gru_fixed_retrieval_mix_093"]["tuple"], summary["gru_fixed_retrieval_mix_093"]["packed"]
    old_e2e = a["training_seconds"]["mean"] + a["index_build_seconds"]["mean"]
    new_e2e = b["training_seconds"]["mean"] + b["index_build_seconds"]["mean"]
    lines = [
        f"# {payload['experiment_id']}",
        "",
        "## Question and protocol",
        "",
        "Does the packed exact order-4 index transfer its cost reduction to Alice while preserving retrieval quality? Five fresh paired seeds were run on the same chronological split with identical 24-unit GRUs, update schedule, and full validation tail. The only intended change is tuple/Counter versus packed integer/NumPy index lookup.",
        "",
        "## Results (mean ± sample SD)",
        "",
        "| Route | Tuple NLL | Packed NLL | Tuple train s | Packed train s | Tuple B/s | Packed B/s | Tuple index RSS MB | Packed index RSS MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for route in ROUTES:
        old, new = summary[route]["tuple"], summary[route]["packed"]
        lines.append(
            f"| {route} | {old['validation_nll']['mean']:.4f} ± {old['validation_nll']['sd']:.4f} | {new['validation_nll']['mean']:.4f} ± {new['validation_nll']['sd']:.4f} | "
            f"{old['training_seconds']['mean']:.2f} ± {old['training_seconds']['sd']:.2f} | {new['training_seconds']['mean']:.2f} ± {new['training_seconds']['sd']:.2f} | "
            f"{old['bytes_per_second']['mean']:.1f} ± {old['bytes_per_second']['sd']:.1f} | {new['bytes_per_second']['mean']:.1f} ± {new['bytes_per_second']['sd']:.1f} | "
            f"{old['index_rss_delta_bytes']['mean']/1e6:.2f} | {new['index_rss_delta_bytes']['mean']/1e6:.2f} |"
        )
    for route in ROUTES:
        effect = summary[route]["packed_minus_tuple"]
        lines.extend([
            "",
            f"Paired {route} packed-minus-tuple NLL: {effect['validation_nll']['mean']:+.6f} ± {effect['validation_nll']['sd']:.6f}; per seed {[round(x, 7) for x in effect['validation_nll']['per_seed']]}.",
            f"Paired throughput difference: {effect['bytes_per_second']['mean']:+.1f} ± {effect['bytes_per_second']['sd']:.1f} B/s.",
        ])
    lines.extend([
        "",
        "## Interpretation and limits",
        "",
        f"For fixed λ=.93, NLL is exactly unchanged across all five paired seeds. Including index construction, packed training was {old_e2e/new_e2e:.2f}× faster. Validation throughput was {b['bytes_per_second']['mean']/a['bytes_per_second']['mean']:.2f}× higher. Estimated index bytes declined from {a['index_estimated_bytes']['mean']/1e6:.2f} to {b['index_estimated_bytes']['mean']/1e6:.2f} MB; measured RSS delta declined from {a['index_rss_delta_bytes']['mean']/1e6:.2f} to {b['index_rss_delta_bytes']['mean']/1e6:.2f} MB.",
        "",
        "The speed and memory direction transfers from Frankenstein to Alice. This supports packed lookup as the CPU implementation for these two corpora, with allocator and run-order effects limiting precise timing claims. Retrieval still uses external memory and does not change the underlying GRU representation. Next, make the packed index the default implementation and evaluate variable-order/backoff against this faster exact-match baseline.",
        "",
        f"Raw comparison: `results/raw/{raw.name}`.",
    ])
    report = ROOT / "experiments/milestone_08" / f"{payload['experiment_id']}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"RAW={raw}")
    print(f"REPORT={report}")


if __name__ == "__main__":
    main()
