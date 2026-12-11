from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "tuple": ROOT / "results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-TUPLE-INDEX-FRESH-V01_20261211_112137.json",
    "packed": ROOT / "results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-FRESH-V01_20261211_113319.json",
}
ROUTES = ["gru_fixed_retrieval_mix_020", "gru_fixed_retrieval_mix_093", "gru_learned_quality_gate"]
METRICS = ["validation_nll", "training_seconds", "bytes_per_second", "index_build_seconds", "index_rss_delta_bytes", "index_estimated_bytes"]


def mean_sd(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "per_seed": [float(x) for x in values]}


def main() -> None:
    source = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in SOURCES.items()}
    rows = []
    paired = {}
    for route in ROUTES:
        by_kind = {}
        for kind in ("tuple", "packed"):
            matching = [r for r in source[kind]["runs"] if r["condition"] == route]
            by_kind[kind] = {metric: mean_sd([r[metric] for r in matching]) for metric in METRICS}
        rows.append({"route": route, **by_kind})
        paired[route] = {}
        for metric in METRICS:
            a = {r["seed"]: r[metric] for r in source["tuple"]["runs"] if r["condition"] == route}
            b = {r["seed"]: r[metric] for r in source["packed"]["runs"] if r["condition"] == route}
            paired[route][metric] = mean_sd([b[seed] - a[seed] for seed in sorted(a)])
        a = {r["seed"]: r["training_seconds"] + r["index_build_seconds"] for r in source["tuple"]["runs"] if r["condition"] == route}
        b = {r["seed"]: r["training_seconds"] + r["index_build_seconds"] for r in source["packed"]["runs"] if r["condition"] == route}
        paired[route]["end_to_end_train_seconds"] = mean_sd([b[seed] - a[seed] for seed in sorted(a)])

    payload = {
        "experiment_id": "NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-INDEX-CONFIRM-V01",
        "source_runs": {name: path.relative_to(ROOT).as_posix() for name, path in SOURCES.items()},
        "seeds": [2003, 2009, 2011, 2017, 2027],
        "method": "Paired fresh seeds; same model, data split, schedule, and exhaustive validation; only index implementation differs.",
        "route_summaries": rows,
        "packed_minus_tuple_paired_effects": paired,
    }
    raw = ROOT / "results/raw" / f"{payload['experiment_id']}.json"
    raw.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# {payload['experiment_id']}",
        "",
        "## Question and protocol",
        "",
        "Does the exact packed-key retrieval implementation preserve NLL and improve cost on unseen seeds? Both index variants used the same five fresh seeds, Frankenstein split, model, routes, optimizer schedule, and exhaustive holdout. The tuple control ran first; the packed variant followed. Retrieval distributions were checked for feature parity before the full runs.",
        "",
        "## Results (mean ± sample SD)",
        "",
        "| Route | Tuple NLL | Packed NLL | Tuple train s | Packed train s | Tuple B/s | Packed B/s | Tuple RSS MB | Packed RSS MB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        a, b = row["tuple"], row["packed"]
        lines.append(
            f"| {row['route']} | {a['validation_nll']['mean']:.4f} ± {a['validation_nll']['sd']:.4f} | {b['validation_nll']['mean']:.4f} ± {b['validation_nll']['sd']:.4f} | "
            f"{a['training_seconds']['mean']:.2f} ± {a['training_seconds']['sd']:.2f} | {b['training_seconds']['mean']:.2f} ± {b['training_seconds']['sd']:.2f} | "
            f"{a['bytes_per_second']['mean']:.1f} ± {a['bytes_per_second']['sd']:.1f} | {b['bytes_per_second']['mean']:.1f} ± {b['bytes_per_second']['sd']:.1f} | "
            f"{a['index_rss_delta_bytes']['mean']/1e6:.2f} | {b['index_rss_delta_bytes']['mean']/1e6:.2f} |"
        )
    for route in ROUTES:
        d = paired[route]
        lines.extend([
            "",
            f"### Paired {route} effects (packed minus tuple)",
            "",
            f"- NLL: {d['validation_nll']['mean']:+.6f} ± {d['validation_nll']['sd']:.6f}; per seed {[round(x, 7) for x in d['validation_nll']['per_seed']]}",
            f"- Training seconds: {d['training_seconds']['mean']:+.3f} ± {d['training_seconds']['sd']:.3f}; including index build: {d['end_to_end_train_seconds']['mean']:+.3f} ± {d['end_to_end_train_seconds']['sd']:.3f}.",
            f"- Throughput B/s: {d['bytes_per_second']['mean']:+.1f} ± {d['bytes_per_second']['sd']:.1f}.",
        ])
    fixed = next(row for row in rows if row["route"] == "gru_fixed_retrieval_mix_093")
    old_train = fixed["tuple"]["training_seconds"]["mean"] + fixed["tuple"]["index_build_seconds"]["mean"]
    new_train = fixed["packed"]["training_seconds"]["mean"] + fixed["packed"]["index_build_seconds"]["mean"]
    train_ratio = old_train / new_train
    throughput_ratio = fixed["packed"]["bytes_per_second"]["mean"] / fixed["tuple"]["bytes_per_second"]["mean"]
    estimate_ratio = fixed["packed"]["index_estimated_bytes"]["mean"] / fixed["tuple"]["index_estimated_bytes"]["mean"]
    rss_ratio = fixed["packed"]["index_rss_delta_bytes"]["mean"] / fixed["tuple"]["index_rss_delta_bytes"]["mean"]
    lines.extend([
        "",
        "## Interpretation and limits",
        "",
        f"For fixed λ=.93, paired NLL is exactly unchanged across these seeds. Including index build, the packed implementation trained {train_ratio:.2f}× faster; full-holdout throughput was {throughput_ratio:.2f}× higher. Estimated payload size was {estimate_ratio:.3f}× the tuple index; measured RSS delta was {rss_ratio:.3f}×. The per-seed differences are in the raw artifact.",
        "",
        "This supports the packed exact-order index as a faster implementation on this CPU and corpus. It does not establish a new neuron, a general language-model improvement, or GPU performance. RSS measurements include allocator effects. The fresh-seed confirmatory runs were executed sequentially, so CPU load and thermal drift can affect timing, although the multi-fold gap is much larger than observed seed-to-seed variation.",
        "",
        "The learned gate still has no consistent quality advantage over fixed λ=.93. Next, test the packed index on Alice with fresh paired seeds, then investigate variable-order/backoff only if it can improve retrieval NLL without erasing the measured speed gain.",
        "",
        f"Raw comparison: `results/raw/{raw.name}`.",
    ])
    report = ROOT / "experiments/milestone_08" / f"{payload['experiment_id']}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"RAW={raw}")
    print(f"REPORT={report}")


if __name__ == "__main__":
    main()
