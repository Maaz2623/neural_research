from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "full": ROOT / "results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-FULL-FRESH-V01_20261211_121105.json",
    "order3": ROOT / "results/raw/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-FRESH-V01_20261211_121353.json",
}
EXACT = "gru_fixed_retrieval_mix_093"
BACKOFF = "gru_backoff_retrieval_mix_093"
SEEDS = [2601, 2603, 2607, 2611, 2617]


def summary(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "per_seed": [float(v) for v in values]}


def main() -> None:
    raw = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in SOURCES.items()}
    out = {key: {} for key in raw}
    for key, payload in raw.items():
        out[key] = {
            "index": payload["memory_index"],
            "exact": payload["summary"][EXACT],
            "backoff": payload["summary"][BACKOFF],
        }
    diffs = {}
    for route in (EXACT, BACKOFF):
        diffs[route] = {}
        for metric in ("validation_nll", "training_seconds", "bytes_per_second"):
            full = {r["seed"]: r[metric] for r in raw["full"]["runs"] if r["condition"] == route}
            order3 = {r["seed"]: r[metric] for r in raw["order3"]["runs"] if r["condition"] == route}
            diffs[route][metric] = summary([order3[s] - full[s] for s in SEEDS])
        full = {r["seed"]: r["training_seconds"] + r["index_build_seconds"] for r in raw["full"]["runs"] if r["condition"] == route}
        order3 = {r["seed"]: r["training_seconds"] + r["index_build_seconds"] for r in raw["order3"]["runs"] if r["condition"] == route}
        diffs[route]["end_to_end_training_seconds"] = summary([order3[s] - full[s] for s in SEEDS])
    backoff_delta = diffs[BACKOFF]["validation_nll"]
    exact_full_gain = raw["full"]["paired_effects"][f"{BACKOFF}_minus_{EXACT}_nll"]["mean"]
    exact_order3_gain = raw["order3"]["paired_effects"][f"{BACKOFF}_minus_{EXACT}_nll"]["mean"]
    payload = {
        "experiment_id": "NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-BACKOFF-ORDER3-ABLATION-V01",
        "source_runs": {k: p.relative_to(ROOT).as_posix() for k, p in SOURCES.items()},
        "seeds": SEEDS,
        "method": "Fresh paired seed block; full order 1-3 fallback and order-3-only fallback use identical seeds, data, GRUs, schedules, and exhaustive holdouts.",
        "full_backoff": out["full"],
        "order3_only": out["order3"],
        "order3_minus_full_paired": diffs,
        "full_backoff_gain_vs_exact_nll": exact_full_gain,
        "order3_gain_vs_exact_nll": exact_order3_gain,
        "order3_gain_retained_fraction": exact_order3_gain / exact_full_gain,
    }
    raw_path = ROOT / "results/raw" / f"{payload['experiment_id']}.json"
    raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    full_i, three_i = out["full"]["index"], out["order3"]["index"]
    full_b, three_b = out["full"]["backoff"], out["order3"]["backoff"]
    full_exact, three_exact = out["full"]["exact"], out["order3"]["exact"]
    report = f'''# {payload['experiment_id']}

## Question and protocol

Does order-3-only fallback retain the quality gain of full order-4→3→2→1 fallback while reducing index build and storage costs? Both arms used five fresh paired Frankenstein seeds ({SEEDS}), the same chronological split, 24-unit GRU, optimizer schedule, fixed λ=.93, and exhaustive 42,889-byte holdout. The full and order-3-only configurations each included plain GRU and exact order-4 routes.

## Results (mean ± sample SD)

| Backoff | NLL | Fallback usage | Coverage | Train s | B/s | Build s | Estimated index MB | RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Orders 3,2,1 | {full_b['validation_nll']['mean']:.5f} ± {full_b['validation_nll']['sd']:.5f} | {full_b['backoff_usage']['mean']*100:.2f}% | {full_b['retrieval_coverage']['mean']*100:.2f}% | {full_b['training_seconds']['mean']:.2f} ± {full_b['training_seconds']['sd']:.2f} | {full_b['bytes_per_second']['mean']:.1f} ± {full_b['bytes_per_second']['sd']:.1f} | {full_i['build_seconds']:.2f} | {full_i['estimated_payload_bytes']/1e6:.2f} | {full_i['measured_rss_delta_bytes']/1e6:.2f} |
| Order 3 only | {three_b['validation_nll']['mean']:.5f} ± {three_b['validation_nll']['sd']:.5f} | {three_b['backoff_usage']['mean']*100:.2f}% | {three_b['retrieval_coverage']['mean']*100:.2f}% | {three_b['training_seconds']['mean']:.2f} ± {three_b['training_seconds']['sd']:.2f} | {three_b['bytes_per_second']['mean']:.1f} ± {three_b['bytes_per_second']['sd']:.1f} | {three_i['build_seconds']:.2f} | {three_i['estimated_payload_bytes']/1e6:.2f} | {three_i['measured_rss_delta_bytes']/1e6:.2f} |

Exact order-4 NLL was {full_exact['validation_nll']['mean']:.5f} in both configurations. Order-3-only minus full-backoff paired NLL was {backoff_delta['mean']:+.5f} ± {backoff_delta['sd']:.5f} nats/byte; per seed {[round(x, 6) for x in backoff_delta['per_seed']]}. Order-3-only retained {payload['order3_gain_retained_fraction']*100:.1f}% of full backoff's paired NLL gain over exact order-4 retrieval ({exact_order3_gain:+.5f} vs {exact_full_gain:+.5f} nats/byte).

## Decision

The order-3-only table reduces index build time and estimated payload, but it does not retain all of the full backoff NLL gain. Compare the paired loss of {backoff_delta['mean']:+.5f} nats/byte with the saved storage and build time before choosing a default. Measured RSS deltas are allocator-sensitive; the order-3-only table changes RSS by {(three_i['measured_rss_delta_bytes']-full_i['measured_rss_delta_bytes'])/1e6:+.2f} MB in this run.

No new neuron architecture is established. This is an external retrieval policy ablation. Raw comparison: `results/raw/{raw_path.name}`.
'''
    report_path = ROOT / "experiments/milestone_08" / f"{payload['experiment_id']}.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"RAW={raw_path}")
    print(f"REPORT={report_path}")


if __name__ == "__main__":
    main()
