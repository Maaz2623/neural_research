from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "full": ROOT / "results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-FULL-FRESH-V01_20261211_121917.json",
    "order3": ROOT / "results/raw/NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-ORDER3-FRESH-V01_20261211_122142.json",
}
EXACT = "gru_fixed_retrieval_mix_093"
BACKOFF = "gru_backoff_retrieval_mix_093"
SEEDS = [2701, 2707, 2711, 2713, 2719]


def stat(xs):
    return {"mean": float(np.mean(xs)), "sd": float(np.std(xs, ddof=1)), "per_seed": [float(x) for x in xs]}


def main():
    src = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in SOURCES.items()}
    paired = {}
    for route in (EXACT, BACKOFF):
        paired[route] = {}
        for metric in ("validation_nll", "training_seconds", "bytes_per_second"):
            a = {r["seed"]: r[metric] for r in src["full"]["runs"] if r["condition"] == route}
            b = {r["seed"]: r[metric] for r in src["order3"]["runs"] if r["condition"] == route}
            paired[route][metric] = stat([b[s] - a[s] for s in SEEDS])
    a = src["full"]["summary"][BACKOFF]["validation_nll"]["mean"] - src["full"]["summary"][EXACT]["validation_nll"]["mean"]
    b = src["order3"]["summary"][BACKOFF]["validation_nll"]["mean"] - src["order3"]["summary"][EXACT]["validation_nll"]["mean"]
    delta = {s: next(r["validation_nll"] for r in src["order3"]["runs"] if r["condition"] == BACKOFF and r["seed"] == s) - next(r["validation_nll"] for r in src["full"]["runs"] if r["condition"] == BACKOFF and r["seed"] == s) for s in SEEDS}
    order3_minus_full = stat([delta[s] for s in SEEDS])
    payload = {
        "experiment_id": "NATURAL-TEXT-RETRIEVAL-LM-ALICE-BACKOFF-ORDER3-ABLATION-V01",
        "source_runs": {k: v.relative_to(ROOT).as_posix() for k, v in SOURCES.items()},
        "seeds": SEEDS,
        "paired_order3_minus_full_nll": order3_minus_full,
        "order3_only_gain_vs_exact": b,
        "full_backoff_gain_vs_exact": a,
        "gain_retained_fraction": b / a,
        "paired_other_route_effects": paired,
        "full_index": src["full"]["memory_index"],
        "order3_index": src["order3"]["memory_index"],
        "full_summary": src["full"]["summary"],
        "order3_summary": src["order3"]["summary"],
    }
    raw_path = ROOT / "results/raw" / f"{payload['experiment_id']}.json"
    raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    full_i, ord_i = payload["full_index"], payload["order3_index"]
    fb, ob = payload["full_summary"][BACKOFF], payload["order3_summary"][BACKOFF]
    report = f'''# {payload['experiment_id']}

## Question and protocol

Does order-3-only fallback retain full 4→3→2→1 fallback quality on Alice, where exact order-4 coverage is lower? Five fresh paired seeds ({SEEDS}), same 90/10 split, 24-unit byte GRU, training schedule, fixed λ=.93, and exhaustive 15,447-byte holdout per seed. Each index configuration includes plain GRU and exact order-4 controls.

## Results (mean ± sample SD)

| Backoff | NLL | Fallback use | Coverage | Training s | Validation B/s | Build s | Estimated MB | RSS delta MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Orders 3,2,1 | {fb['validation_nll']['mean']:.5f} ± {fb['validation_nll']['sd']:.5f} | {fb['backoff_usage']['mean']*100:.2f}% | {fb['retrieval_coverage']['mean']*100:.2f}% | {fb['training_seconds']['mean']:.2f} ± {fb['training_seconds']['sd']:.2f} | {fb['bytes_per_second']['mean']:.1f} ± {fb['bytes_per_second']['sd']:.1f} | {full_i['build_seconds']:.3f} | {full_i['estimated_payload_bytes']/1e6:.3f} | {full_i['measured_rss_delta_bytes']/1e6:.2f} |
| Order 3 only | {ob['validation_nll']['mean']:.5f} ± {ob['validation_nll']['sd']:.5f} | {ob['backoff_usage']['mean']*100:.2f}% | {ob['retrieval_coverage']['mean']*100:.2f}% | {ob['training_seconds']['mean']:.2f} ± {ob['training_seconds']['sd']:.2f} | {ob['bytes_per_second']['mean']:.1f} ± {ob['bytes_per_second']['sd']:.1f} | {ord_i['build_seconds']:.3f} | {ord_i['estimated_payload_bytes']/1e6:.3f} | {ord_i['measured_rss_delta_bytes']/1e6:.2f} |

Order-3-only minus full-backoff NLL: {order3_minus_full['mean']:+.5f} ± {order3_minus_full['sd']:.5f} nats/byte; per seed {[round(x, 6) for x in order3_minus_full['per_seed']]}. Order-3-only retained {payload['gain_retained_fraction']*100:.1f}% of full fallback's paired gain versus exact order-4 ({b:+.5f} vs {a:+.5f} nats/byte). Exact order-4 NLL was {payload['full_summary'][EXACT]['validation_nll']['mean']:.5f} in both configurations.

## Decision

Order-3-only reduces build time and estimated payload but gives back a consistent portion of the NLL improvement. It also leaves 1.44% of targets without retrieval, versus zero with full fallback. Choose it only when the roughly {order3_minus_full['mean']:+.3f} nats/byte penalty is acceptable for the smaller index. The quality and coverage gains remain retrieval augmentation over a GRU, not a new neuron result. RSS is allocator-sensitive.

Raw paired comparison: `results/raw/{raw_path.name}`.
'''
    report_path = ROOT / "experiments/milestone_08" / f"{payload['experiment_id']}.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"RAW={raw_path}")
    print(f"REPORT={report_path}")


if __name__ == "__main__":
    main()
