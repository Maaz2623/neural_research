from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_natural_text_gated_retrieval_lm_v01 import (  # noqa: E402
    RetrievalGRU,
    TrainingOnlyNgramIndex,
    measure,
)


EXPERIMENTS = [
    (
        "NATURAL-TEXT-RETRIEVAL-LM-ALICE-TRANSFER-V01",
        "20261210_130456",
    ),
    (
        "NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-TRANSFER-V01",
        "20261210_132508",
    ),
]


def main() -> None:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out = []
    for experiment, stamp in EXPERIMENTS:
        raw_path = ROOT / "results/raw" / f"{experiment}_{stamp}.json"
        old = json.loads(raw_path.read_text(encoding="utf-8"))
        cfg = old["config"]
        cfg["eval_batches"] = 10**9
        data = (ROOT / cfg["dataset"]).read_bytes()
        cut = int(cfg["split_fraction"] * len(data))
        train, valid = list(data[:cut]), list(data[cut:])
        stream = train + valid
        index = TrainingOnlyNgramIndex(cfg["ngram_order"])
        index.build(train)
        ckpt_dir = ROOT / "checkpoints" / experiment / stamp
        for route in cfg["routes"]:
            for seed in cfg["seeds"]:
                checkpoint = ckpt_dir / f"{route}_seed_{seed}.pt"
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model = RetrievalGRU(
                    cfg["hidden_size"], route, cfg["gate_hidden"], cfg["fixed_mix"]
                )
                model.load_state_dict(saved["model"])
                record = measure(
                    model, route, valid, stream, len(train), index, cfg
                )
                if record["evaluated_bytes"] != len(valid) - 1:
                    raise RuntimeError(
                        f"Incomplete holdout: {record['evaluated_bytes']} of {len(valid)-1}"
                    )
                out.append(
                    {
                        "experiment": experiment,
                        "source_run": stamp,
                        "route": route,
                        "seed": seed,
                        **record,
                    }
                )
                print(json.dumps(out[-1]), flush=True)

    payload = {
        "experiment_id": "NATURAL-TEXT-RETRIEVAL-LM-EXHAUSTIVE-HOLDOUT-RECHECK-V01",
        "source_runs": [
            {"experiment": name, "timestamp": stamp} for name, stamp in EXPERIMENTS
        ],
        "method": "Reused trained checkpoints; training-only order-4 index; stride 95 for 95-target windows; each validation target after the first is scored exactly once.",
        "runs": out,
    }
    path = ROOT / "results/raw" / f"{payload['experiment_id']}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# {payload['experiment_id']}",
        "",
        "Evaluation-only recheck using the original five-seed Alice and Frankenstein checkpoints. No model weights were retrained.",
        "",
        "The prior reports scored only complete, nonoverlapping 96-input windows and skipped validation bytes between windows. This evaluator advances by 95 positions for each 95-target window, so every target after the first validation byte is scored once. The index remains restricted to training bytes; validation prefixes are causal.",
        "",
        "NLL is aggregated per evaluated byte. Values are mean ± sample standard deviation across five seeds.",
        "",
    ]
    for experiment, _ in EXPERIMENTS:
        subset = [r for r in out if r["experiment"] == experiment]
        lines.extend([f"## {experiment}", "", "| Route | NLL | PPL | Bytes/seed | Throughput B/s |", "|---|---:|---:|---:|---:|"])
        for route in sorted({r["route"] for r in subset}):
            rows = [r for r in subset if r["route"] == route]
            nll = [r["validation_nll"] for r in rows]
            ppl = [r["validation_ppl"] for r in rows]
            speed = [r["bytes_per_second"] for r in rows]
            lines.append(
                f"| {route} | {np.mean(nll):.4f} ± {np.std(nll, ddof=1):.4f} | "
                f"{np.mean(ppl):.2f} ± {np.std(ppl, ddof=1):.2f} | "
                f"{rows[0]['evaluated_bytes']:,} | {np.mean(speed):.1f} ± {np.std(speed, ddof=1):.1f} |"
            )
        lookup = {(r["route"], r["seed"]): r["validation_nll"] for r in subset}
        comparisons = [
            ("gru_fixed_retrieval_mix_093", "gru_no_retrieval"),
            ("gru_learned_quality_gate", "gru_fixed_retrieval_mix_093"),
        ]
        lines.append("")
        for a, b in comparisons:
            paired = [lookup[(a, s)] - lookup[(b, s)] for s in [1801, 1807, 1813, 1819, 1821] if (a, s) in lookup]
            if not paired:
                paired = [lookup[(a, s)] - lookup[(b, s)] for s in [1901, 1907, 1913, 1919, 1921]]
            lines.append(f"- Paired {a} minus {b}: {np.mean(paired):+.5f} ± {np.std(paired, ddof=1):.5f} nats/byte; per-seed {[round(x, 5) for x in paired]}.")
        lines.append("")
    lines.extend(["## Limits", "", "This corrects validation coverage for two existing corpus runs and reuses their checkpoints; it is not a fresh-seed replication. Timing is a single evaluation pass per route and remains subject to CPU noise. This experiment does not test variable-order retrieval or establish an efficiency improvement.", "", f"Raw results: `results/raw/{path.name}`."])
    report = ROOT / "experiments/milestone_08" / f"{payload['experiment_id']}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"RAW={path}")
    print(f"REPORT={report}")


if __name__ == "__main__":
    main()
