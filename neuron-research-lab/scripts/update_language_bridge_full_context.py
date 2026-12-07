"""Rebuild the cumulative full-context Transformer/memory comparison board."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def rebuild(root: Path) -> Path:
    columns = [
        "experiment", "wording", "system", "accuracy_mean", "accuracy_sd",
        "fact_parse_mean", "query_key_parse_mean", "state_bytes",
        "processing_seconds", "parser_parameters", "reader_parameters",
    ]
    raw_files = sorted(root.joinpath("results/raw").glob("M08-TRANSFORMER-*-V0[234]_*.json"))
    rows = []
    for path in raw_files:
        record = json.loads(path.read_text(encoding="utf-8"))
        for group, metrics in record["results"].items():
            wording, system = group.split("/", 1)
            rows.append({
                "experiment": record["config"]["experiment_id"],
                "wording": wording,
                "system": system,
                "accuracy_mean": metrics["accuracy"]["mean"],
                "accuracy_sd": metrics["accuracy"]["sd"],
                "fact_parse_mean": metrics.get("fact_parse_accuracy", {}).get("mean", ""),
                "query_key_parse_mean": metrics.get("query_key_accuracy", {}).get("mean", ""),
                "state_bytes": metrics.get("state_bytes", {}).get("mean", ""),
                "processing_seconds": metrics["processing_seconds"]["mean"],
                "parser_parameters": record.get("parser_parameters", ""),
                "reader_parameters": record.get("reader_parameters", "") if system in ("full_context_transformer", "structured_transformer") else "",
            })
    output = root / "results/leaderboard/language_bridge_full_context.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return output


if __name__ == "__main__":
    print(rebuild(Path(__file__).resolve().parents[1]))
