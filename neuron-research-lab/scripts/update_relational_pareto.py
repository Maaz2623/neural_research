"""Rebuild the relational-memory Pareto frontier from its cumulative leaderboard."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "results/leaderboard/relational_memory.csv"
target = ROOT / "results/leaderboard/pareto_relational_memory.csv"

with source.open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

groups = {}
for row in rows:
    try:
        accuracy = float(row["mean_accuracy"])
        seconds = float(row["mean_inference_or_processing_seconds"])
        state = float(row["mean_state_bytes_estimate"])
    except (ValueError, TypeError):
        continue
    groups.setdefault((row["experiment_id"], row["benchmark"]), []).append(
        (row, accuracy, seconds, state)
    )

frontier = []
for (experiment_id, benchmark), candidates in groups.items():
    for candidate in candidates:
        row, accuracy, seconds, state = candidate
        dominated = any(
            other_accuracy >= accuracy
            and other_seconds <= seconds
            and other_state <= state
            and (other_accuracy > accuracy or other_seconds < seconds or other_state < state)
            for other_row, other_accuracy, other_seconds, other_state in candidates
            if other_row is not row
        )
        if not dominated:
            frontier.append({
                "experiment_id": experiment_id,
                "architecture": row["architecture"],
                "benchmark": benchmark,
                "mean_accuracy": row["mean_accuracy"],
                "mean_processing_seconds": row["mean_inference_or_processing_seconds"],
                "mean_state_bytes_estimate": row["mean_state_bytes_estimate"],
                "dimensions": "maximize accuracy; minimize processing time and estimated state",
            })

fields = ["experiment_id", "architecture", "benchmark", "mean_accuracy",
          "mean_processing_seconds", "mean_state_bytes_estimate", "dimensions"]
with target.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(frontier)
print(f"Wrote {len(frontier)} Pareto entries to {target.relative_to(ROOT)}")
