"""Reconstruct V0.12 memory decisions to test whether commits changed BRN MAP reads."""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from architectures.experimental.event_driven_relational_v02 import SparseBayesianRelationalNeuronV10
from architectures.experimental.brn_v12_revision_aware import RevisionAwareSparseBRNV12
from scripts.run_m03_brn_continual_stream_v02 import make_stream

CONFIG = ROOT / "experiment_configs/m03_brn_continual_stream_v03.json"


def run():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    per_seed = []
    for seed in cfg["seeds"]:
        fixed = SparseBayesianRelationalNeuronV10(1, cfg["keys"], 1, cfg["values"], cfg["brn_revision_prior"], cfg["brn_initial_noise_prior"])
        revised = RevisionAwareSparseBRNV12(1, cfg["keys"], 1, cfg["values"], cfg["brn_revision_prior"], cfg["brn_initial_noise_prior"], cfg["candidate_support_threshold"], cfg["candidate_evidence_window"], cfg["candidate_probability"])
        step = 0
        stages = []
        for stage_index, stage in enumerate(make_stream(seed, cfg)):
            commits_before = revised.confirmed_revisions
            for key, value, _, _ in stage["observations"]:
                event = {"kind": "observe", "context": 0, "subject": key, "relation": 0, "value": value}
                fixed.step(event, step)
                revised.step(event, step)
                step += 1
            fixed_reads = [fixed.step({"kind": "query", "context": 0, "subject": key, "relation": 0}, step) for key in range(cfg["keys"])]
            revised_reads = [revised.step({"kind": "query", "context": 0, "subject": key, "relation": 0}, step) for key in range(cfg["keys"])]
            changed_decisions = sum(int(a != b) for a, b in zip(fixed_reads, revised_reads))
            stages.append({"stage": stage_index + 1, "confirmed_candidate_events": revised.confirmed_revisions - commits_before, "cumulative_confirmed_candidates": revised.confirmed_revisions, "map_decisions_changed_vs_v10": changed_decisions})
        per_seed.append({"seed": seed, "confirmed_candidate_events": revised.confirmed_revisions, "map_decisions_changed_vs_v10_total": sum(x["map_decisions_changed_vs_v10"] for x in stages), "stages": stages})
    out = {
        "analysis_id": "M03-BRN-V12-COMMIT-EFFECTS-V01",
        "source_experiment": "M03-BRN-CONTINUAL-STREAM-V03",
        "method": "Regenerated the deterministic per-seed event stream from the checked-in config and replayed only fixed V0.10 and V0.12 memory updates. No new training or model selection was performed. Compared all stage-end MAP query outputs and counted V0.12 commit events.",
        "per_seed": per_seed,
        "summary": {
            "mean_confirmed_candidate_events": statistics.mean(x["confirmed_candidate_events"] for x in per_seed),
            "range_confirmed_candidate_events": [min(x["confirmed_candidate_events"] for x in per_seed), max(x["confirmed_candidate_events"] for x in per_seed)],
            "mean_map_decisions_changed_vs_v10_total": statistics.mean(x["map_decisions_changed_vs_v10_total"] for x in per_seed),
            "all_stage_end_map_decisions_identical": all(x["map_decisions_changed_vs_v10_total"] == 0 for x in per_seed),
        },
    }
    destination = ROOT / "results/processed/M03-BRN-V12-COMMIT-EFFECTS-V01.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"processed": str(destination), "summary": out["summary"]}, indent=2))


if __name__ == "__main__":
    run()
