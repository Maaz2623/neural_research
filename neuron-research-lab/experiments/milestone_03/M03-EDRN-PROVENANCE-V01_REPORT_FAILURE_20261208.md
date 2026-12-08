# M03-EDRN-PROVENANCE-V01 failed orchestration attempt

- **Date:** 2026-12-08
- **Attempt:** First full five-seed execution of the provenance-aware EDRN experiment, before the successful run recorded as `M03-EDRN-PROVENANCE-V01_20261208_122433`.
- **What completed:** All five parser trainings and all six protocol evaluations ran in memory; terminal output recorded 100% parser field accuracy for each seed.
- **Failure:** Final criterion aggregation looked up `revision_v05_minus_v04` under the `edrn_v05` model record, although the paired summary was stored at protocol scope. A `KeyError` occurred before final JSON and report were written.
- **Data status:** Per-condition measurements from this attempt were not persisted, so they are not used as evidence and cannot be independently recovered. No numeric benchmark conclusions are drawn from this execution.
- **Correction:** Fixed the protocol-level summary lookup and added per-seed JSON checkpoints before aggregate reporting. The full five-seed experiment was rerun successfully; see `M03-EDRN-PROVENANCE-V01_20261208_122433.md` and its raw record.

This note preserves the failed execution and its limitation; the successful rerun is the only reported result.
