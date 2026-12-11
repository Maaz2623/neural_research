# Flat sparse full-backoff representation comparison V01

- Date: 2026-12-11.
- Question: Can flat sparse byte/count arrays preserve full variable-order retrieval while reducing index cost?
- Feature check: On Frankenstein and Alice, exact/backoff outputs matched the Counter reference with zero maximum absolute error; all five paired NLL and coverage values were identical.

## Corrected index cost

A runner accounting bug added shorter-order table metadata twice for the flat index. Historical raw records and leaderboard derived payload fields were corrected with explicit `data_correction` notes; model outputs, timings, and RSS fields were not changed.

| Corpus | Counter payload MB | Flat V01 payload MB | Change | Counter peak RSS delta MB | Flat V01 peak RSS delta MB |
|---|---:|---:|---:|---:|---:|
| Frankenstein | 5.43 | 3.62 | -33.3% | 13.32 | 20.12 |
| Alice | 3.59 | 2.58 | -28.0% | 9.15 | 13.13 |

The separate subprocess screen evaluated V02. Relative to Counter, V02 estimated payload was 4.03 vs 5.43 MB on Frankenstein and 2.88 vs 3.59 MB on Alice. Sampled peak RSS deltas were 14.24 vs 13.32 MB and 9.13 vs 9.15 MB. One sample per condition; RSS polling affected build timing.

## Findings and decision

Flat V01 preserves NLL exactly and reduces estimated payload, but peak process RSS rises during index construction. V02 constructs one context order at a time and packs metadata. Its sampled peak RSS is close to the reference on both corpora, and feature outputs match exactly on Frankenstein. This is promising for storage efficiency, not yet evidence of faster lookup or model-level efficiency.

**Next:** repeat fresh-process peak RSS/build measurements and run an isolated, alternating lookup throughput comparison across both corpora. Then run paired Alice V02 training only if those measurements hold.

Artifacts: corrected paired raw records with `data_correction` notes; `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-INDEX-SCREEN-V02.json`; `scripts/benchmark_flat_backoff_indexes_v02.py`.
