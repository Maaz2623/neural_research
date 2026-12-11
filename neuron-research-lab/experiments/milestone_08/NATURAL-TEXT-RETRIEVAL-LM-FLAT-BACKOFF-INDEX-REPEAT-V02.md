# Repeated flat backoff index benchmark V02

- Date: 2026-12-11.
- Design: three fresh-process builds per index and corpus, with 20 ms RSS sampling; 1,200 warmed lookup positions per corpus, six deterministic shuffled-order repeats per route; exact/backoff feature parity checked both with and without target exclusion.
- Caveat: process sampling adds overhead, and three build repeats are still an exploratory sample. Lookup comparisons used alternating order in one process.

## Build, payload and peak RSS

| Corpus | Index | Build s (mean ± SD) | Estimated payload MB | Peak RSS delta MB |
|---|---|---:|---:|---:|
| Frankenstein | counter | 2.024 ± 0.678 | 5429168.00 | 13.41 |
| Frankenstein | flat_v01 | 1.596 ± 0.080 | 3.62 | 19.57 |
| Frankenstein | flat_v02 | 1.438 ± 0.119 | 4.03 | 13.52 |
| Alice | counter | 0.525 ± 0.009 | 3590392.00 | 9.14 |
| Alice | flat_v01 | 0.583 ± 0.033 | 2.58 | 13.44 |
| Alice | flat_v02 | 0.689 ± 0.081 | 2.88 | 9.12 |

## Lookup throughput

| Corpus | Route | Counter positions/s | Flat V02 positions/s | Change |
|---|---|---:|---:|---:|
| Frankenstein | exact | 119247 | 112095 | -6.0% |
| Frankenstein | backoff | 122649 | 110040 | -10.3% |
| Alice | exact | 136920 | 121301 | -11.4% |
| Alice | backoff | 143931 | 124716 | -13.4% |

All V01/V02 sampled feature distributions and statistics matched the Counter reference exactly on both corpora and all four route/exclusion combinations.

## Decision

V02 meets the memory target in this screen: sampled peak RSS is effectively level with Counter and the payload estimate is smaller (4.03 vs 5.43 MB on Frankenstein; 2.88 vs 3.59 MB on Alice). Build time improved on Frankenstein (1.438 vs 2.024 s) but regressed on Alice (.689 vs .525 s). Lookup throughput regressed consistently: V02 backoff was 10.3% slower on Frankenstein and 13.4% slower on Alice. Therefore it is not ready for a paired LM training run or an efficiency claim.

**Next:** profile the per-position lookup/feature generation, prototype a faster count-slice kernel while preserving exact features, and repeat this alternating benchmark. Reconsider paired Alice training only if lookup regression is removed or the memory savings justify it.

Raw measurements: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-FLAT-BACKOFF-INDEX-REPEAT-V02.json`; script: `scripts/repeat_benchmark_flat_backoff_v02.py`.