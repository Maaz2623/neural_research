# NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-RSS-V01

- Date: 2026-12-11
- Question: What peak-RSS cost does cached validation-stat V03 add over V02?
- Design: Five fresh subprocesses per corpus/implementation; source data and index module loaded before baseline RSS; 5 ms psutil sampling during index construction. Compared V02 and V03 on Frankenstein and Alice.
- Environment: Windows, Python 3.13, NumPy and psutil. No PyTorch import, model training, or inference.

## Results (mean ± sample SD)

| Corpus | Implementation | Build seconds | Peak RSS delta MB | Estimated payload MB |
|---|---|---:|---:|---:|
| Frankenstein | V02 | 1.034 ± 0.067 | 11.05 ± 0.73 | 4.03 |
| Frankenstein | V03 cached | 1.044 ± 0.014 | 13.20 ± 0.62 | 5.67 |
| Alice | V02 | 0.398 ± 0.006 | 7.66 ± 0.78 | 2.88 |
| Alice | V03 cached | 0.482 ± 0.041 | 8.53 ± 0.08 | 4.08 |

Measured peak RSS delta increased by 2.15 MB on Frankenstein and 0.86 MB on Alice. Build time was essentially unchanged on Frankenstein and +0.084 s on Alice. RSS includes Python allocator and sampler effects; payload is a formula estimate.

## Decision

The memory cost is measurable and appears moderate on these corpora. Combined with the prior sampled lookup gain, V03 merits exhaustive full-tail lookup comparison. This does not establish end-to-end inference improvement. Preserve V02 as reference and keep V03 experimental.

- Runner: `scripts/benchmark_cached_validation_rss_v01.py`
- Raw results: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-RSS-V01.json`
