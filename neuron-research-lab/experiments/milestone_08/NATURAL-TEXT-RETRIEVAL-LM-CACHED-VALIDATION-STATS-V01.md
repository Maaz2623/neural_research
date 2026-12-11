# NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-V01

- Date: 2026-12-11
- Milestone: 08, language feasibility / retrieval implementation screen
- Question: Can caching per-context entropy and top-1 share speed inference feature generation without changing outputs?
- Hypothesis: Validation does not remove the current target from the training index, so entropy and top-1 share can be computed once per context. Training retains exact dynamic target exclusion.
- Implementations: `PackedFlatBackoffIndexV02` vs `PackedFlatBackoffIndexV03`; V03 adds cached `(entropy, top1_share)` metadata and delegates exclusion lookups to V02.
- Data: training-only indexes from chronological 90% splits of Frankenstein and Alice; 4,000 evenly spaced held-out positions per corpus; exact-order and 4→3→2→1 backoff routes; seven alternating lookup repeats.
- Environment: Windows, Python 3.13, NumPy; index classes were loaded without the optional PyTorch dependency. No model training was run.

## Results

| Corpus | Route | V02 positions/s | V03 positions/s | Speed ratio | Added estimated payload | Feature max error |
|---|---|---:|---:|---:|---:|---:|
| Frankenstein | Exact order 4 | 187,198 | 252,264 | 1.35× | 1.64 MB | 0 |
| Frankenstein | Backoff | 187,302 | 258,301 | 1.38× | 1.64 MB | 0 |
| Alice | Exact order 4 | 213,111 | 290,955 | 1.37× | 1.19 MB | 0 |
| Alice | Backoff | 205,235 | 276,245 | 1.35× | 1.19 MB | 0 |

Validation distributions and statistics matched exactly on sampled positions. The V03 training target-exclusion path also matched V02 exactly on 1,500 sampled training positions per corpus. Build time increased by roughly 0.04–0.06 seconds per index in this run. Payload estimates include an approximate 48 bytes per cached context, not measured process RSS.

## Interpretation and decision

The lookup-speed hypothesis passed this isolated screen on both corpora, for exact and backoff retrieval. The current cached implementation increases estimated payload by about 1.2–1.6 MB. Since actual RSS was not measured and timing is feature-generation-only, this is not yet a system-level efficiency result. Preserve V03 as an experimental version; do not make it the default yet.

## Limitations

One process/run per corpus/index build; timing repeats do not capture cross-process variation. Validation positions were sampled rather than exhaustive. No actual peak RSS, model-level inference, NLL, or training timing comparison was collected. The cached metadata dictionary's true Python object overhead may exceed the 48-byte estimate.

## Next experiment

Measure fresh-process peak RSS for V02 and V03 with repeated builds, then run paired full-tail Alice/Frankenstein inference or evaluation only if the measured memory tradeoff remains acceptable. Preserve the same cached-stat parity and training-exclusion assertions.

- Runner: `scripts/benchmark_cached_validation_stats_v01.py`
- Raw results: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-STATS-V01.json`
