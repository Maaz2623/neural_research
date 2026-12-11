# NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-FULLTAIL-V01

- Date: 2026-12-11
- Question: Does V03's cached-stat lookup speed persist over the complete chronological holdout tails?
- Design: V02 vs V03, seven alternating feature-generation timing repeats on every eligible held-out byte. Frankenstein: 42,886 positions; Alice: 15,444. Exact order-4 and 4→3→2→1 backoff; training-only index; no target exclusion on validation lookups.
- Environment: Windows, Python 3.13, NumPy; index classes loaded without PyTorch. This isolates memory feature generation, not a model forward pass.

## Results

| Corpus | Route | V02 seconds | V03 seconds | V03 speed ratio | Max feature error |
|---|---|---:|---:|---:|---:|
| Frankenstein | Exact order 4 | 0.2323 ± 0.0082 | 0.1589 ± 0.0034 | 1.46× | 0 |
| Frankenstein | Backoff | 0.2360 ± 0.0113 | 0.1640 ± 0.0076 | 1.44× | 0 |
| Alice | Exact order 4 | 0.0725 ± 0.0025 | 0.0532 ± 0.0014 | 1.36× | 0 |
| Alice | Backoff | 0.0842 ± 0.0066 | 0.0604 ± 0.0020 | 1.39× | 0 |

Feature distributions and statistics match exactly on all held-out positions in all four conditions.

## Interpretation and decision

Full-tail measurements confirm that cached entropy/top-1 metadata reduces isolated feature-generation time by 26–32% across both corpora and routes. Separate five-process RSS measurements found V03 added 2.15 MB peak RSS on Frankenstein and 0.86 MB on Alice. This supports keeping V03 as an inference-index candidate. It is not an end-to-end speed claim: neural forward-pass time and complete pipeline costs were not measured, and the current Python interpreter lacks PyTorch, so no model-level run was possible in this environment.

## Next experiment

Run a model-level paired evaluation in a project environment with PyTorch available, comparing V02 and V03 on identical trained checkpoints and full holdout positions. Measure end-to-end throughput and peak RSS while verifying NLL parity. Do not change the default index until that gate passes.

- Runner: `scripts/benchmark_cached_validation_fulltail_v01.py`
- Raw results: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-FULLTAIL-V01.json`
