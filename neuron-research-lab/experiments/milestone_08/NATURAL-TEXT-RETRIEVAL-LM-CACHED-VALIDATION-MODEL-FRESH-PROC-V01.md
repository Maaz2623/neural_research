# NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-FRESH-PROC-V01

- Date: 2026-12-11
- Question: Does cached-stat V03 preserve NLL and improve complete-model evaluation in independent processes?
- Design: Three fresh-process paired replicates per corpus with V02/V03 execution order alternated. Each process built one index, sampled peak RSS every 5 ms from before construction through evaluation, then evaluated five existing checkpoints over exact and backoff routes on the full holdout. Three timing repeats per seed/route. No training was run. Repeated checkpoint seeds permit paired software/runtime comparison but do not add independent model seeds.
- Environment: Python 3.11.18, PyTorch 2.15.0+cpu, CPU, two Torch threads.

## Results

| Corpus | Route | V03/V02 throughput ratio mean ± SD | Faster paired evaluations | NLL difference | Full-process peak RSS delta V02 → V03 |
|---|---|---:|---:|---:|---:|
| Frankenstein | Exact λ=.93 | 1.121 ± 0.143 | 14/15 | exactly 0 | 20.27 → 21.84 MB |
| Frankenstein | Backoff λ=.93 | 1.114 ± 0.102 | 15/15 | exactly 0 | 20.27 → 21.84 MB |
| Alice | Exact λ=.93 | 1.072 ± 0.073 | 13/15 | exactly 0 | 17.08 → 18.39 MB |
| Alice | Backoff λ=.93 | 1.060 ± 0.096 | 12/15 | exactly 0 | 17.08 → 18.39 MB |

Fresh-process peak RSS increases were 1.58 MB on Frankenstein and 1.31 MB on Alice. Mean index build time was 1.382 s V02 vs 1.502 s V03 on Frankenstein, and 0.598 s vs 0.659 s on Alice. Model-level lookup/evaluation speed gains are smaller than the isolated feature-generation gains and vary by run.

## Interpretation and decision

The independent process comparison supports a modest, reproducible evaluation-speed improvement with exact NLL parity. The cached index adds about 1.3–1.6 MB to total peak process memory and 0.06–0.12 s to index construction. Add V03 as an **optional** index implementation (`packed_flat_backoff_v03`) for workloads that value inference throughput and can afford the memory/build cost. Keep V02 as the default/reference. This remains an external retrieval index optimization; it does not establish a better neuron representation or overall advantage over a plain GRU.

## Limitations

Only two small prose books, one CPU, a small GRU, and already trained checkpoints were used. The 15 paired evaluations per comparison repeat five model seeds across three runtime replicates; do not describe them as 15 independent model seeds. RSS deltas include Python allocator and model memory. No GPU or larger-corpus scaling study was performed.

- Runner: `scripts/repeat_cached_validation_model_freshproc_v01.py`
- Raw results: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-FRESH-PROC-V01.json`
