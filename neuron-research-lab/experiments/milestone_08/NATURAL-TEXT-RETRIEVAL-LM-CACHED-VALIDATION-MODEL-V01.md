# NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-V01

- Date: 2026-12-11
- Question: Does cached validation-stat V03 improve end-to-end full-tail evaluation speed while preserving model outputs?
- Design: Reused five saved fixed-retrieval λ=.93 byte-GRU checkpoints per corpus. Evaluated V02 and V03 with identical model weights, exhaustive chronological holdout tails, exact order-4 and 4→3→2→1 backoff. Three alternating repeats per seed/route/index. No training was performed.
- Environment: Existing local CPU environment at `neuron-research-lab/.venv` (Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6), 2 Torch threads.

## Results

| Corpus | Route | V02 NLL | V03 NLL | V03/V02 throughput ratio, mean ± SD | V03 faster seeds |
|---|---|---:|---:|---:|---:|
| Frankenstein | Fixed λ=.93 | 1.53486 ± 0.00067 | 1.53486 ± 0.00067 | 1.030 ± 0.091 | 3/5 |
| Frankenstein | Backoff λ=.93 | 1.50521 ± 0.00075 | 1.50521 ± 0.00075 | 1.069 ± 0.029 | 5/5 |
| Alice | Fixed λ=.93 | 1.64874 ± 0.00045 | 1.64874 ± 0.00045 | 1.070 ± 0.053 | 5/5 |
| Alice | Backoff λ=.93 | 1.58290 ± 0.00082 | 1.58290 ± 0.00082 | 1.080 ± 0.108 | 4/5 |

Paired NLL differences were exactly zero for all seeds/routes/corpora. Throughput ratio is computed from each paired full-measure bytes/second result; the measure includes index feature generation and GRU inference. The model-level speed gain is much smaller than the isolated index gain, as expected because the recurrent model and Python evaluation loop remain in the critical path. Prior fresh-process RSS runs found V03 adds about 2.15 MB on Frankenstein and 0.86 MB on Alice.

## Interpretation and decision

The cached statistics preserve predictions and show a modest mean end-to-end evaluation speed improvement in these reused-checkpoint runs. The fixed-order Frankenstein route was faster in only three of five seeds; backoff Frankenstein and fixed-order Alice were faster in five of five. The Alice backoff result had higher variability. Keep V03 as an experimental inference optimization; retain V02 as the reference/default until timing is reproduced in an independent process/run. This is not a new neuron representation, and it does not beat a plain GRU on total efficiency because external-index memory and construction costs remain.

## Limitations

Timing used three repeats and existing checkpoints, not freshly trained seeds. Runs occurred in one process per corpus and share system-load/allocator effects. RSS was measured separately at index-build time in the preceding five-subprocess study, not as isolated V02/V03 peak model-evaluation RSS. Only two small prose corpora and a small GRU were evaluated.

## Next experiment

Repeat the model-level timing in fresh processes with implementation order alternated across replicates and include peak RSS for the complete index-plus-model evaluation. If the small speed gain reproduces, keep V03 as an optional optimized inference path; then return to the broader research question rather than continuing index micro-optimization.

- Runner: `scripts/evaluate_cached_validation_model_v01.py`
- Raw results: `results/raw/NATURAL-TEXT-RETRIEVAL-LM-CACHED-VALIDATION-MODEL-V01.json`
