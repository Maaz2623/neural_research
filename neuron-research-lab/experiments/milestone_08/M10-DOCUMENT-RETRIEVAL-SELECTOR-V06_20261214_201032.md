> **SUPERSEDED: implementation bug.** The first V06 copy tensor broadcast every candidate payload position into every output position, invalidating answer likelihood and training signal. Do not interpret its retrieval/copy metrics. Corrected V06R1 report: `M10-DOCUMENT-RETRIEVAL-SELECTOR-V06R1_20261214_201508.md`. Original raw output is retained.

# M10-DOCUMENT-RETRIEVAL-SELECTOR-V06

Three-seed screen; candidates are the 13 training-only last utterances, with explicit query speaker text. Chronological Tiny Shakespeare 90/10. Identical 64-unit architecture (66,305 parameters), optimizer, 180 QA+text steps. Candidate selector trained by token mixture NLL plus 0.2 retrieval cross-entropy.

## Results (mean ± sample SD)

| Route | heldout byte NLL | byte accuracy | exact answer | training sec | peak RSS |
|---|---:|---:|---:|---:|---:|
| no_memory | 2.42718 ± 0.01877 | 0.32451 ± 0.00121 | 0.00000 ± 0.00000 | 21.36977 ± 0.39773 | 343157418.66667 ± 1591043.38450 |
| learned_selector | 2.48802 ± 0.02345 | 0.30787 ± 0.00433 | 0.00000 ± 0.00000 | 47.11380 ± 0.06750 | 353665024.00000 ± 926990.95265 |

- retrieval_accuracy: 0.00000 ± 0.00000

- wrong_memory_exact: 0.00000 ± 0.00000

- answer_nll: -0.59275 ± 0.00567

- Paired NLL change (selector minus no memory): +0.06084 ± 0.01743 nats/byte.
- Wrong-memory control cyclically rotates candidate payload association; no extra training.
- Limitation: only 13 supplied speaker keys; candidate pool consists of their single stored utterances. This is a retrieval/copy diagnostic, not open-ended language generation.
- Decision/next: if retrieval fails, test a stronger query/candidate encoder or stop this interface; if it succeeds, replicate on held-out documents and assess NLL/generalization before credit.

Raw: `results\raw\M10-DOCUMENT-RETRIEVAL-SELECTOR-V06_20261214_201032.json`
Runner/config: `scripts/run_m10_document_retrieval_selector_v06.py`, `experiment_configs/m10_document_retrieval_selector_v06.json`
