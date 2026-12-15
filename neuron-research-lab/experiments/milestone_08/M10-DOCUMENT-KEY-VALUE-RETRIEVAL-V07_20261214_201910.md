> **Protocol correction:** implementation used all 274 keys in the training-memory map, not the intended 13 known-test-speaker subset. The reported test accuracy denominator is 26 prompts (13 speakers × 2 templates); uniform candidate chance is 1/274 = 0.36%. Raw runs are preserved.

# M10-DOCUMENT-KEY-VALUE-RETRIEVAL-V07

Three-seed screen; candidates are 13 training-only speaker-key / last-utterance value pairs. Query speaker labels are embedded as keys; test wording is held out. Chronological Tiny Shakespeare 90/10. Identical 64-unit architecture (66,305 parameters), optimizer, 180 QA+text steps. Key/value selector trained by token mixture NLL plus 0.2 retrieval cross-entropy.

## Results (mean ± sample SD)

| Route | heldout byte NLL | byte accuracy | exact answer | training sec | peak RSS |
|---|---:|---:|---:|---:|---:|
| no_memory | 2.40068 ± 0.01671 | 0.32542 ± 0.00171 | 0.00000 ± 0.00000 | 21.35435 ± 1.05117 | 343304874.66667 ± 1161664.40255 |
| learned_selector | 2.42446 ± 0.00925 | 0.32132 ± 0.00594 | 0.00000 ± 0.00000 | 37.73003 ± 0.58617 | 348226901.33333 ± 262346.58839 |

- retrieval_accuracy: 0.00000 ± 0.00000

- wrong_memory_exact: 0.03846 ± 0.03846

- answer_nll: 2.31898 ± 0.01259

- Paired NLL change (selector minus no memory): +0.02378 ± 0.00838 nats/byte.
- Wrong-memory control cyclically rotates candidate payload association; no extra training.
- Limitation: only 13 supplied speaker keys; candidate pool consists of their single stored utterances. This is a retrieval/copy diagnostic, not open-ended language generation.
- Decision/next: if retrieval fails, test a stronger query/candidate encoder or stop this interface; if it succeeds, replicate on held-out documents and assess NLL/generalization before credit.

Raw: `results\raw\M10-DOCUMENT-KEY-VALUE-RETRIEVAL-V07_20261214_201910.json`
Runner/config: `scripts/run_m10_document_key_value_retrieval_v07.py`, `experiment_configs/m10_document_key_value_retrieval_v07.json`
