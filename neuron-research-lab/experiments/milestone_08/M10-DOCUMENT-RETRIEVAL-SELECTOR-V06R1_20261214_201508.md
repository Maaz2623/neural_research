> **Protocol correction:** implementation used all 274 keys in the training-memory map, not the intended 13 known-test-speaker subset. The reported test accuracy denominator is 26 prompts (13 speakers × 2 templates); uniform candidate chance is 1/274 = 0.36%. Raw runs are preserved.

# M10-DOCUMENT-RETRIEVAL-SELECTOR-V06R1

Three-seed screen; candidates are the 13 training-only last utterances, with explicit query speaker text. Chronological Tiny Shakespeare 90/10. Identical 64-unit architecture (66,305 parameters), optimizer, 180 QA+text steps. Candidate selector trained by token mixture NLL plus 0.2 retrieval cross-entropy.

## Results (mean ± sample SD)

| Route | heldout byte NLL | byte accuracy | exact answer | training sec | peak RSS |
|---|---:|---:|---:|---:|---:|
| no_memory | 2.40795 ± 0.01017 | 0.33034 ± 0.00285 | 0.00000 ± 0.00000 | 26.24203 ± 2.41426 | 343654400.00000 ± 2233717.46350 |
| learned_selector | 2.41973 ± 0.01693 | 0.32718 ± 0.00715 | 0.00000 ± 0.00000 | 45.32039 ± 4.53040 | 351517354.66667 ± 2620855.40148 |

- retrieval_accuracy: 0.00000 ± 0.00000

- wrong_memory_exact: 0.00000 ± 0.00000

- answer_nll: 2.29665 ± 0.02538

- Paired NLL change (selector minus no memory): +0.01178 ± 0.01107 nats/byte.
- Wrong-memory control cyclically rotates candidate payload association; no extra training.
- Limitation: only 13 supplied speaker keys; candidate pool consists of their single stored utterances. This is a retrieval/copy diagnostic, not open-ended language generation.
- Decision/next: if retrieval fails, test a stronger query/candidate encoder or stop this interface; if it succeeds, replicate on held-out documents and assess NLL/generalization before credit.

Raw: `results\raw\M10-DOCUMENT-RETRIEVAL-SELECTOR-V06R1_20261214_201508.json`
Runner/config: `scripts/run_m10_document_retrieval_selector_v06r1.py`, `experiment_configs/m10_document_retrieval_selector_v06r1.json`
