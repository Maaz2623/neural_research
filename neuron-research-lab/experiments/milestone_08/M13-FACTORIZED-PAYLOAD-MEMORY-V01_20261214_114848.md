# M13-FACTORIZED-PAYLOAD-MEMORY-V01

- Seeds: [73601, 73607, 73613]; timestamp: 20261214_114848; CPU PyTorch 2.15.0+cpu.
- Question: does learned factorized span extraction retain enough raw bytes for useful relational retrieval when facts include revisions and isolated noise?
- 48 slots/seed; half use unseen lexical combinations; six familiar templates; 9 confirmed revisions (two observations each) and 5 isolated conflicting writes. Entity key and retrieval query are oracle-controlled to isolate value extraction and memory update.
- The parser predicts start/end positions, then copies the source span. It is trained on 18 combinations, evaluated on 18 unseen combinations. No natural language or neural decoder.

## Exact final retrieval (mean ± SD across three seed rates)

| Split | Fixed ID | Learned span + last-write | Learned span + confirmation | Oracle span + last-write | Oracle span + confirmation |
|---|---:|---:|---:|---:|---:|
| Seen | 100.0 ± 0.0% | 90.3 ± 2.4% | 100.0 ± 0.0% | 90.3 ± 2.4% | 100.0 ± 0.0% |
| Unseen | 0.0 ± 0.0% | 75.0 ± 19.1% | 81.9 ± 21.4% | 88.9 ± 2.4% | 100.0 ± 0.0% |
| All | 50.0 ± 0.0% | 82.6 ± 8.7% | 91.0 ± 10.7% | 89.6 ± 0.0% | 100.0 ± 0.0% |

## Interpretation

The oracle-span columns isolate memory-policy limits; learned-span columns include boundary mistakes. Revisions and noise can collide on a slot, so report per-slot event labels in raw data and interpret policy outcomes accordingly. Fixed-ID lookup cannot encode held-out combinations. Results are a controlled memory-interface diagnostic, not language modeling or an established-baseline victory.

Mean parser exactness over all write events: 86.6%. Mean span-model training duration: 23.4s/seed; model has 32034 parameters. Runtime excludes Python startup. State byte values are raw payload estimates and omit Python/container overhead.

## Decision and next experiment

Do not spend another cycle only tuning this generated-template parser. The next experiment is the overdue M10 natural-document-context-to-prose test: build memory from training documents, compare no-memory, last-write, BRN/EDRN and byte n-gram controls, and score ordinary held-out byte loss separately from fact-conditioned continuation and exact recall. Even a positive result here does not establish language generation. Roadmap remains 41.5% complete; 58.5% remains.

## Artifacts

- Raw per-write/per-slot results: `results/raw/M13-FACTORIZED-PAYLOAD-MEMORY-V01_20261214_114848.json`
- Plot: `results/plots/M13-FACTORIZED-PAYLOAD-MEMORY-V01_20261214_114848.svg`
- Runner: `scripts/run_m13_factorized_payload_memory_v01.py`
