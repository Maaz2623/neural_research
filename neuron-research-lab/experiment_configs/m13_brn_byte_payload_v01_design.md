# M13 BRN byte-payload experiment V01 — preregistration

Status: design locked; implementation and execution pending. This experiment isolates the current vocabulary bottleneck before attempting natural prose.

## Question and falsifiable hypothesis

When entity/relation parsing is held fixed, does retaining the literal observed value bytes in relation memory enable exact generation of unseen value spellings, and how much accuracy is lost to relation retrieval/revision? Hypothesis: payload retrieval will produce exact answer strings whenever it returns the correct relation slot, while end-to-end accuracy will be bounded by slot parsing and memory arbitration. This would establish an interface capability only; it would not show compositional language understanding or a language-model breakthrough.

## Design constraints

- Use generated held-out values whose spellings are absent from every decoder training example and absent from any value-ID vocabulary. Generate byte strings from compositional pieces (e.g. two learned morphemes) plus nonce combinations, and include an independent set of arbitrary nonce strings to distinguish composition from copying.
- The input parser may identify the entity and relation from held-out paraphrases, but must emit the exact value span from the input bytes. Record entity/relation exactness and value-span byte exactness separately. No global gold-value table may be consulted at evaluation.
- Store `{entity, relation, raw_value_bytes, evidence}` in a versioned BRN-style memory. Query returns the value payload and confidence. Keep the old fixed-ID BRN route as an ablation; include last-write and no-memory controls. Add a direct-span-copy oracle only as an upper bound.
- Use paired seeds and identical generated document/query streams across conditions. Separate seen spellings, compositional unseen combinations, arbitrary unseen strings, revisions, and distractors.
- Measure slot accuracy, exact payload retrieval, end-to-end exact generation, parser span accuracy, state bytes, update/query latency, and failures by split. Report mean and SD across seeds; preserve raw per-example outputs.

## Gate

Screen with at least five paired seeds. Require parser entity/relation exact match ≥95% and byte-span exact match ≥99%; payload route must beat fixed-ID BRN exact answer generation by ≥10 percentage points on compositional unseen combinations, positive on ≥4/5 seeds, while remaining within 2 points of the direct-span-copy upper bound. Arbitrary nonce and conflict/revision results must be reported regardless of pass/fail. Passing only when the gold relation key is supplied does not pass the end-to-end gate.

## Interpretation boundary and next step

Even a pass establishes only text-span storage/retrieval and copying in controlled documents. It does not establish open-ended prose modeling. If the parser gate fails, fix extraction before judging memory. If parser passes but retrieval fails, revise the memory update rule. If retrieval passes but generation fails, diagnose the copy interface. Only after this screen should the system enter a real-text continuation test with matched no-memory, last-write, BRN, and EDRN controls and separate language-loss/fact-retention outcomes.
