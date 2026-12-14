# M10 document-memory corpus readiness audit V01

> **SUPERSEDED — do not use the Tiny Shakespeare speaker counts in this report.** Its first scan matched the wrong label format and the reported 872-row tail count was invalid. Use [corrected V01R1](M10-DOCUMENT-MEMORY-CORPUS-READINESS-AUDIT-V01R1_20261214.md), which requires standalone speaker-label lines and counts 917 tail utterances (552 known-speaker, 365 cold-start).

- **Date:** 2026-12-14 (Asia/Kolkata)
- **Type:** corpus/data readiness scan; not a model benchmark and earns no roadmap credit.
- **Question:** Which existing text corpus supports a leakage-controlled first test of generation from training-document memory?
- **Method:** Reproducible local scan using `scripts/audit_document_memory_corpora_v01.py`. Tiny Shakespeare speaker labels were counted under chronological 80/20 and 90/10 byte/character splits. Alice quote spans were inspected under 80/10/10 chronological splits. A crude name-window heuristic was used only to estimate potential coverage; it is not a parser or precision measure.
- **Data:** existing cleaned local corpora, UTF-8 text. No external data or model training was used.

## Results

Tiny Shakespeare contains 6,044 explicit speaker-tagged lines. Under the established chronological 90/10 split, the final 10% contains 872 tagged lines; 555 (63.65%) have a speaker label that also occurs in the first 90%. That is enough for an initial known-speaker slice, but only 11 of 30 test speaker types occur in training. At 80/20, only 407 of 1,510 test lines (26.95%) have a training-seen speaker, reflecting the source's play-by-play ordering. Therefore speaker-memory evaluation must report known-speaker and unseen-speaker slices separately; a pooled score would hide cold-start failures.

Alice has 824 curly-quoted spans of 8–400 characters in the first 80%, 138 in validation, and 105 in test. The weak candidate-name proximity heuristic marks 46 test spans as having exactly one candidate name within 110 characters, while 44 have multiple candidate names. This does not establish correct speaker attribution, and the ambiguity is too high to use as a target parser without manual validation.

## Interpretation / decision

Use Tiny Shakespeare's explicit source speaker tags for the first narrow document-memory bridge. Preserve the existing chronological 90/10 text split. Build any memory only from the training portion; report a primary result on the 555 test lines whose speakers were observed in training and separately report the 317 cold-start lines. Treat the source speaker tag as metadata for this diagnostic rather than claiming learned extraction. Include the ordinary byte-GRU with no memory and a retrieval/copy upper bound; report NLL, exact utterance recall, free-running output, and memory/runtime costs separately. This establishes a source-grounded retrieval interface, not open-domain understanding.

Do not use Alice dialogue as the first target until attribution has a manually checked precision/coverage set. This rejects a tempting but weak corpus route before spending model-training compute.

## Limitations

- Counts describe only the local corpus formatting and chosen split boundaries.
- The speaker-tag coverage scan does not measure answer quality or memory utility.
- The Alice heuristic can produce false attributions and is explicitly not an evaluated parser.
- The Shakespeare corpus is small, stylized, and role-labeled; results cannot establish ordinary-prose language ability.

## Next experiment

Create a training-document-only speaker-to-utterance memory from the first 90% of Tiny Shakespeare. Train a small byte-GRU on the same source text and a matched query/answer stream. Compare no memory, retrieval-conditioned generation, and literal copy on the known-speaker test slice; report cold-start speakers separately. Use at least five paired seeds and score exact utterance reproduction, byte loss, free-running continuations, plus resource cost. Only if the interface works should the next step attempt learned speaker/entity extraction from ordinary Gutenberg prose.

## Reproduction

```powershell
cd D:\projects\NEURAL_RESEARCH\neuron-research-lab
.\.venv\Scripts\python.exe scripts\audit_document_memory_corpora_v01.py
```
