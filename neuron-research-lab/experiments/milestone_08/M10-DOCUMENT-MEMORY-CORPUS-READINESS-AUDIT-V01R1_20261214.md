# M10 document-memory corpus readiness audit V01R1

- **Date:** 2026-12-14 (Asia/Kolkata)
- **Type:** corpus-format correction and data-readiness scan; not a model benchmark.
- **Question:** Which existing local corpus can support a source-grounded memory probe with an auditable target format?
- **Reproduction:** `.\.venv\Scripts\python.exe scripts\audit_document_memory_corpora_v01.py`

## Correction to V01

V01's speaker-label scan was invalid: it first recognized uppercase labels only, then a broadening change accepted any line with a colon. The first rule missed title-case names; the second counted dialogue text ending in a colon as speaker labels. V01 numbers (including its 872-row test count) are superseded. The corrected parser requires a standalone speaker-label line with title/uppercase tokens and takes the next nonempty line as that speaker's utterance. This heuristic follows the corpus's explicit format; it is not a learned parser.

## Corrected results

Tiny Shakespeare has 7,032 detected speaker-label/utterance pairs under the corrected rule. Under the chronological 90/10 split, the test tail contains 917 tagged utterances, of which 552 (60.20%) use a speaker label seen in training; 365 are cold-start. Thirteen test speaker types occur in the training split; 26 do not. Under chronological 80/20, 492/1,654 test rows (29.75%) have a known speaker. Source order groups plays, so the chronological split produces a large cold-start slice.

Alice's 80/10/10 quote scan is unchanged: its final 10% has 105 curly-quoted spans of 8–400 characters; a crude frequent-name window heuristic finds exactly one candidate name near 46, and multiple candidate names near 44. This is not precision evidence and remains unsuitable for a reliable attribution benchmark.

## Decision and limits

Tiny Shakespeare remains the best first source-grounded probe because character labels are explicit. Preserve its established chronological 90/10 split and report 552 known-speaker rows and 365 cold-start rows separately. Memory is built from the training bytes only. The exact source-label parser has not been audited against an independently annotated set, so the label and next-line format must be documented as a weak corpus-derived interface. No roadmap credit.

The initial experiment implementation also exposed two issues before completion: a regex that missed title-case-only tags, and an off-by-one hint-span shape. Those attempts wrote no complete benchmark result. V01R1 corrected both; its complete five-seed raw output is separate.

## Artifacts

- Corrected scan script: `scripts/audit_document_memory_corpora_v01.py`
- Source-grounded experiment report: `experiments/milestone_08/M10-DOCUMENT-SPEAKER-MEMORY-V01R1_20261214_130407.md`
- Source-grounded raw results: `results/raw/M10-DOCUMENT-SPEAKER-MEMORY-V01R1_20261214_130407.json`
