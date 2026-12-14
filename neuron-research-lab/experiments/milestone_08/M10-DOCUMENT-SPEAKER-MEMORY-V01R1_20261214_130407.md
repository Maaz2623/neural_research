# M10-DOCUMENT-SPEAKER-MEMORY-V01R1

- **Research question:** Can a byte-GRU generate source-grounded speaker utterances from a small explicit relational memory on real text, and does a learned hint help over a parameter-matched no-memory decoder?
- **Hypothesis:** A memory hint carrying the training-source utterance will improve exact utterance reproduction on unseen query phrasings; a literal payload copy defines the retrieval ceiling.
- **Protocol:** five paired seeds `[82001, 82003, 82007, 82009, 82013]`; identical 64-hidden-unit byte-GRUs and 180 paired training iterations per route. Each iteration performs one AdamW QA update and one AdamW Tiny Shakespeare next-byte update (360 optimizer steps total), with gradient norm clipped at 1.0. The no-memory and learned-hint models have identical parameter counts; the hint route receives retrieved UTF-8 bytes only over answer positions. Four query phrasings train; two held-out phrasings evaluate. Test keys are explicit source speaker labels; no parser is used. Literal copy is a deterministic upper bound, not a trained model.
- **Data / no leakage:** `1,115,394` UTF-8 bytes, chronological 90/10 split. Memory contains the last non-empty speaker-tagged line from the first 90% only. The QA answer is that training-source line. Test queries are limited to speakers occurring in both splits; test-source utterance text never enters the memory payload.
- **Coverage:** 13 known speaker types; 552 tagged test lines belong to known speakers. 26 speaker types / 365 tagged lines are cold-start and have no memory answer. Primary QA has 26 rows; rows repeat each speaker under two held-out prompts.
- **Environment:** `{"python": "3.11.18", "torch": "2.15.0+cpu", "numpy": "2.4.6", "platform": "Windows-10-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "threads": 4, "device": "CPU"}`.

## Results (mean ± sample SD across five paired seeds)

| Route | Exact held-out utterance | Teacher-forced answer NLL (nats/byte) | Held-out byte NLL | Train seconds | Peak RSS bytes | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| No memory | 0.00 ± 0.00% | 2.2707 ± 0.0266 | 2.3969 ± 0.0205 | 24.44 ± 1.66 | 315781120 ± 60625438 | 58,049 |
| Learned hint | 0.00 ± 0.00% | 1.6883 ± 0.0213 | 2.3998 ± 0.0204 | 26.52 ± 4.03 | 317993779 ± 62144548 | 58,049 |
| Literal copy ceiling | 100.00% | not calibrated | not a language model | n/a | payload 10,482 bytes | 0 |

Paired exact-answer difference, learned hint minus no-memory: **+0.00 ± 0.00 percentage points**, positive on 0/5 seeds. Per-seed differences: `[0.0, 0.0, 0.0, 0.0, 0.0]`.

The learned memory hint improved teacher-forced answer NLL by **0.58235 ± 0.00552 nats/byte** (positive gain on 5/5 seeds), while ordinary held-out byte NLL changed by **+0.00291 ± 0.00116 nats/byte** (positive is worse; worse on 5/5 seeds).

![Exact generation and teacher-forced loss](../../results/plots/M10-DOCUMENT-SPEAKER-MEMORY-V01R1_20261214_130407.svg)

## Interpretation and limits

This is a narrow document-grounded retrieval QA bridge on real source text. Speaker labels are supplied metadata, so it does not test open-text entity extraction. The target is a training-source utterance rather than the next utterance in the held-out narrative. The known-speaker set has only 13 unique entities; query rows repeat those keys and do not create independent examples. The literal-copy ceiling is deterministic by construction. Ordinary held-out byte NLL measures the jointly trained models without retrieval; do not interpret small differences as broad language gains. Raw JSON contains per-seed scores and representative free-running samples. Per-query inference latency was not separately instrumented, so no throughput claim is made.

## Decision / next

This cycle tests whether the memory-to-decoder bridge survives variable strings extracted from a real corpus, beyond synthetic answer vocabularies. It does not establish a useful language model or an architecture breakthrough. If learned hints fail while exact retrieval/copy succeeds, the next change should be a trainable copy gate/pointer trained on source-derived spans; if the hint route improves exact output but not prose NLL, proceed to document-grounded continuation and second-corpus replication. Cold-start remains a separate retrieval-coverage limitation. Roadmap stays 41.5% complete; 58.5% remains.

## Artifacts

- Raw results: `results/raw/M10-DOCUMENT-SPEAKER-MEMORY-V01R1_20261214_130407.json`
- Config: `experiment_configs/m10_document_speaker_memory_v01.json`
- Runner: `scripts/run_m10_document_speaker_memory_v01.py`
- Corrected corpus audit: `experiments/milestone_08/M10-DOCUMENT-MEMORY-CORPUS-READINESS-AUDIT-V01R1_20261214.md`
- Route leaderboard: `results/leaderboard/m10_document_speaker_memory_v01r1.csv`
