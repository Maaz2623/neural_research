# Roadmap to a BRN-backed language-generation model

Updated 2026-12-13. This living plan uses **COMPLETE**, **IN PROGRESS**, and **PENDING** labels. The compact roadmap also appears in every research response in this chat.

## Latest research checkpoint — 2026-12-13

V34 completed a three-seed, 2,000-update Frankenstein screen. Joint-global scored 2.14435 ± 0.01046 nats/byte versus matched GRU21 at 2.22437 ± 0.01698, but the four-gram mixture was substantially better at 1.48763 ± 0.00185. The external-bank gain over joint-no-memory was small (0.01359 ± 0.01442); generated samples remained garbled and runtime was higher. Subsequent M10 controlled narrative continuation found a small BRN-confidence byte-NLL gain but 0 exact value prefixes; an evaluation-only hard-copy intervention reached 44.9%, matching memory retrieval. This diagnoses a retrieval ceiling and decoder routing bottleneck, but does not test actual document-grounded prose and changes no **41.5% / 58.5%** roadmap estimate. See `docs/CONTINUATION_CHECKPOINT.md` for artifacts and next experiment. The open sequence is to improve retrieval against EDRN/count baselines, then test BRN/EDRN context on actual held-out natural documents.

M13 BRN byte-payload V01 then tested a narrow interface hypothesis on five seeds: when a template-specific regex supplies the exact value span, a raw-byte two-confirmation register returns unseen compositional strings at 100% exactness, vs 0% for fixed IDs and 90.8% for payload last-write under isolated noise. This is exact source-span storage/copying with a hand-built parser, not learned composition. No roadmap credit. Next, replace the regex with a learned span parser before prose integration.

## How far we are

We are not starting from zero: M09 established trainable Tiny Shakespeare byte-LM baselines, and M13 connected BRN to a byte-GRU that generates answers from retrieved relational values without answer-byte hints. M13's five-seed fresh reproduction reached 52.36% ± 5.85% exact synthetic answers, compared with 19.14% ± 1.58% for standard BRN-global training. This is meaningful progress for controlled fact-answer generation.

We have **not** yet demonstrated a BRN-backed model that learns broad language from text and generates useful open-ended passages. M13 trained a fixed categorical value-ID-to-spelling map using clean synthetic value IDs; its test used the same value vocabulary and template family. The immediate missing capability is compositional transfer to unseen spellings/word combinations. After that we need a real-text BRN integration test, long-context/multi-document retention, and fair matched comparisons.

## Milestones and status

| Milestone | Status | Exit evidence |
|---|---|---|
| Reproducible byte-LM baseline and experiment records | **COMPLETE** | Tiny Shakespeare RNN/GRU/LSTM/Transformer baselines and reproducible experiment artifacts exist. |
| Parser → BRN → controlled text retrieval | **COMPLETE for synthetic text** | Parser and BRN work on generated fact statements and held-out templates; natural document ingestion remains open. |
| BRN-conditioned byte answer generation | **COMPLETE for fixed-vocabulary synthetic QA** | M13 fresh-seed replication: 52.36% ± 5.85% vs 19.14% ± 1.58% standard BRN-global, +33.22 ± 4.97 pp, positive on 5/5 seeds. |
| Compositional value/wording transfer | **PENDING — next** | Generalize to held-out value spellings/combinations and query wording; compare fixed-ID and compositional BRN paths under paired seeds. |
| BRN-backed natural-text byte model | **PENDING** | Train and evaluate on a real text corpus; report language loss, free-form samples, memory-grounded fact accuracy, and matched RNN/GRU/Transformer baselines separately. |
| Continual multi-document language learning | **PENDING** | Measure retention, forgetting, revisions, contradictions, and update cost over document streams. |
| Matched efficiency/scale and useful-model claim | **PENDING** | Fresh-seed and held-out-text reproduction under parameter, training-compute, and inference-compute budgets. |

## Current M13 baseline comparison

| Route | Exact synthetic answer generation |
|---|---:|
| BRN + clean-value warmstart | **52.36% ± 5.85%** |
| BRN + 50/50 clean/retrieved training | 36.23% ± 4.88% |
| Standard BRN-global | 19.14% ± 1.58% |
| Last-write | 15.44% ± 3.27% |
| BRN-confidence | 14.98% ± 1.48% |
| EDRN stability-confidence | 7.20% ± 1.20% |
| Direct | 0.00% |

BRN retrieval was 63.59% ± 3.84%; clean warmstart trained for 42.6 vs 35.3 seconds/seed for standard BRN. Conventional byte-LM cross-entropy scores from M09 are not directly comparable to these synthetic exact-answer scores; M13 also has a larger decoder and a different training mix.

## Next gate: compositional transfer

Test whether BRN-retrieved value content can support held-out spelling combinations and query wording instead of relying on a fixed category-ID lookup. Preserve fixed-ID BRN as an ablation, alongside direct, last-write, BRN-global, BRN-confidence, and EDRN. Use identical seeds/data/budgets, parser-accuracy gate ≥95%, and report exact generation, retrieval, prose loss, parameters, state, and runtime. Set the held-out generation threshold in the experiment config before execution. If transfer passes, move to a small real-text byte model with BRN updates from documents and held-out language metrics.

## Definitions of distance to the goal

- **Trainable byte-level LM:** **COMPLETE as a baseline.** Small conventional models train and generate byte sequences; output quality is weak at the tested budget.
- **BRN-based controlled language-generation prototype:** **COMPLETE in a narrow synthetic QA setting.**
- **BRN-backed general language-generation model:** **PENDING.** Needs lexical transfer, real-text integration, fluent held-out generation, and matched baseline evaluation.
- **Useful LLM-scale replacement or companion:** **LONG-TERM PENDING.** No evidence yet on broad language quality, scaling, or overall efficiency.

## Historical research records

## Research path

### Stage 1 — Make BRN language-facing (COMPLETE for controlled synthetic text; natural text PENDING)

**Question:** Can a learned text parser turn statements into relation events, and can confidence-aware BRN use those events to answer later questions?

Build a small, controlled text domain with names, relations, values, paraphrases, distractor sentences, noisy mentions, and relationship revisions. The final evaluation must feed text to the parser; evaluation code must not hand the BRN gold tuples. Use a held-out paraphrase split so the parser cannot pass by memorizing the exact training sentences. **Substep 1a is complete:** M09 BRN text-memory V01 reached 99.70%±0.20% parser field exact match on held-out templates; sparse BRN reached 65.14%±0.95% answer retrieval versus last-write 61.21%±1.02%, paired +3.93±1.07 pp on all five seeds, with an estimated state of 2,370 B versus 17,842 B. This experiment had no learned answer decoder, so the full end-to-end gate remains open. Its numeric thresholds were not preregistered; treat the result as exploratory. See the dated report and raw record. **Substep 1b is complete:** M09-BRN-TEXT-DECODER-V01 used identical initial shared decoder weights across five paired treatments and passed its predeclared criterion. Confidence BRN reached 55.19% ± 2.99% held-out answer accuracy, vs 31.34% ± 6.18% BRN global-copy, 29.24% ± 6.05% last-write, and 5.82% ± 0.87% direct decoder. Paired gains were +23.85 ± 3.52 pp vs global-copy and +25.95 ± 3.34 pp vs last-write, positive 5/5. This is a controlled relational QA win; language modeling remains unproven. See the versioned report and `architectures/experimental/brn_text_decoder_v01.md`.

Pipeline:

```text
Input statement text
        ↓
Learned relation parser → (entity, relation, value, confidence)
        ↓
Confidence-aware BRN: write, revise, or preserve relation state
        ↓
Question parser → relation query
        ↓
BRN retrieval → decoder answer
```

Use the same decoder and data for no memory, last-write memory, BRN with a global copy gate, and BRN with confidence-aware routing. Keep plain BRN as an ablation to isolate the confidence route. These are controls for the method experiment, not a separate architecture sweep.

**Measures:** parser field exact match; memory retrieval accuracy; end-to-end answer accuracy/NLL; accuracy after distractors; revision delay and stale-answer rate; held-out paraphrase performance; trainable parameter count; parser, memory, and decoder time; state bytes and process peak RSS.

**Predeclared initial gate:** evaluate five paired seeds on fresh test templates. Require at least 95% parser field exact match on the in-domain split; BRN end-to-end answer accuracy must exceed no-memory by at least 5 percentage points on average and be positive on at least 4/5 seeds; BRN must be within 2 points of last-write on held-out paraphrases while using less memory state. Report every condition even if the gate fails. If the parser misses its gate, fix the text interface before interpreting the memory result.

### Stage 2 — Stress the relational update rule (COMPLETE on several synthetic protocols; natural-document transfer PENDING)

After Stage 1 passes its parser gate, vary one factor at a time:

- Multiple independent entities and relations in one stream.
- New facts arriving after old facts have been queried.
- Revisions that conflict with stored facts.
- One-off noisy or misattributed observations.
- Long distractor intervals before recall.
- Repeated, forgotten, and relearned facts.
- New wording and unseen entity/relation combinations.

Measure learning-before/after accuracy, forgetting, revision lag, false updates, backward/forward transfer, memory, and compute. Keep the no-memory, last-write, and BRN controls paired on identical streams. Only introduce replay or other continual-learning baselines when they address a specific failure in this stage.

### Stage 3 — Connect BRN to byte-level language modeling (initial controlled integration COMPLETE; open-ended language model PENDING)

Use the Stage 1 parser and memory in a causal byte decoder. Train and evaluate the same corpus and split with:

1. Decoder alone.
2. The same decoder with last-write retrieval.
3. The same decoder with BRN retrieval.
4. BRN with confidence-aware routing.

Initially test passages with explicit recurring facts and later questions or continuations that depend on those facts. The text parser must infer the relations from bytes; do not supply structured gold events at test time. Preserve a standard next-byte evaluation so memory cannot gain only on hand-selected QA prompts.

**Measures:** validation cross-entropy and byte perplexity, exact fact-answer accuracy, generation samples, bytes/tokens per second, training and inference time, parameters, memory state, and peak memory. Separate ordinary next-byte quality from fact-retention accuracy; do not collapse them into a single score.

### Stage 4 — Continual learning across documents (synthetic mechanism tests COMPLETE; language-document evaluation PENDING)

Feed documents sequentially, with relationships introduced, revised, contradicted, and revisited. Test whether BRN can update stored knowledge without retraining the full decoder and without damaging earlier language behavior. Compare against the fixed decoder, replay, and a simple key-value memory on identical document order and budget.

Require fresh-seed replication and at least one held-out text source before making broad claims. Report forgetting and update cost alongside language loss.

### Stage 5 — Efficiency and scale (PENDING)

Only optimize the variants that show an accuracy or retention benefit. Profile the actual hot path; then evaluate sparse writes, batching, precision, state compression, and conditional routing. Test equal-parameter, equal-training-budget, and equal-inference-budget settings where feasible. Maintain a Pareto view across language loss, recall, throughput, parameter count, and memory.

### Stage 6 — Broader language feasibility (PENDING)

Progress from byte prediction and controlled relational text to a larger small corpus, longer contexts, multi-document retention, and unseen-text generalization. Compare against appropriately sized RNN/GRU/LSTM/Transformer decoders. A small successful prototype is not an LLM; any claim of language-model improvement must follow matched evaluation and independent replication.

### Stage 3 initial result — M09-BRN-BYTE-LM-V01

Five paired seeds passed the predeclared exact answer-selection gate. Confidence BRN scored 30.83% ± 4.59% versus 4.28% ± 1.52% BRN-global, 4.33% ± 1.57% last-write and 2.20% ± 0.69% direct. Its paired gains were +26.55 ± 3.67 pp vs BRN-global and +26.50 ± 3.55 pp vs last-write, positive on all seeds. The learned parser reached 99.96% field exact match. BRN and last-write states were estimated at 2,370 B and 17,850 B. Confidence BRN took more decoder training and inference time, so it did not win on speed. Ordinary Shakespeare byte perplexity was 12.31 ± 0.20 for confidence BRN; the measured answer gain is on a closed-vocabulary controlled QA stream and is not a general language-model result. Full report: `experiments/milestone_08/M09-BRN-BYTE-LM-V01_20261207_114116.md`; raw: `results/raw/M09-BRN-BYTE-LM-V01_20261207_114116.json`; graph: `results/plots/M09-BRN-BYTE-LM-V01_20261207_114116.svg`.

### Stage 3 independent-domain replication — M09-BRN-BYTE-LM-V02

Five new paired seeds tested new entities, contexts, relation labels and values, plus ledger-style held-out templates. Confidence BRN exact candidate selection was 24.61% ± 8.47%, compared with BRN-global 3.98% ± 1.50%, last-write 3.87% ± 1.13%, and direct decoder 2.18% ± 0.25%. Paired gains were +20.62 ± 7.47 pp over BRN-global and +20.74 ± 7.83 pp over last-write, positive in 5/5 seeds. The preregistered gate passed. Parser field accuracy averaged 97.46%, though one seed fell to 92.67%; BRN read accuracy was 52.64%. Estimated state was 2,370 B for BRN and 17,669 B for last-write. Decoder training was slightly quicker than BRN-global (31.2 vs 32.1 s/seed), but candidate ranking was slower (4.31 vs 3.67 s/test set), so there is no overall efficiency win. This independently supports confidence-conditioned answer routing in a second synthetic domain. It does not establish free-form language generation or general LM superiority. Report: `experiments/milestone_08/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.md`; raw: `results/raw/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.json`; graph: `results/plots/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.svg`.

### Stage 3 continual relational documents — M03-BRN-CONTINUAL-DOCUMENTS-V01

Five paired seeds processed six sequential synthetic documents containing 144 relation keys, 20% confirmed revisions per document after the first, and one isolated contradictory observation on 10% of keys/document. A shared text parser had 100% observation field accuracy. BRN V0.11 and fixed-noise BRN V0.10 both reached 95.28% ± 0.84% late-document query accuracy, with exactly zero paired difference; the adaptive-noise hypothesis failed despite the learned noise estimate changing over the stream. Last-write matched them. EDRN V0.3 and packed V0.4 reached 96.67% ± 1.17%, +1.39 ± 1.37 pp over BRN V0.11 in 4/5 seeds. Packed V0.4 matched V0.3's accuracy with 1,426 B estimated state vs 20,532 B, and was smaller than BRN V0.11 (2,370 B) and last-write (17,936 B). The protocol explicitly expresses revision as two adjacent confirmations, which is aligned with EDRN's mechanism; vary confirmation count, spacing, and single-event revisions next. Results compare memory systems with a shared parser, not LM architectures. Full report/raw/graph: `experiments/milestone_03/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.md`, `results/raw/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.json`, `results/plots/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.svg`.

### Stage 3 update-rule robustness — M03-EDRN-REVISION-ROBUSTNESS-V01

Five fresh paired seeds compared last-write, BRN V0.11 and packed EDRN V0.4 across one-shot revisions, adjacent confirmations, confirmations spaced by unrelated observations, and repeated wrong-value bursts. Parser field accuracy was 100%. EDRN scored 79.86% on one-shot changes (−10.42 pp vs BRN; it retained old facts but committed none of the changes), 100% on adjacent and spaced confirmations (+9.72 pp in both), and 83.06% ± 0.83% on clustered noise (−7.22 ± 0.83 pp; repeated noise passed its support threshold). State estimate was 1,426 B vs 2,370 B BRN and 17,936 B last-write. The conjunctive cross-protocol criterion failed. EDRN's useful role is narrower: compact updates with corroborating evidence and isolated errors. Proposed next change: EDRN V0.5 with evidence provenance, so repetitions from one source/document do not count as independent confirmations; separately test whether a high-confidence single-event update can recover one-shot changes without reopening the noise failure. This remains synthetic memory evidence, not a language-model result. Report/raw/graph: `experiments/milestone_03/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.md`, `results/raw/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.json`, `results/plots/M03-EDRN-REVISION-ROBUSTNESS-V01_20261208_120625.svg`.

### Stage 3 provenance-aware EDRN — M03-EDRN-PROVENANCE-V01

EDRN V0.5 adds a pending source ID: repeated candidate statements from the same ID do not increase support; a distinct source confirms and commits. An explicit trusted flag can authorize a one-shot update. Five paired seeds tested six controlled protocols with a 100%-accurate shared parser. V0.5 reached 100% revised-key accuracy for same-document independent sources, delayed independent corroboration, and trusted one-shot revisions; it rejected 100% of repeated same-source noise. It did not update untrusted one-shot or same-source repeated revisions (0% revision accuracy). It also accepted two-source coordinated false noise, showing provenance is not truth validation. The preregistered gate passed. Estimated state was 2,082 B vs 1,426 B V0.4, 2,370 B BRN and 17,936 B last-write. Source and trust metadata were supplied externally, not inferred from text; the test used one update transaction and is not a language-model evaluation. Next: sequential documents with source reliability changes and trusted-source errors, then integrate with the byte decoder. Report/raw/graph: `experiments/milestone_03/M03-EDRN-PROVENANCE-V01_20261208_122433.md`, `results/raw/M03-EDRN-PROVENANCE-V01_20261208_122433.json`, `results/plots/M03-EDRN-PROVENANCE-V01_20261208_122433.svg`.

## Immediate work item — PENDING: compositional value transfer

Test a compositional value encoder with held-out spellings/word combinations and held-out query wording. Compare it to the fixed-ID BRN route that currently leads M13, plus direct, last-write, BRN-confidence, and EDRN. Only after transfer passes should we begin a BRN-backed real-text byte-LM evaluation.

## Decision rules

- **Keep and advance:** the preregistered capability gate passes and the gain survives fresh seeds without unacceptable state or runtime cost.
- **Revise the interface:** parser accuracy fails, or parser succeeds but decoder cannot use retrieved state.
- **Revise the memory:** parsed events are reliable but BRN loses facts, adapts too slowly, or fails against last-write.
- **Reject a component:** a simpler control matches its capability at lower cost across fresh tests.
- **Pause language integration:** fundamental memory failures recur under controlled tests; return to the relevant synthetic capability rather than adding more decoder complexity.

## Record keeping

Each stage gets a versioned config, runner, raw per-seed results, report, and plot. Preserve failed runs and state why they were excluded. `CURRENT_STATUS.md` records the resume point; `RESEARCH_LOG.md` retains dated outcomes; `RESEARCH_ROADMAP.md` links to this focused plan.

## Related records

- Current run state: `CURRENT_STATUS.md`
- Prior method results: `RESEARCH_LOG.md`
- Current objectives: `RESEARCH_OBJECTIVES.md`
- Byte baseline report: `experiments/milestone_08/M09-TINY-SHAKESPEARE-BYTE-LM-V02_20261205_115856.md`
- Confirmed confidence-routing study: `docs/reports/2026-12-04_Confidence-Aware-Relational-Memory-Routing.md`


### Stage 1a result record

M09-BRN-TEXT-RELATION-MEMORY-V01: [report](../experiments/milestone_08/M09-BRN-TEXT-RELATION-MEMORY-V01_20261205_122430.md), [raw per-seed results](../results/raw/M09-BRN-TEXT-RELATION-MEMORY-V01_20261205_122430.json), [graph](../results/plots/M09-BRN-TEXT-RELATION-MEMORY-V01_20261205_122430.svg). The learned parser and memory retrieval path worked on controlled English templates; connecting memory to a learned answer decoder remains the next step.

### M10 independent-domain replication — V01R1 Domain D

Five fresh paired seeds used disjoint entities, contexts, relation labels and answer values, with held-out ledger templates and matched compute. EDRN stability-confidence scored 24.14% ± 2.80% exact byte-generated fact answers vs 15.95% ± 1.57% BRN-confidence; paired gain +8.19 ± 3.73 pp (5/5), and +24.05 ± 2.96 pp vs EDRN-global (5/5). Parser field accuracy was 99.65%. This independently reproduces the M10 direction. The critical interface still supplies retrieved answer bytes position-wise, so next remove that direct copy signal and require generation from relational state. Several final-seed outputs repeated fragments to the byte cap. Report: experiments/milestone_08/M10-EDRN-FREE-BYTE-GENERATION-V01R1-DOMAIN-D_20261208_160535.md.

### M11: relation-conditioned generation without target-byte copy hints

V01 placed a learned retrieved-value embedding only in the GRU initial state; all routes scored 0% exact generated answers across five seeds. V02 concatenated that vector to every recurrent byte input. Exact generation then reached 16.71% ± 4.93% for BRN-global, 14.79% ± 4.50% BRN-confidence, 12.57% ± 3.35% last-write, 9.33% ± 2.83% EDRN stability-confidence, 8.22% ± 3.22% EDRN-global, and 0% direct. This is the first no-answer-byte-hint composition result, but EDRN trails BRN and has lower retrieval accuracy. Next: oracle-retrieval diagnostic and conditional scoring to determine whether the memory or decoder is limiting. Reports: M11 V01/V02 in experiments/milestone_08.

### M11 V03 oracle-retrieval diagnostic

Five fresh seeds compared actual memory against correct value IDs using the same persistent-context byte-GRU. Oracle reached 83.26% ± 4.15% exact answers, actual EDRN stability-confidence 7.27% ± 1.28%, EDRN retrieval accuracy 55.63% ± 2.13%, BRN-global 15.58% ± 2.79%, and BRN-confidence 12.34% ± 2.05%. The oracle uses target categorical IDs but no answer bytes, so it diagnoses the memory-to-decoder interface and is not a system baseline. The large gap identifies retrieval as the main bottleneck; next is an EDRN revision/noise support-threshold sweep against BRN and last-write. Full report: experiments/milestone_08/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC_20261208_180058.md.


### M12 — EDRN threshold retrieval diagnosis

A five-seed retrieval-only sweep on Domain D compared last-write, BRN-global, and EDRN support thresholds 1/2/3 using the same parser predictions and held-out streams. BRN-global scored 64.88% ± 2.21%; last-write and threshold 1 both scored 60.93% ± 0.73%; threshold 2 55.25% ± 2.25%; threshold 3 40.16% ± 1.93%. Threshold 1 matched last-write exactly on every seed; thresholds 2/3 incurred increasingly damaging revision lag. The fixed-threshold improvement hypothesis failed, though EDRN retained lower estimated memory and memory-pass time. Next: checkpoint and classify revision-lag vs noise-overwrite errors, then test a single adaptive rule against BRN. Report: `experiments/milestone_08/M12-EDRN-SUPPORT-THRESHOLD-RETRIEVAL-V01_20261208_183235.md`.


## M13 — BRN-supervised relational byte generation

A decoder-training intervention kept BRN as the primary memory and evaluated every BRN variant using actual retrieved value IDs; no answer-byte hints or oracle test IDs were used. Five paired seeds gave 53.47% ± 5.13% exact answers for clean-value warmstart, 39.05% ± 6.59% for a 50/50 clean/retrieved mix, and 19.21% ± 4.44% for standard BRN training. Clean warmstart beat standard BRN on all five seeds (+34.26 ± 7.07 pp). Tiny Shakespeare PPL was 11.24 vs 11.47; training took 35.7 vs 33.0 seconds/seed. This indicates a strong value-to-byte supervision signal, but remains synthetic short-answer generation and needs fresh-seed/domain replication. Full method: `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.md`; design `architectures/experimental/brn_supervised_relational_byte_generation_v01.md`.


### M13 V01R1 fresh-seed replication

The clean-value BRN warmstart repeated on five fresh seeds: 52.36% ± 5.85% exact generation vs 19.14% ± 1.58% standard BRN, paired gain +33.22 ± 4.97 pp (5/5); mixed training scored 36.23%. BRN retrieval was 63.59%. Decoder training cost rose to 42.6 vs 35.3 s/seed. This supports a repeatable synthetic supervised signal, but the vocabulary and templates are unchanged and the value encoder is a fixed ID lookup. Next, test compositional value representations and lexical/template transfer. Full report: `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.md`.
