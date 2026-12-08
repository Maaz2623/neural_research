# Research Roadmap — Toward Language Generation with BRN

**Roadmap owner:** Neuron Research Lab  
**Updated:** 2026-12-08
**Ultimate objective:** build a model that learns and generates language, while testing whether the BRN relational memory provides measurable benefits in learning, retention, or efficiency.

This is an evidence-gated roadmap, not a promise of dates or a claim that BRN will win. Relational memory and source-aware EDRN remain competing memory candidates; neither has shown a general text-generation gain. The RNN/GRU/LSTM/Transformer comparison is a fixed decoder reference.

## Where we are

- The lab has reproducible experiment configs, runners, per-seed result records, checkpoints, reports, and plots.
- Confidence-aware relational-memory routing has fresh-seed-confirmed results on **synthetic structured-recall tasks**. A new EDRN stable/pending confidence route is the current candidate, but its slight pooled lead over BRN-confidence needs validation on a different fact domain and query templates. No condition has yet shown a reliable natural-text generation gain.
- A small causal byte predictor has been trained on Tiny Shakespeare. In M09 V02, four roughly parameter-matched models were trained for 250 updates across three seeds. Transformer validation perplexity was 20.66 ± 0.59; all samples were still mostly garbled. BRN was not part of that run.
- We therefore have a language-model training path and a promising memory component, but not yet a BRN-augmented language model.

**Latest transfer gate:** M09 V05R1 evaluated stability-confidence EDRN with a parser that passed a new-domain held-out gate (99.69% mean field accuracy). Exact candidate selection was 35.7% ± 3.8% for EDRN-confidence, 34.3% ± 4.1% BRN-confidence, and 4.5% ± 2.3% EDRN-global. EDRN-confidence beat its global control on 5/5 seeds and BRN-confidence on 4/5 (+1.48 ± 3.23 pp), with lower estimated memory state (1,426 B vs 2,370 B). This supports transfer to a second synthetic fact domain and different query wording; it remains candidate-ranked QA. **Next:** test unconstrained byte continuation so the model must generate a response without a supplied answer list. Score fact correctness separately from prose perplexity. Report: [M09 V05R1](../experiments/milestone_08/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.md); [architecture/interface design](../architectures/experimental/edrn_stability_confidence_decoder_v01.md).

## Evidence map

| Capability | Current evidence | Status |
|---|---|---|
| Store and retrieve structured changing facts | Synthetic online relational-memory experiments | Demonstrated on controlled tasks |
| Adjust to changing reliability of information sources | EDRN V0.6 source score fell after independent correction and recovered with new corroboration | Mechanism shown on synthetic tuples; memory cost and collusion remain open |
| Help a decoder use memory | Confidence-aware BRN routing beat its memory controls on synthetic answer retrieval | Confirmed on that task only |
| Parse relationships from text | Earlier generated-template parser experiments | Prototype; needs stronger wording and noise tests |
| Predict bytes in real text | Tiny Shakespeare RNN/GRU/LSTM/Transformer baseline | Training works; outputs remain weak |
| BRN improves text loss or generation | No direct matched experiment yet | **Open — immediate target** |
| Continuously learn from documents without forgetting | No real-text demonstration | Open |
| Beat strong language models on quality and efficiency | No evidence | Long-term objective |

## Research path

### Stage 1 — Make BRN language-facing (in progress)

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

### Stage 2 — Stress the relational update rule

After Stage 1 passes its parser gate, vary one factor at a time:

- Multiple independent entities and relations in one stream.
- New facts arriving after old facts have been queried.
- Revisions that conflict with stored facts.
- One-off noisy or misattributed observations.
- Long distractor intervals before recall.
- Repeated, forgotten, and relearned facts.
- New wording and unseen entity/relation combinations.

Measure learning-before/after accuracy, forgetting, revision lag, false updates, backward/forward transfer, memory, and compute. Keep the no-memory, last-write, and BRN controls paired on identical streams. Only introduce replay or other continual-learning baselines when they address a specific failure in this stage.

### Stage 3 — Connect BRN to byte-level language modeling (initial integration complete)

Use the Stage 1 parser and memory in a causal byte decoder. Train and evaluate the same corpus and split with:

1. Decoder alone.
2. The same decoder with last-write retrieval.
3. The same decoder with BRN retrieval.
4. BRN with confidence-aware routing.

Initially test passages with explicit recurring facts and later questions or continuations that depend on those facts. The text parser must infer the relations from bytes; do not supply structured gold events at test time. Preserve a standard next-byte evaluation so memory cannot gain only on hand-selected QA prompts.

**Measures:** validation cross-entropy and byte perplexity, exact fact-answer accuracy, generation samples, bytes/tokens per second, training and inference time, parameters, memory state, and peak memory. Separate ordinary next-byte quality from fact-retention accuracy; do not collapse them into a single score.

### Stage 4 — Continual learning across documents

Feed documents sequentially, with relationships introduced, revised, contradicted, and revisited. Test whether BRN can update stored knowledge without retraining the full decoder and without damaging earlier language behavior. Compare against the fixed decoder, replay, and a simple key-value memory on identical document order and budget.

Require fresh-seed replication and at least one held-out text source before making broad claims. Report forgetting and update cost alongside language loss.

### Stage 5 — Efficiency and scale

Only optimize the variants that show an accuracy or retention benefit. Profile the actual hot path; then evaluate sparse writes, batching, precision, state compression, and conditional routing. Test equal-parameter, equal-training-budget, and equal-inference-budget settings where feasible. Maintain a Pareto view across language loss, recall, throughput, parameter count, and memory.

### Stage 6 — Broader language feasibility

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

## Immediate work item

Run an EDRN support-threshold sweep against BRN and last-write on matched noisy/revision streams; measure stable-fact accuracy, revision delay, noise acceptance, memory and compute. Then test the best retrieval rule in the no-hint decoder.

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
