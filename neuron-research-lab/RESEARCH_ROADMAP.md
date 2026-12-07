# Research Roadmap

Updated 2026-12-07. This is the operational roadmap, centered on the project's goal of language generation with a useful relational-learning primitive. Historical experiment outcomes remain in `RESEARCH_LOG.md` and their versioned reports.

## Current focus

**Stress-test the packed event-driven revision rule.** On six sequential synthetic documents with one-off contradictions and confirmed revisions, packed EDRN V0.4 reached 96.67% ± 1.17% late query accuracy vs 95.28% ± 0.84% for BRN V0.11, with +1.39 ± 1.37 pp paired gain in 4/5 seeds. It matched dictionary EDRN V0.3 while reducing estimated state from 20,532 B to 1,426 B. BRN's adaptive and fixed-noise versions had identical accuracy, so online noise adaptation failed to help here. Because revisions were encoded as adjacent confirmations, vary confirmation count/spacing and include single-event or delayed revisions before accepting EDRN as the stronger general rule. Measure false revisions, retention, update/read cost, and state. This remains synthetic memory evidence, not LM superiority.

## Current position

| Component | Evidence/status |
|---|---|
| Confidence-aware BRN | Fresh-seed-confirmed on synthetic relational recall |
| Text-to-relation parser | M09 V01: 99.70% field match on held-out controlled templates |
| Real-text byte decoder | Trains on Tiny Shakespeare, but current 250-update samples are weak |
| Controlled byte-answer selection: confidence BRN 30.83%, global BRN 4.28%, last-write 4.33%, no memory 2.20% | Passed its five-seed gate on closed-vocabulary QA; open-domain LM benefit unproven |
| Continuous learning from text | Not yet demonstrated |

## Next gated steps

1. **Completed — BRN Text Decoder V01:** train a parser on controlled relational text, pass only predicted relations to BRN, and train a question decoder. On five matched seeds, confidence BRN scored 55.19% ± 2.99% held-out exact answer accuracy vs 31.34% ± 6.18% BRN global-copy and 29.24% ± 6.05% last-write. Its paired gain was positive 5/5 seeds. This is a controlled QA result, not an LM result.
2. **Immediate — independent replication:** use fresh seeds and a separately generated relational-text domain with held-out templates/entities. Keep byte-answer quality separate from ordinary prose perplexity and report all costs.
3. **Stress continual text learning:** if replication holds, feed sequential documents with revisions, contradictions, distractors, forgetting/relearning and delayed recall. Measure retention, update lag, false revisions, state and compute.
4. **Language feasibility:** only after those gates, test less controlled text and compare against matched byte RNN/GRU/Transformer decoders.

The detailed experimental design, success gates, metrics, and decision rules are in [`docs/ROADMAP_TO_LANGUAGE_GENERATION.md`](docs/ROADMAP_TO_LANGUAGE_GENERATION.md). `CURRENT_STATUS.md` is the resume point.
