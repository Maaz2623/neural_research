# Research Roadmap

Updated 2026-12-08. This is the operational roadmap, centered on the project's goal of language generation with a useful relational-learning primitive. Historical experiment outcomes remain in `RESEARCH_LOG.md` and their versioned reports.

## Current focus

**Updated after independent M10 replication:** On a second fact domain and held-out ledger templates, five fresh paired seeds produced 24.14% ± 2.80% exact fact answers for EDRN stability-confidence vs 15.95% ± 1.57% BRN-confidence. The paired advantage was +8.19 ± 3.73 pp, positive 5/5; EDRN-global was 0.09% ± 0.21%, with +24.05 ± 2.96 pp gain, positive 5/5. The original M10 run showed the same direction. Both use position-wise retrieved-answer bytes, so evidence supports memory-assisted factual generation only. EDRN uses smaller persistent state (1,426 B vs 2,370 B), but slightly lower throughput and comparable process costs. Some outputs looped to the generation cap. **Next:** remove answer-byte hints; condition on a relation representation and make the decoder compose the answer, with explicit loop/stop diagnostics.

**Prior stages:** M09 stability-confidence development, cross-domain parser transfer, and M10's two-domain short-answer replication are complete; historical details remain in versioned reports and the research log.

## Current position

| Component | Evidence/status |
|---|---|
| Confidence-aware BRN | Fresh-seed-confirmed on synthetic relational recall |
| Text-to-relation parser | M09 V01: 99.70% field match on held-out controlled templates |
| Real-text byte decoder | Trains on Tiny Shakespeare, but current 250-update samples are weak |
| Controlled byte-answer selection: confidence BRN 30.83%, global BRN 4.28%, last-write 4.33%, no memory 2.20% | Passed its five-seed gate on closed-vocabulary QA; open-domain LM benefit unproven |
| M10 memory-assisted free byte answers: EDRN stability-confidence 24.14%, BRN-confidence 15.95% on independent Domain D | Fresh five-seed replication passed; retrieved answer bytes were supplied position-wise, so open-ended language generation remains untested |
| Continuous learning from text | Not yet demonstrated |

## Next gated steps

1. **Remove copy hints:** condition the byte decoder on retrieved relational state and generate answer bytes without position-wise target-value input; keep direct, EDRN-global and BRN-confidence routes.
2. **Diagnose generation failures:** log repetition, newline/stop behavior and exactness conditional on correct vs incorrect retrieval; test a declared repetition/termination method as a separate ablation.
3. **Naturalized continual text:** if relation-conditioned composition works, stream documents with changing/conflicting facts and generate longer answers with evidence attribution.
4. **Language feasibility:** compare against matched byte RNN/GRU/LSTM/Transformer decoders on shared text only after removing direct answer-copy assistance.


The detailed experimental design, success gates, metrics, and decision rules are in [`docs/ROADMAP_TO_LANGUAGE_GENERATION.md`](docs/ROADMAP_TO_LANGUAGE_GENERATION.md). `CURRENT_STATUS.md` is the resume point.
