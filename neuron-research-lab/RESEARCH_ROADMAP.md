# Research Roadmap

Updated 2026-12-08. This is the operational roadmap, centered on the project's goal of language generation with a useful relational-learning primitive. Historical experiment outcomes remain in `RESEARCH_LOG.md` and their versioned reports.

## Current focus

**M12 fixed-threshold screening is complete.** BRN-global retrieved 64.88% ± 2.21%, last-write 60.93% ± 0.73%, and EDRN thresholds 1/2/3 reached 60.93%/55.25%/40.16% on five paired seeds. Threshold 1 is last-write-equivalent; more support increased revision lag. EDRN is smaller (1,426 B vs 2,370 B) and faster in this memory-only CPU pass, but BRN has higher retrieval accuracy. **Next:** checkpoint and classify errors into revision lag, noise overwrite, and parser error. Use that diagnosis to formulate one adaptive EDRN update rule, then compare on fresh seeds. Do not retest the decoder until retrieval improves.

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

1. **Diagnose memory errors:** add intermediate query checkpoints to the Domain D stream and separate parser mistakes, delayed valid revisions, and noise-driven overwrites.
2. **Test one adaptive EDRN rule:** preregister its evidence/noise adaptation, compare with BRN and last-write on fresh paired seeds, and report accuracy, state, and update/runtime cost.
3. **Retest no-hint generation only if retrieval improves:** reuse M11's byte-GRU setup and preserve decoder/route controls.
4. **Language feasibility:** compare against matched byte RNN/GRU/LSTM/Transformer decoders after memory benefit survives the no-hint test.


The detailed experimental design, success gates, metrics, and decision rules are in [`docs/ROADMAP_TO_LANGUAGE_GENERATION.md`](docs/ROADMAP_TO_LANGUAGE_GENERATION.md). `CURRENT_STATUS.md` is the resume point.
