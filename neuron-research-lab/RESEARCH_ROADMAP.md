# Research Roadmap

Updated 2026-12-08. This is the operational roadmap, centered on the project's goal of language generation with a useful relational-learning primitive. Historical experiment outcomes remain in `RESEARCH_LOG.md` and their versioned reports.

## Current focus

**Updated after the domain-C parser-gated transfer:** the stability-confidence EDRN route generalized to new entities, contexts, relation labels, values, and held-out fieldnote-style wording once parser training included role-marker and field-order variation. Across five seeds, parser field accuracy averaged 99.69%; EDRN stability-confidence reached 35.7% ± 3.8% exact answer selection, vs 34.3% ± 4.1% BRN-confidence and 4.5% ± 2.3% EDRN-global. It beat EDRN-global 5/5 and BRN-confidence 4/5, by +1.48 ± 3.23 pp vs BRN. EDRN state remained 1,426 B. Keep the BRN comparison cautious: this is a small advantage on controlled candidate QA, and free-form generation has not been tested. **Next:** unconstrained byte continuation with memory retrieval available, measuring generated fact correctness separately from prose perplexity and comparing direct, EDRN-global, and BRN-confidence.

**Completed prior step:** M09 V04 and its fresh-seed replication established the stability-confidence signal in the original synthetic domain. The new-domain transfer below is now complete and supersedes that step as the active resume point.

**Completed prior focus:** M09 established the initial decoder controls and M09 V04 tested the stable/pending confidence interface. See the latest results above and the full M09 reports. The current next experiment is cross-domain and cross-template transfer, followed by unconstrained continuation if transfer holds.

**Next: test memory inside the byte decoder as an ablation.** M03 V04 found all seven systems accepted every coordinated two-source false report; fresh independent corrections restored the facts. V0.6b's 16-entry quantized cache cut V0.6's state estimate 82% (18,031 B to 3,235 B), but took longer to update (~4.9 vs ~3.3 ms) and averaged 66 source-cache evictions. Final accuracy was 91.7% for V0.6b and 91.5% ± 0.3% for V0.6, below last-write and V0.5 trust-on at 100%, above BRN V0.11 (89.6%), and above V0.4/trust-off (66.7%). Neither reputation variant is an across-the-board improvement. The next experiment should integrate BRN and selected EDRN variants beside the same byte decoder on controlled structured text QA, then test whether retrieved facts help autoregressive continuations. Keep parser, memory, decoder quality, and costs separate; the text results should decide whether the extra mechanism earns its place.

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
