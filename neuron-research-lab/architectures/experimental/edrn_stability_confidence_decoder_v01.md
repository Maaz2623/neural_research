# EDRN Stability-Confidence Decoder Route v0.1

## Summary

This is a memory-to-decoder interface built on the packed EDRN V0.4 relation state. It does not change the neuron's stored state or update rule. At query time, EDRN exposes whether the stable relation has an unresolved live revision candidate. A shared causal byte-GRU learns how strongly to copy the retrieved value based on that signal.

## State and confidence feature

For relation slot `i`, EDRN stores a stable value `m_i`, a candidate value `q_i`, a support count, and the candidate's most recent step. At query step `t`, define a live candidate by:

`L_i(t) = 1[q_i != 0 and t - last_i <= evidence_window]`.

The decoder confidence feature is:

`c_i(t) = 0` if no stable value is available; otherwise `c_i(t) = 0.5` when `L_i(t)=1`, and `c_i(t)=1.0` when no live candidate is pending.

The two nonzero values are a hand-designed uncertainty proxy. They are not calibrated probabilities and do not establish that a value is factually true.

## Decoder route

Let `z_t` be the byte decoder's ordinary logits and `v_i` the retrieved value rendered as answer bytes. The learned gate is:

`alpha(c) = softplus(w_0 + w_1 * logit(clip(c, epsilon, 1-epsilon)))`.

At positions inside an answer span, the corresponding retrieved byte logit receives an additive bias:

`z'_t = z_t + alpha(c) * one_hot(v_i[t])`.

If no memory value is available, no hint is applied. Ordinary prose bytes receive no memory route. The gate parameters are trained with the decoder; the EDRN candidate/stable state is produced by its existing event rule.

## Learning and compute

- Text events are parsed by a learned neural parser; predicted relation tuples drive writes and reads. Gold tuples are used only for evaluation.
- The decoder is trained on one answer-span batch and one Tiny Shakespeare next-byte batch per optimizer step.
- The EDRN global-route control has the same memory and retrievals but a single global copy bias. This isolates the value of exposing pending-revision uncertainty to the decoder.
- The confidence route adds one scalar gate parameter relative to global routing. EDRN V0.4's measured relation-state estimate remains 1,426 B for this benchmark.
- Decoder training is O(sequence length × hidden-state work); the route adds a small O(answer length) logit update. Candidate ranking still evaluates all 48 candidates and dominates this controlled QA inference workload.

## Evidence

### Discovery and fresh-seed replication

On the original domain/template family, the route averaged 29.6% ± 8.0% exact candidate-answer selection across five seeds and improved over EDRN-global by +26.67 ± 8.38 percentage points, positive on 5/5. A five-seed fresh-seed replication scored 24.8% ± 8.9%; it again improved over EDRN-global on 5/5, while its comparison to BRN-confidence was effectively tied (24.8% vs 24.3%, 3/5 wins).

### New domain and held-out query wording

A parser-augmented transfer experiment introduced new contexts, entities, relation labels, categorical values, and held-out fieldnote/docket templates. Across five seeds, held-out parser field accuracy averaged 99.69%. Stability-confidence EDRN scored 35.7% ± 3.8% exact candidate selection versus 34.3% ± 4.1% BRN-confidence and 4.5% ± 2.3% EDRN-global. It beat EDRN-global on 5/5 seeds (+31.27 ± 3.06 pp) and exceeded BRN-confidence on 4/5 seeds (+1.48 ± 3.23 pp). The stability route used 1,426 B of memory state versus 2,370 B for BRN-confidence. Mean decoder training time was 34.2 s/seed vs 36.1 s for BRN-confidence; candidate-ranking inference was 3.43 s vs 3.29 s. These short CPU timings do not demonstrate a general speed advantage.

Canonical cross-domain report, raw data, and graph: `experiments/milestone_08/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.md`, `results/raw/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.json`, `results/plots/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.svg`.

## Failed transfer attempt and parser lesson

The first domain-C attempt used a much more abrupt fieldnotes query shift. On seed 69201, mean parser field accuracy was 85.70%; query-only context/subject/relation accuracy was 57.5%/52.9%/33.3%. The five-seed memory comparison was stopped at the predeclared parser gate after its first complete paired seed. That partial seed is preserved, but its memory scores are not evidence about the architecture. Diversifying parser training with role-marker and field-order paraphrases restored the parser gate on the new held-out wording. Diagnostic: `scripts/diagnose_m09_domain_c_parser.py`, `results/raw/M09-EDRN-PARSER-TRANSFER-DIAGNOSTIC_seed69201.json`.

## Interpretation and limits

The evidence supports a useful design principle for this setting: exposing pending-revision uncertainty lets a decoder make more selective use of event-driven memory. The fresh-domain run is the strongest transfer evidence so far, but its average advantage over BRN-confidence is modest and varies by seed. Evaluation is still generated closed-vocabulary QA with candidate ranking. The shared byte-GRU's prose perplexity is a separate measurement; this is not an open-ended language-generation result or a comparison against a Transformer language model.

## Next experiment

Keep the route fixed and test memory-assisted unconstrained byte continuation: provide a prompt containing a queried fact, allow the byte decoder to generate without a supplied candidate list, and score factual correctness separately from fluency/perplexity. Compare against direct decoding, EDRN-global, and BRN-confidence, preserving parser errors and memory/decoder costs separately.
