# BRN text decoder v0.1 — confidence-routed answer interface

## Status and scope

This is a trainable text-question answering interface that connects a learned text parser to Bayesian Relational Network (BRN) memory. It is not a free-form language model. The result is from a synthetic controlled relational domain with English-like utterances and held-out sentence templates.

## Computation

The parser is a bidirectional GRU that maps a fact or question utterance to a discrete tuple (entity, relation, value, confidence). Only parser predictions are passed to memory. For each relation key k, BRN maintains a compact posterior over possible values and returns the most likely value m with posterior confidence c. The answer decoder is a bidirectional GRU producing base logits z_y from the question. Confidence routing adds a learned bias to the retrieved-value logit:

    z'_y = z_y + alpha(c) * 1[y = m]
    alpha(c) = softplus(w0 + w1 * log(c / (1-c)))

The gate is optimized with answer cross-entropy. The parser and memory are held common across paired decoder conditions; decoder initial weights are reset to the same seed for each condition.

## Controls

- Direct: decoder only.
- Last-write: one latest value per key plus a learned global-copy scalar.
- BRN no-gate: relational posterior is maintained, but not routed into answer logits.
- BRN global: BRN top value receives a learned scalar logit bias.
- BRN confidence: BRN top value receives a confidence-conditioned bias.

## Confirmatory run

Experiment M09-BRN-TEXT-DECODER-V01, dated 2026-12-05, used five paired seeds, 20,000 parser utterances per seed, 10 parser epochs, 16/4/8 train/validation/test episodes per seed, 720 fact observations per episode, 144 relation keys, 48 answer values, revision probability 0.25, and noise rates 0.15 then 0.40. Test templates were held out. CPU: Intel i7-8665U class, 8 logical processors, PyTorch 2.15.0+cpu, four threads. The predeclared pass condition required at least +3 pp over BRN global copy, positive gains in >=4/5 seeds, no more than 2 pp below last-write, and parser field accuracy >=95%.

Confidence BRN achieved 55.19% ± 2.99 pp exact answer accuracy; global-copy BRN 31.34% ± 6.18 pp; last-write 29.24% ± 6.05 pp; direct 5.82% ± 0.87 pp; BRN without a copy route 5.82% ± 0.87 pp. Paired confidence gains were +23.85 ± 3.52 pp over global BRN copy and +25.95 ± 3.34 pp over last-write, positive on 5/5 seeds. Parser field accuracy was 99.99% in this run. The preregistered criterion passed.

The complete report, per-seed raw record, plot, and config are linked from the report at `experiments/milestone_08/M09-BRN-TEXT-DECODER-V01_20261205_124807.md`.

## Cost and interpretation

Parser plus decoder trainable parameters ranged from 76,627 (direct/no gate) to 76,629 (confidence route). Estimated memory state was 2,370 B for BRN and 17,856 B for last-write in this implementation. Decoder-only test inference averaged approximately 0.083 s per 1,152 queries for confidence BRN; this excludes parser and memory preparation, so it is not an end-to-end speed claim. Parser training took about 35 s/seed and answer-decoder training about 6.9 s/seed. BRN confidence routing uses more per-episode memory processing time than the simpler last-write rule.

This establishes an advantage on the specified controlled text-mediated relational QA benchmark. It does not demonstrate improved byte perplexity, unrestricted text understanding, free-form generation, or an LLM. Answer perplexity is over 48 relation values and must not be compared with byte-level language perplexity. State bytes are implementation estimates, not process peak memory.

## Rejected run history

Two prior attempts are preserved. The first completed seed-level work but failed aggregation because a prose criterion was parsed as a mapping. The second had unequal random initialization across treatments and is excluded after fairness audit. The corrected run resets shared decoder initialization and is the valid result. See `experiments/milestone_08/M09-BRN-TEXT-DECODER-V01_FAIRNESS_AUDIT_20261205.md` and the raw failure artifact.

## Next falsifiable step

Integrate confidence-routed BRN with the existing causal byte decoder. Compare decoder-only, last-write, BRN global-copy, and BRN confidence-routing under a shared byte corpus/split and identical training budgets. Report ordinary next-byte cross-entropy/perplexity separately from controlled fact-recall accuracy; an answer-class result cannot substitute for a language-model result.
