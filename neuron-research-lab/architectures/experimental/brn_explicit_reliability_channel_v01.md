# BRN explicit reliability channel V01

## Definition

For retrieved categorical value `v` and confidence `c`, the original decoder computes `m = tanh(Wv(c * E[v]))`. V01 adds an independent reliability feature basis `q = [c, c^2, 1(v is present)]` and computes `m = tanh(Wv(c * E[v]) + tanh(Wc q))`. The context is repeated as input to a causal byte GRU.

## Intended effect

Separate the question “which value was retrieved?” from “how reliable is it?” A low confidence should be representable without relying only on the norm of the value embedding. This follows retrieval-LM work that adapts retrieval reliance to retrieval quality, while remaining a small recurrent model.

## Learning and cost

Both projections are optimized by ordinary byte-level cross-entropy. The new module adds 256 parameters at hidden size 64; it does not add persistent memory. Asymptotic recurrence remains O(T H^2), with a small O(H) reliability projection per example.

## Test and result

M13-BRN-EXPLICIT-RELIABILITY-CHANNEL-V01 used Domain F and held-out `dispatch_v05`, 3 paired seeds, actual retrieval plus identical 25% synthetic wrong-ID corruption (no oracle-clean IDs). The explicit route scored 0.62% ± 0.64% exact free answers vs 2.43% ± 0.35% for scalar confidence on marked corruption. It improved prose PPL (10.80 vs 11.66) while factual generation fell. Reject this variant for factual answer generation at this budget.

## Limitations

The synthetic question-answer interface is not natural-language retrieval-augmented modeling. Three seeds and a single budget provide screening evidence only. See `experiments/milestone_08/M13-BRN-EXPLICIT-RELIABILITY-CHANNEL-V01_20261210_120159.md`.
