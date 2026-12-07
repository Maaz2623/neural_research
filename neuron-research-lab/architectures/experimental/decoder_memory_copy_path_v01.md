# Decoder memory copy path v0.1

## Purpose

The BRN language bridge showed that a retrieved value token was often not used by the decoder. This small adapter tests an explicit route from a memory's categorical retrieval into the decoder's answer distribution. It changes the decoder-memory interface; it does not change BRN's internal representation or update rule.

## Definition

Let \(h\) be the decoder state at the answer position, \(\ell(h)\in\mathbb{R}^{V}\) its ordinary answer logits, and \(m\in\{0,\dots,V-1\}\) the value returned by memory. The copy path adds a trainable scalar \(\alpha\) to the retrieved value's logit:

\[
\ell'_y(h,m)=\ell_y(h)+\alpha\,\mathbb{1}[y=m].
\]

If memory has no result, the added term is zero. The scalar is learned jointly using the same cross-entropy objective as the decoder. It adds one trainable parameter and does not require changing the vocabulary, Transformer, or memory state.

## Experiment result

The protocol and full ten-seed results are in `docs/reports/2026-12-03_Learning-to-Copy-from-Relational-Memory.md`. The short result is:

| Condition | Accuracy, mean ± sample SD | Parameters | Estimated state | Memory processing/episode |
|---|---:|---:|---:|---:|
| Direct decoder | 3.23% ± 0.90 pp | 19,264 | 0 B | 0 s |
| Last-write | 35.49% ± 20.31 pp | 19,264 | 4,260 B | 0.000070 s |
| BRN | 33.58% ± 19.86 pp | 19,264 | 858 B | 0.000514 s |
| Last-write + copy path | 50.94% ± 10.26 pp | 19,265 | 4,260 B | 0.000070 s |
| BRN + copy path | 50.00% ± 10.69 pp | 19,265 | 858 B | 0.000514 s |

BRN + copy path minus plain BRN: +16.42 ± 12.44 percentage points paired across ten seeds, positive on every seed and in both five-seed blocks. Last-write + copy path also improved on plain last-write by +15.45 ± 11.51 points, positive on all ten. Thus the adapter improves decoder use of a retrieved value generally; it does not confer an accuracy advantage unique to BRN. BRN + copy path versus last-write + copy path was -0.94 ± 5.88 points paired, effectively tied in this small study. BRN state is smaller, while processing is slower.

## Reproduction

- Initial block: `experiment_configs/m08_brn_language_bridge_v03_copy_gate.json`
- Fresh-seed confirmation: `experiment_configs/m08_brn_language_bridge_v03_copy_gate_confirm.json`
- Runner: `scripts/run_m08_brn_language_bridge_v03_copy_gate.py`
- Aggregation: `scripts/aggregate_m08_copy_gate_runs.py`
- Reader-facing report: `docs/reports/2026-12-03_Learning-to-Copy-from-Relational-Memory.md`
- Aggregated seed data: `results/processed/M08-BRN-COPY-GATE-10SEED-AGGREGATE.json`
- Figure: `results/plots/M08-BRN-COPY-GATE-10SEED-20261203.svg`

## Limits and next design question

These measurements come from structured synthetic relation streams and one-token categorical answers. They do not establish a language-model benefit. The copy strength is one global scalar; the decoder cannot vary its trust by query or memory confidence. Next, expose a calibrated retrieval-confidence signal and make the copy path confidence-dependent. Compare it with this fixed scalar, plain memory input, and no-memory decoding. Keep last-write as the strong accuracy control.
