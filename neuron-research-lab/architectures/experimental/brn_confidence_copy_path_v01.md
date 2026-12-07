# Confidence-conditioned BRN copy path v0.1

## Motivation

The ten-seed global-copy study found BRN+copy and last-write+copy nearly tied in mean accuracy, despite BRN's slightly higher retrieval accuracy. Among correctly retrieved values, the decoder used last-write's value a little more reliably. A replay diagnostic also found that BRN's top-value posterior confidence predicts retrieval correctness: values above 0.9 were correct on 87.33% of queries, compared with 49.12% in the 0.5–0.6 confidence bin. This motivated letting the decoder modulate copy strength by query confidence.

## Formulation

Let \(h\) be the causal decoder state, \(m\) the BRN's maximum-posterior value, \(c=P(m\mid history,query)\) its posterior, and \(\ell_y(h)\) the ordinary answer logit for class \(y\). Confidence-conditioned copying is

\[
\ell'_y(h,m,c)=\ell_y(h)+\alpha(c)\,\mathbb{1}[y=m],
\qquad
\alpha(c)=\operatorname{softplus}\left(w_0+w_1\log\frac{c}{1-c}\right).
\]

The two gate parameters are learned with the decoder using the standard answer cross-entropy. The initial intercept makes \(\alpha(0.6)\approx0.34\), near the global copy strength learned in the prior experiment; the slope starts at zero. The no-memory condition adds no bias. This operation changes only the interface from memory to answer logits, not BRN's internal state update.

The global-copy control exactly matches the previous method: one unconstrained trainable scalar \(\alpha\), initialized to zero and added to the retrieved-value logit. Last-write receives its own scalar. This parameterization was audited and corrected before the reported run; the incomplete preliminary attempt under a mismatched softplus global baseline produced no scores and is excluded.

## Confirmed experimental results

Ten discovery seeds `[30103, 30109, 30127, 30133, 30139, 31103, 31109, 31127, 31133, 31139]` and five disjoint confirmation seeds `[32101, 32107, 32117, 32123, 32129]` were evaluated on the same 96-event synthetic delayed-relation task. Each seed used 128 training episodes, eight epochs, 16 validation episodes, and 12 held-out episodes × 24 queries.

| Condition | Exact answer accuracy, mean ± sample SD | Decoder parameters |
|---|---:|---:|
| Direct decoder | 3.19% ± 0.90 pp | 19,264 |
| BRN, no copy path | 32.06% ± 20.83 pp | 19,264 |
| BRN + learned global copy | 49.07% ± 11.28 pp | 19,265 |
| Last-write + learned global copy | 50.02% ± 10.06 pp | 19,265 |
| BRN + confidence-conditioned copy | **59.63% ± 3.44 pp** | 19,266 |

Fresh five-seed confirmation: confidence BRN averaged 60.07%, global-copy BRN 47.22%, and last-write+copy 48.19%. Paired confidence gains were +12.85 pp over global BRN copy (positive on 4/5 seeds) and +11.88 pp over last-write copy (positive on 5/5). Both predeclared confirmation comparisons passed. Across all 15 paired seeds, confidence BRN improved over global BRN copy by +10.56 ± 9.48 pp (13/15 positive) and over last-write copy by +9.61 ± 8.78 pp (13/15 positive).

Full results, per-seed metrics, memory/runtime costs, and limitations: `docs/reports/2026-12-04_Confidence-Aware-Relational-Memory-Routing.md`.

## Interpretation and limitations

On this finite synthetic relation-recall task, confidence-conditioned routing closes the measured decoder-use gap and beats last-write+global-copy on average and on all five fresh confirmation seeds. The discovery block is less uniform (13/15 wins over last-write); therefore describe the result as a confirmed benchmark-specific advantage under the stated task, not universal superiority. It does not show improved natural-language generation, LLM perplexity, broad language-model capability, or lower total compute. It adds two parameters and still relies on directly provided structured event fields.

## Reproduction

- Runner: `scripts/run_m08_brn_confidence_copy_v01.py`
- Discovery config: `experiment_configs/m08_brn_confidence_copy_v01.json`
- Confirmation config: `experiment_configs/m08_brn_confidence_copy_v01_confirm.json`
- Aggregated JSON: `results/processed/M08-BRN-CONFIDENCE-COPY-15SEED-AGGREGATE.json`
- Graph: `results/plots/M08-BRN-CONFIDENCE-COPY-15SEED-20261204.svg`
