# Sparse Bayesian Relational Neuron v0.10

## Hypothesis

Most relation slots may have only a few plausible values at once. Keeping the two largest categorical probabilities and combining all remaining probability into a uniform residual bucket may preserve decisions while reducing Bayesian state and update cost.

## Representation and update

Each fixed relation slot stores two value IDs, their probabilities, and the total probability assigned to all other values. The residual is treated as uniform across untracked values. For an observation, the same categorical Bayes update used by BRN v0.6 is applied to the observed value, the tracked alternatives, and the residual bucket; the two largest resulting values remain explicit. Query selects the largest explicit probability or a representative residual value.

The representation uses O(K) state and update work per slot with K=2, independent of the vocabulary size, plus O(number of slots) preallocated memory. It assumes a uniform residual and fixed known relation slots. This candidate receives a fixed noise prior, not an online noise-rate estimate.

## V0.10 experiment

V18 compares the sparse model with the full categorical known-mean Bayesian model, online score-gradient and ensemble BRNs, AEM v0.9, packed EDRN, and last-write on the same five fixed seeds × 128 episodes, 720 updates, and 0.05→0.50 noise shift.

Sparse BRN scored 0.50421 ± 0.00818, equal to the full known-mean BRN and last-write to the displayed precision. It used 858 B estimated state versus 1,949 B for full BRN and 4,480 B for last-write. Processing took 0.002634 s/episode versus 0.007244 s for full BRN and 0.000299 s for last-write. Thus sparse BRN cut estimated BRN state by 56% and processing time by 64%, while remaining about 8.8× slower than last-write. It did not improve accuracy. It does not adapt its fixed mean noise prior to the shift.

State figures estimate the model arrays/container contents, not total process RSS. The five seeds are paired with the established V16 stream seeds, not an independent fresh-seed reproduction.

## Decision

Keep v0.10 as a promising compression/compute tradeoff relative to full Bayesian BRN, but not as an overall winner. Next test with fresh seeds and more values/slots to see whether its savings scale and whether decisions remain close to full Bayesian. Then add online rate adaptation only if the compact fixed-prior version retains its gains.
