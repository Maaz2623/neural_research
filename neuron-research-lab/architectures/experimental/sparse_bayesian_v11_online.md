# Adaptive Sparse Bayesian Relational Neuron v0.11

## Hypothesis

The top-two sparse posterior can retain the accuracy of score-gradient Bayesian memory while reducing its state and per-event update cost. A scalar score-gradient can adapt the shared observation-noise rate without restoring a per-value belief vector.

## Representation and update

Per fixed relation slot, the model stores two explicit values, two probabilities, and a uniform residual mass for all untracked values. On each observation, it estimates the observation likelihood from the probability assigned to the observed value, applies a bounded score-gradient update to a shared noise-rate estimate, and updates the sparse posterior. Revision probability is supplied; noise is estimated online. State and per-event work are O(K), K=2, per slot, independent of the value count.

This is an approximate posterior: all values outside the top two share probability uniformly. The exact BRN v0.8 score update is otherwise used as the global rate estimator. See implementation `AdaptiveSparseBayesianRelationalNeuronV11` in `event_driven_relational_v02.py`.

For an observation of value `y`, let `q_y` be its current approximate probability, `r` the known revision probability, `n` the estimated noise probability, and `V` the number of possible values. The predictive likelihood used for rate adaptation is

`L = q_y(1-r-n) + (1-q_y)(r+n)/(V-1)`.

The bounded score update is

`n <- clip(n + η · clip((-q_y + (1-q_y)/(V-1))/L, -3, 3), 0.001, 1-r-0.001)`.

Using the pre-update `n`, the observed-value posterior before normalization is

`q'_y = q_y(1-r-n) + (1-q_y)r/(V-1)`,

and each other tracked value receives `q'_j = q_j n/(V-1)`. For untracked values, the total probability is updated as a shared residual bucket under the uniformity assumption; all retained masses are normalized. At most three candidates (the old two and the observed value) are ranked, so event update and query are O(K) with K=2, independent of V.

## V0.11 fresh-seed scale confirmation

V20 used five new seeds, 64 episodes per seed, 144 relation slots and 32 possible values, with 720 updates and a noise shift from 0.05 to 0.50. Sparse BRN reached 0.55827 ± 0.00595; full score-gradient BRN reached 0.55846 ± 0.00603; last-write reached 0.53398 ± 0.00465. Paired sparse-minus-score accuracy was -0.000195 ± 0.001661; paired sparse-minus-last-write was +0.024284 ± 0.002747 over five seeds.

Sparse BRN used 2,370 B estimated model state and 0.004277 s/episode. Score-gradient BRN used 18,785 B and 0.015114 s/episode; last-write used 17,936 B and 0.000383 s/episode. Sparse BRN therefore matched score-gradient accuracy within the observed seed variation, with about 87% less estimated state and 72% less processing time. It was still about 11× slower than last-write, while improving accuracy by about 2.43 percentage points. The result is a strong accuracy-memory-compute tradeoff against the full Bayesian learner, plus an accuracy/memory improvement over last-write that costs processing time.

## Decision

Promote v0.11 as the current Pareto candidate for adaptive relational memory. V20 and V21 provide fresh-seed evidence under two schedules; V21 shows a consistent but small accuracy deficit to full score-gradient BRN while retaining a major state and compute reduction. V22 added corrupted update keys at 64 values; next compare with trained recurrent baselines on the same episodes and test noisy initial/query keys. Do not infer language-model capability from this synthetic memory benchmark.

## V0.11 altered-rate evaluation

V21 used another five fresh seeds and changed the relation revision rate to 0.25 and the noise schedule to 0.20→0.45. Sparse-online reached 0.62873 ± 0.00567, compared with full score-gradient BRN at 0.63368 ± 0.00560 and last-write at 0.57237 ± 0.00615. Paired sparse-minus-full was -0.004948 ± 0.001403; sparse-minus-last-write was +0.056359 ± 0.005200.

State and processing were 2,370 B and 0.003707 s/episode for sparse-online; 18,785 B and 0.012975 s for full score-gradient; 17,936 B and 0.000381 s for last-write. The sparse model preserves an 87% state reduction and about 71% lower processing time versus full Bayesian, and it improves accuracy over last-write by 5.64 percentage points. It falls about 0.49 points short of full score-gradient in this altered schedule, with the paired gap in the same direction across all five seeds. The efficiency tradeoff generalizes; exact accuracy parity with full BRN does not.


## V0.11 corrupted update-key evaluation

V22 used 64 values, 144 slots, five fresh seeds, revision 0.25, noise shift 0.15→0.40, and independent 5% corruption probability for each update key field. Initial bindings and final query keys were clean. Sparse-online reached 0.58416 ± 0.00189, full score-gradient 0.59128 ± 0.00255, and last-write 0.51372 ± 0.00527. Paired sparse-minus-last-write was +0.070443 ± 0.004857; sparse-minus-full was -0.007118 ± 0.001250. The gain over last-write persisted, but this does not show robust retrieval from noisy initial or query keys. RNN/GRU/LSTM were not evaluated in V22.
