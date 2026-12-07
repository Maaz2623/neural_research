# Bayesian relational neuron v0.8 — score-gradient rate adaptation

## Representation

Store one packed float32 categorical belief vector per relation slot, plus one global noise-rate scalar. The revision probability is configured. For each observation, update the belief using the current rate estimate, then update the noise estimate using the score of the observation likelihood with respect to noise probability. This replaces v0.7's six parallel hypothesis filters with a single state per relation.

## Complexity

Belief update is O(V) per observation for V possible values; memory is O(SV) for S slots. Rate adaptation adds O(1). The implementation assumes a fixed known relation-slot universe and supplied revision rate. It uses exact event-likelihood gradients, not per-event labels.

## Results

V15 validation selected step size 0.002 on streams with 720 updates and noise shifting 0.05→0.50. Accuracy was 0.5075 across validation episodes, effectively tied with last-write's 0.5078 on those same episodes. Final noise estimate was 0.479 and state estimate 1,973 B vs last-write's 4,480 B. Processing was 0.0125 s/episode vs last-write's 0.00022 s.

V16 fresh-seed confirmation (five seeds, 128 episodes each): score-gradient v0.8 reached 0.5056±0.0053, estimated final noise 0.4820±0.0017, 1,973 B state, and 0.01191 s/episode. Last-write was 0.5042±0.0082 and 4,480 B at 0.000427 s/episode. Paired accuracy gain was +0.00139±0.00351: not a decisive improvement. The six-model v0.7 ensemble scored 0.5069±0.0056 and estimated noise 0.4855±0.0023, but used 11,037 B and 0.02872 s/episode. V0.8 cuts that ensemble's state by about 82% and time by about 59%, with near-matching results.

V0.8 is a better resource trade-off than the ensemble but has not shown a reliable accuracy win and remains far slower than last-write. See V15/V16 reports and raw records; V16 includes the comparison graph.
