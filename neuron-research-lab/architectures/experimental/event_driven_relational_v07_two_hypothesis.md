# EDRN V0.7 — two-hypothesis posterior readout

## Motivation

V0.4's support threshold 2 rejects isolated false writes, but it also rejects a genuine one-observation revision. With no reliability cue, a true single revision and one-off noise are observationally ambiguous. V0.7 retains the stable value and one provisional alternative, then returns a probability distribution over those two hypotheses until evidence crosses a commit threshold.

## State and update

For each relation key, store stable value `m`, candidate value `z`, candidate support `c`, and first-candidate timestamp `t₀`. An uninitialized key stores its first value. A stable-value observation clears the candidate. A conflicting value starts or increments candidate support. Evidence expires when `t - t₀ > W`.

While a candidate is pending, V0.7 computes:

`O(c) = (π_revision / π_false) × (p_repeat / p_false_repeat)^(c−1)`

`q(c) = O(c) / (1 + O(c))`

It emits `P(m)=1−q(c)` and `P(z)=q(c)`. At `q(c) ≥ θ`, the candidate becomes stable. These parameters are global assumptions, not learned probabilities; the experiment will test sensitivity to their match with the stream.

## Complexity

- Persistent state: `O(number of keys)` with one stable and one candidate value per key.
- Update and query: `O(1)`; producing dense output costs `O(number of values)`.
- No trainable parameters and no backpropagation.
- It intentionally approximates the full categorical posterior in BRN V0.6 using only a two-value support state.

## Expected behavior and risks

The two-hypothesis distribution should express uncertainty after one conflict, where hard commit/reject loses information. Repeated matching evidence should increase candidate probability and commit. The model can be miscalibrated if revision/noise rates or repeat likelihoods change, if a different false value recurs across episodes, or if multiple candidate values compete. It does not infer reliability from raw events.

## Evaluation

Compare accuracy, Brier score, negative log likelihood, and expected calibration error against V0.4, last-write, and full BRN V0.6 under one-, two-, and four-confirmation shifts and a short evidence window. Report persistent state and update cost. Synthetic direct-key evaluation is a diagnostic, not language evidence.
