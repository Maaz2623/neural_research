# Queryable Provisional Relation Memory V02

## Motivation

V01 hard-gated writes until a candidate repeated. This hurt true revision adaptation. V02 attempted to preserve stable memory and make an unsupported candidate queryable immediately through a confidence-weighted mixture.

## Representation and update rule

For each key, retain a stable top-2 categorical posterior plus at most one provisional value `v*`, support counter `c`, and log odds `L` that the candidate is the current relation rather than noise. A shared event-likelihood bank estimates global revision and noise probabilities `r,n`.

For a first unsupported value, initialize `L = log(r/n)` (the destination's `1/(V-1)` factor cancels). For a repeated candidate, update:

`L ← λL + log(1-r-n) − log(n/(V-1))`.

For an observation of the stable support, update:

`L ← λL + log((r+n)/(V-1)) − log(1-r-n)`.

The candidate weight is `σ(L)`. Query returns the provisional value when its weight exceeds `(1-σ(L))` times the base posterior mass of the stable mode. Rate evidence updates on every observation. Unsupported values do not write into stable categorical memory. In this experiment `λ=0.90`.

This is a hand-derived approximation, not the exact posterior of the stream generator. It tracks one provisional candidate, so multiple simultaneously plausible values and multiple latent state histories are not represented.

## Results and decision

The stationary stable-only equivalence check passed exactly. On the full off-grid six-cell, ten-seed benchmark, V02 scored 52.23% at first shift+512 and 74.93% at the final checkpoint. At the primary checkpoint, paired difference was −14.62±1.36 pp vs collapsed memory (0/10 seeds positive), −18.96±1.16 pp vs the full exact bank, −16.66±1.25 pp vs window 512/128, and −13.59±1.36 pp vs BRN online-noise. State estimate was 3,012 B; runtime 107.25 ms/episode. It passed memory/runtime caps but failed both noise-gain and revision-protection requirements.

The provisional value was queryable, but the one-candidate odds approximation was miscalibrated and hurt accuracy across all six settings. Reject V02 as an active candidate. The next principled test is a per-key Bayesian state posterior that maintains competing relation values/histories and updates them with the generator's transition/observation likelihood, initially with known rates as an oracle diagnostic and then with estimated rates. Compare against the full exact rate-bank memory and compressed controls.

Full details: `experiments/milestone_08/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.md`; raw data `results/raw/M08-QUERYABLE-PROVISIONAL-RELATION-MEMORY-V02_20261204_182933.json`.
