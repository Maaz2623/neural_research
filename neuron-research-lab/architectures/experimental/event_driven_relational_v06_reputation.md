# EDRN V0.6 — Decaying Source Reputation

## Research hypothesis

V0.5 receives trust as a permanent external label. V0.6 ignores that label and estimates source reliability from resolved relational evidence. A source may receive a one-shot update only after accumulating enough recent positive evidence. Evidence decays toward a neutral Beta(1,1) prior, allowing old reliability to lose influence.

## State and rule

For each key, V0.6 stores a stable value, the source that last committed it, a provisional candidate, its first source, and the first event index. For each encountered source `r`, it stores positive/negative pseudo-counts `(a_r,b_r)` and the last decay time. The source score is

`p_r = a_r / (a_r + b_r)`.

Before use, pseudo-counts decay toward one:

`a_r ← 1 + (a_r − 1) exp(−ln(2) Δt / H)` and likewise for `b_r`, where `H` is the half-life in event steps.

A source can commit a single contradictory event when `a_r+b_r−2 ≥ m` and `p_r ≥ θ`; defaults are `m=3`, `θ=0.80`, `H=256`. The `trusted` event field is ignored. Otherwise, V0.6 waits for a matching candidate from a different source. Corroboration rewards both sources. An independent reaffirmation of the current stable value penalizes the pending candidate's source. A corroborated revision replacing a source's last-written value also penalizes that prior source.

## Complexity and risks

Key memory is O(K); source reputation is O(S) for S encountered source IDs. Updates are O(1) expected time. Reputation is not truth: correlated sources can reinforce a false claim, and a wrong initial stable fact can mis-score later sources. The threshold and half-life are tunable parameters and must be frozen before the confirmatory evaluation. The implementation uses supplied source IDs but does not use or infer supplied trust labels.

## Status

New, unvalidated candidate. Its first comparison is M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION; do not treat this design note as evidence of improvement.
