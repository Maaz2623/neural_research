# Collapsed Event-Likelihood Bank V01

## Purpose

Test whether online event-rate adaptation can preserve useful recovery behavior while candidate rate hypotheses share one compressed memory instead of storing one memory per hypothesis.

## State and predictive model

For each key `s`, the shared memory stores a top-2 categorical posterior: up to two value IDs and probabilities, residual probability mass, and a seen flag. The rate bank stores candidate `(r_i,n_i)` pairs, prior/current log weights, and evidence decay `rho`. It stores no per-candidate memories.

The generator has mutually exclusive repeat, revision, and observation-noise outcomes. For the shared posterior probability `p_y` on observation `y` and value count `V`:

`P(y | state,r,n) = p_y(1-r-n) + (1-p_y)(r+n)/(V-1)`.

In log space, candidate evidence is discounted relative to the initial prior:

`log w_i <- log pi_i + rho(log w_i - log pi_i) + log P(y | state,r_i,n_i)`.

After normalization, compute `r_bar=sum_i w_i*r_i`, `n_bar=sum_i w_i*n_i`, set the shared memory's rates to these averages, and update its top-2 state once.

## Complexity and limitation

Estimated state scales as `O(S*K_top + H)` with `S` keys, `K_top=2`, and `H` rate hypotheses, rather than `O(S*V*H)` posterior values for the full candidate bank. Candidate likelihoods nevertheless share one changing latent posterior. They do not preserve rate-specific memory histories, so the weighted-average update is approximate after candidate models diverge. Also, fewer stored values do not guarantee faster execution; Python and NumPy overhead must be measured.

## Evidence

Implementation: `collapsed_event_likelihood_bank_v01.py`. The compact likelihood matched explicit latent-state enumeration within `2.78e-17` absolute error in the validation case. In M08 off-grid repeated-shift evaluation, primary decay `.995` used estimated 2,386 B and averaged 68.13% at the first-shift+512 checkpoint, versus 69.74% for rolling-window refitting and 71.61% for the full bank. The composite criterion failed. See `experiments/milestone_03/M08-COLLAPSED-LIKELIHOOD-BANK-V01_20261204.md` and its raw JSON for seeds, schedule, per-condition scores, and timing.
