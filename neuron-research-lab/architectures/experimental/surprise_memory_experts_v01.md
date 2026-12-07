# Surprise Memory Experts V01

## Idea

Use separate compressed relational-state histories only after a calibrated predictive change signal. This addresses the collapsed-bank limitation where distinct rate hypotheses shared one latent posterior. Each expert holds one top-2 categorical memory and a discounted event-rate posterior over the configured candidate grid.

## Event score and rate adaptation

For expert `j`, key posterior mass `p_y`, candidate revision/noise pair `(r_i,n_i)`, and `V` possible values:

`P(y | j,i) = p_y(1-r_i-n_i) + (1-p_y)(r_i+n_i)/(V-1)`.

The event probability for expert selection is the candidate-weighted likelihood. Candidate log evidence is discounted from its prior:

`log w_i <- log pi_i + rho_j(log w_i-log pi_i) + log P(y | j,i)`.

Each event updates every expert's discounted model score using its predictive likelihood, but only the selected expert updates its categorical memory. This makes the update selective while retaining alternative memories for retrieval. Ties and mixtures are resolved by a tempered predictive-evidence weighted sum of each expert's top-2 posterior and uniform residual.

## Change detector and branching

Separate stationary calibration episodes are run through the one-expert predictor. Their negative log predictive probabilities are aggregated into adjacent non-overlapping blocks of 128 events. The trigger threshold per condition is the configured 95th percentile of stationary block-to-block loss increases. At evaluation, the same block jump is monitored. On a trigger, a new expert clones the selected expert's memory, starts a rate bank centered on its current estimated rates, and uses a faster configured evidence-decay value. The branch receives a 256-event minimum dwell; its prior model odds receive the configured branch penalty. At the capacity limit, the lowest-evidence non-source expert is evicted.

## Cost

For `E` experts, state is approximately `O(E*S*K_top + E*H)`, where `S` is keys, `K_top=2`, and `H=46` candidate rate pairs in this study. Only one memory performs a relational update per event, but all experts compute event likelihoods. Therefore routing cost grows with expert count even when memory transitions are selective. State figures use the project's object-inclusive state estimator, not measured process peak RSS.

## Evidence and known weakness

The one-expert implementation matched the collapsed bank's rate estimates and predictions over 256 events (maximum error 0). In the fresh-seed M08 repeated-shift run, two experts detected branches with low pre-shift false-trigger count (0.083 mean pre-first-shift branches per episode), used 4,944 B, and averaged 66.35% at first-shift+512. This was below the collapsed control at 66.68%, window refitting at 68.88%, and full exact bank at 71.02%; runtime was 267.05 ms/episode. The tested global expert branches did not justify their extra compute. The full report/raw results contain per-condition trigger, accuracy, and runtime results.
