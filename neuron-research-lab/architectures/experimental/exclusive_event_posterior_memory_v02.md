# Exclusive Event-Posterior Memory V0.2

## Generator semantics

Each key observation is exactly one of:

1. Revision, probability r: latent value changes uniformly to one of V−1 alternatives; observed symbol is the new latent value.
2. Corruption, probability n: latent value stays fixed; observed symbol is uniformly one of V−1 alternatives.
3. Clean repetition, probability 1−r−n: latent value stays fixed and is observed.

Revision and corruption are mutually exclusive. This matches the M08 synthetic generator.

## Dense exact filter

Let p(u) be the posterior over the prior latent value and y the new observation. The unnormalized posterior mass for the current latent value z is:

- z=y: p(y)(1−r−n) + (1−p(y))r/(V−1)
- z≠y: p(z)n/(V−1)

Normalize these masses to sum to one. The first observation conditions a uniform latent prior; its posterior assigns 1−n to the observed value and n/(V−1) to each alternative.

The dense implementation stores O(KV) probabilities for K keys and costs O(V) per update.

## Compressed top-K filter

Store the K largest categorical probabilities and one uniform residual-mass bucket for other values. For z=y, use the same joint-event likelihood above. For retained z≠y, multiply p(z) by n/(V−1). All omitted alternatives remain tied under the residual assumption. Renormalize top-K entries and residual mass.

State is O(K) per key. The current update uses O(K) candidate construction and sorting; query may scan values if residual mass is the MAP choice.

## Unlabeled rate calibration

For each key, collect its observations and estimate equality rates at consecutive-key-observation lags 1 and 2. Under the exclusive event model, the theoretical lag match probabilities can be computed from the edge-emission matrix A_y and latent transition matrix T:

q_d = V · πᵀ A_y T^(d−1) A_y 1, with uniform stationary π.

The calibration script uses a closed-form expression for d=1,2, checked against explicit matrix multiplication, and grid-searches r,n to fit the observed q1,q2. Calibration streams are separate from evaluation streams and do not expose latent labels.

## Measured result

Across four combinations of uniform/Zipf α=1.1 access and slow/balanced revision, maximum absolute calibration-rate error was 0.020. Estimated-rate compressed top-2 stayed within 0.063 pp of oracle-rate top-2, used 1,234 B, and met the configured runtime limit versus sparse BRN. Details: experiments/milestone_03/M08-UNKNOWN-RATE-TOP2-V02-JOINT_20261204.md.

## Scope and limitations

Assumes stationary, symmetric revision/corruption rates and uniform alternative values. Calibration needs enough repeated observations per key to estimate two lag moments. It has not been tested with rate changes after calibration, natural-language data, or learned neural sequence baselines.
