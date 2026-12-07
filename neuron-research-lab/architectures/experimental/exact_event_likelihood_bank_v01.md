# Exact Event-Likelihood Bank V0.1

## Purpose

A rate-adaptive relational memory that retains a separate exact categorical posterior for each candidate revision/noise pair. Candidate models score every observation under the exclusive-event generator. Discounted Bayesian evidence shifts weight toward rates that better explain the recent stream. The bank also averages candidate memories at query time.

## Event model

For each relation slot, latent value z and observed value y, mutually exclusive outcomes are: clean repetition with probability c=1-r-n; latent revision to each different value with probability a=r/(V-1); and corruption to each different observed value with probability b=n/(V-1). Here r is revision probability, n is noise probability, and c+a(V-1)+b(V-1)=1.

Given the previous categorical belief p(z), the unnormalized posterior after observing y is

- w_y = p(y)c + (1-p(y))a
- w_z = p(z)b for z≠y
- p′(z)=w_z / Σ_j w_j

The predictive likelihood of the event is L(y)=w_y+(1-p(y))b. This is the exact Bayesian filter for this generator; a deterministic validation matched the dense reference posterior within 2×10⁻⁶ over the tested sequence.

## Rate bank and adaptation

For candidates θ_k=(r_k,n_k), each slot stores p_k(z). A calibration-derived Gaussian-shaped prior π_k centers candidate weight near the separately estimated pre-shift rates. Per-observation evidence is discounted with factor ρ:

log w̃_k,t = log π_k + ρ(log w_k,t−1 − log π_k) + log L_k(y_t)

w_k,t = softmax(log w̃_k,t)

The displayed rate estimate is the weight-averaged candidate rate. A query pools the latent beliefs: argmax_z Σ_k w_k,t p_k(z). No explicit change alarm is needed; candidate weight shifts continuously as recent predictive evidence accumulates.

## Cost

With K rate candidates, S slots, and V values, persistent belief storage is O(KSV), and each observation updates O(KV) values for its slot. This implementation uses float32 belief tables and float64 candidate weights. It has no trainable parameters and uses no backpropagation. The tested bank had 27 candidates, 64 slots, and 16 values; estimated state was 111,577 B.

## Expected advantages

- Uses the actual event sequence predictive likelihood instead of treating overlapping lag-equality statistics as independent.
- Preserves rate-specific latent-state beliefs rather than changing one compressed posterior's rates in place.
- Supports continuous changes in rate belief through evidence discounting.

## Weaknesses and limitations

- Memory grows linearly with candidate count, slots, and value count; this implementation uses about 90× the state of the top-2 filter.
- Candidate-grid coverage matters; rates outside the grid cannot be represented.
- The forgetting factor controls a responsiveness/noise tradeoff and must be set without evaluation leakage.
- The full filter bank costs more compute than a single top-2 state and is only evaluated on synthetic associative memory.
- The model is exact per candidate for the specified exclusive generator, not a language model or general-purpose neuron.

## Reproduction

Implementation: `architectures/experimental/exact_event_likelihood_bank_v01.py`. Controlled evaluation: `scripts/run_m08_exact_likelihood_adaptation_v01.py`; config and raw results are in `experiment_configs/` and `results/raw/`.
