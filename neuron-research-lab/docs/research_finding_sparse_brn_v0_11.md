# Research Finding — Sparse Bayesian Relational Neuron v0.11

**Finding ID:** RF-M03-01  
**Date:** 2026-12-03  
**Status:** Promising relational-memory result; broader generality not established.

## What we discovered

For the tested relational-memory task, a model did not need to store a full probability for every possible value at every relation. A compact state containing the two most likely values, their probabilities, and a probability bucket for everything else preserved most of the full Bayesian model's performance. A single shared online noise estimate retained the adaptive accuracy benefit.

The resulting BRN v0.11 beat simple last-write memory in accuracy on two larger settings and used about 87% less estimated state than the full score-gradient Bayesian model. It also processed episodes about 71–72% faster than full score-gradient BRN. The speed comparison with last-write went the other way: sparse BRN was about 9.7–11.2 times slower.

This is a concrete accuracy/memory/compute tradeoff for synthetic relational memory. It is not evidence that v0.11 is a better general-purpose neuron or language model.

## Representation

For each known relation key `s = (context, subject, relation)`, retain:

- `a, b`: the IDs of at most two explicit candidate values;
- `p_a, p_b`: their probabilities;
- `R`: total probability assigned to all untracked values, treated as uniform;
- `n`: one shared estimated probability of transient observation noise.

If `T` is the set of retained IDs, the approximate per-value probability is

`q(v) = p_a` if `v=a`; `p_b` if `v=b`; otherwise `R / (V - |T|)`.

The relation key set is fixed and preallocated. A first observation initializes its slot to a one-hot belief. At query time, return the largest of `p_a`, `p_b`, and the per-value residual probability. Ties among residual values use the lowest available value ID.

## Update equations

Let:

- `V` be the number of possible values;
- `r` be the supplied probability of a true relation revision;
- `n` be the current online estimate of transient noise;
- `y` be the newly observed value;
- `q_y = q(y)` be its current approximate probability;
- `η` be the score update step size.

The model's predictive likelihood for the observation is

`L = q_y (1 - r - n) + (1 - q_y)(r + n)/(V - 1)`.

The score of the log likelihood with respect to `n` is

`g = [-q_y + (1 - q_y)/(V - 1)] / L`.

The online noise update is

`n_new = clip(n + η · clip(g, -3, 3), 0.001, 1 - r - 0.001)`.

The belief update uses the **old** `n` and `p_repeat = 1 - r - n`. Before normalization, the observation value receives

`w_y = q_y p_repeat + (1 - q_y) r/(V - 1)`.

Every other individual value receives

`w_v = q(v) n/(V - 1)` for `v ≠ y`.

The sparse approximation computes weights only for `T ∪ {y}`. The remaining old residual categories are scaled together; if `y` was untracked, its old residual share is removed before that scaling. The highest two candidate weights are retained explicitly. Any unretained candidate weight is added to the residual. All retained and residual mass is divided by the common normalizer `Z = Σ_v w_v`, after which untracked values again share the residual uniformly. The estimate `n_new` is then stored for the next event.

The observed-value probability used in `L` is an approximation when `y` is untracked, because its identity-specific history has been compressed into the uniform bucket. This is the central approximation made by v0.10/v0.11.

## Update recipe

For each event:

1. Map the relation key to its preallocated slot.
2. If it is a query, return the maximum-probability value.
3. If the slot has no value yet, initialize it to the observed value with probability one.
4. Recover `q_y` from a retained entry or from the uniform residual.
5. Compute `L`, `g`, and `n_new` using the equations above.
6. Update the observed value and the at-most-two retained alternatives using the old noise estimate.
7. Select the two largest candidates; aggregate every other weight into `R`; normalize.
8. Store `n_new` and continue.

With `K=2`, update and query operations examine at most three value candidates, so work is O(K) per event and independent of `V`. Storage is O(KS) for `S` preallocated relation slots, compared with O(VS) for the full categorical posterior. The Python implementation is not yet fast enough to beat dictionary overwrite: measured latency, not asymptotic complexity, remains decisive.

## Measured evidence

All figures below are mean ± sample SD across five seeds. State is estimated model state, not process RSS. Processing is Python CPU time per episode. Each memory model has zero trainable parameters.

| Setting | BRN v0.11 | Full score-gradient BRN | Last-write |
|---|---:|---:|---:|
| V20: `r=.35`, noise `.05→.50` | `55.83% ± .59%`; `2,370 B`; `0.004277 s` | `55.85% ± .60%`; `18,785 B`; `0.015114 s` | `53.40% ± .46%`; `17,936 B`; `0.000383 s` |
| V21: `r=.25`, noise `.20→.45` | `62.87% ± .57%`; `2,370 B`; `0.003707 s` | `63.37% ± .56%`; `18,785 B`; `0.012975 s` | `57.24% ± .62%`; `17,936 B`; `0.000381 s` |

Paired seed differences:

- V20: v0.11 minus full score-gradient BRN `-0.000195 ± 0.001661`; v0.11 minus last-write `+0.024284 ± 0.002747`.
- V21: v0.11 minus full score-gradient BRN `-0.004948 ± 0.001403`; v0.11 minus last-write `+0.056359 ± 0.005200`.

The gain over last-write repeated across two schedules. Matching full Bayesian accuracy did not: V20 was nearly tied, while V21 was consistently about half a percentage point lower. Full score-gradient BRN remains the accuracy leader on V21; last-write remains the speed leader.

## Reproduction

From `neuron-research-lab/` on the configured CPU Python environment:

```powershell
.\.venv\Scripts\python.exe scripts\run_score_rate_confirm.py --config experiment_configs\m03_sparse_adaptive_v20.json
.\.venv\Scripts\python.exe scripts\run_score_rate_confirm.py --config experiment_configs\m03_sparse_shift_generalization_v21.json
.\.venv\Scripts\python.exe scripts\update_relational_pareto.py
```

The two experiment configurations, reports, raw results and SVG graphs are preserved. See [V20 report](../experiments/milestone_03/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.md) and [V21 report](../experiments/milestone_03/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.md).

## Failed hypotheses and next work

- A two-vote event rule (AEM v0.9) failed on single-observation revisions; its accuracy did not beat last-write.
- The fixed-rate sparse posterior (v0.10) reduced state but did not gain accuracy on the shifted-noise task. Online rate adaptation was needed for the observed gain.
- O(K) mathematical work did not translate into last-write-level wall-clock latency in Python.
- Current evidence does not compare v0.11 to RNN/GRU/LSTM on this same task, does not test unknown/open-world keys or noisy initial/query keys, and does not test language modeling.

Next, evaluate a separately generated relational task with more than 32 values and noisy keys; compare against full Bayesian and last-write, and include recurrent baselines only with an identical stream interface and fair training budget.

## Relation to prior work

Sparse posterior restriction and online approximate Bayesian filtering are established ideas. For context, see Shelton et al.'s [GP-select](https://arxiv.org/abs/1412.3411), Fang et al.'s [Streaming Bayesian Deep Tensor Factorization](https://proceedings.mlr.press/v139/fang21d.html), and Chen et al.'s [Differentiable Filtering for Learning Hidden Markov Models](https://proceedings.mlr.press/v331/chen26c.html). V0.11 is an experimental combination of a top-two/uniform-residual categorical state and a shared score-gradient noise estimate; its novelty is not established.

## V22 update-key corruption stress test

V22 used 64 values and 144 slots, with 5% independent corruption probability for each of the three key fields on update observations. Initial relation bindings and final queries used clean keys. Across 230,400 update observations, 34,570 of 691,200 key fields were corrupted (5.001%); 32,894 updates (14.28%) had at least one corrupted field.

Sparse-online BRN reached 0.58416 ± 0.00189 accuracy, compared with full score-gradient BRN at 0.59128 ± 0.00255, the six-rate ensemble at 0.59412 ± 0.00310, fixed-mean Bayesian at 0.58236 ± 0.00309, and last-write at 0.51372 ± 0.00527. Paired sparse-online minus last-write was +0.070443 ± 0.004857; sparse-online minus full score-gradient was -0.007118 ± 0.001250. Sparse-online used 2,370 B / 0.003765 s per episode, full score-gradient used 37,217 B / 0.013948 s, and last-write used 17,936 B / 0.000356 s.

This shows that adaptive Bayesian content state can resist some misaddressed update observations in this setup, while remaining lower-memory and lower-compute than full score-gradient BRN. It does not test noisy initial bindings or noisy query keys, and per-event cost remains much higher than overwrite memory. RNN/GRU/LSTM were not included in V22; they are the next direct baselines.
