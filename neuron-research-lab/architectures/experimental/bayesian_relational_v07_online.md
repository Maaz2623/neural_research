# Bayesian relational neuron v0.7 — online noise model averaging

## Representation and update

Maintain one packed categorical belief table per candidate noise rate, plus global log weights over rate hypotheses. The revision probability is configured; the noise rate is hidden and inferred from each observation's predictive likelihood. Posterior model weights can be discounted toward uniform by a forgetting factor. Queries average the per-rate value beliefs under the current model weights and return the maximum-posterior value.

The prototype uses six candidate noise rates and a float32 belief tensor. It assumes a fixed revision rate, a known finite relation-slot universe, and a candidate noise grid that includes values near the true rate. It does not infer the revision rate.

## Measured behavior

- V12 (108 updates, low→high noise): online final estimate was 0.359 vs high-phase truth 0.50; accuracy 0.5984 vs last-write 0.6012. Sparse slot observations did not provide enough evidence.
- V13 validation (720 updates): forgetting 0.02 selected; final estimated noise 0.486, accuracy 0.5071, vs last-write 0.5004. The adaptive implementation required about 0.026 s/episode before its per-event prediction optimization.
- V14 fresh confirmation (720 updates, five seeds): estimated final noise 0.4812±0.0037; accuracy 0.5066±0.0038 vs last-write 0.5017±0.0049. Paired difference was +0.0049±0.0037 across five seeds; this is not a decisive accuracy improvement. It used 11,037 B and 0.02795 s/episode vs last-write's 4,480 B and 0.000280 s/episode.

The rate estimate adapts, but the current mixture is too costly and has not shown a reliable recall gain. A cheaper online estimator or fewer hypotheses is needed before retaining this design.
