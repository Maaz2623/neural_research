# M03-ONLINE-RELIABILITY-TRANSFER-V01 — adaptive baseline transfer

- **Question:** Do prior online-noise estimators and adaptive event memory transfer to the corrected V0.7 stream?
- **Design:** Five fresh seeds; corrected initial map; low/base/high revision rates, independent noise and recurring noise. Reuse exact V02 scenario generator; same events for all methods. Late metrics average tasks 4–6 within seed, then mean ± sample SD across seeds.
- **Methods:** Last-write; hard EDRN V0.4; fixed-base BRN V0.6; rate-oracle BRN V0.6; online-noise grid BRN V0.7; score-gradient BRN V0.8; AEM V0.9; fixed-prior and rate-oracle EDRN V0.7.
- **Oracle inputs:** Adaptive Bayesian models receive the true revision hazard because their documented interface requires it; they estimate noise online. Rate-matched controls receive both generating rates. No method receives scenario IDs during event updates. There is no revision-rate-adaptive model in this comparison.
- **Metrics:** Accuracy, multiclass Brier, NLL, ECE, model-state estimate, total update+query time, and final estimated noise where exposed. Hard predictors use one-hot forecasts, so their NLL is infinite-limit clipped at 1e-12 on errors.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Late-stage results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | ECE ↓ | State bytes |
|---|---|---:|---:|---:|---:|---:|
| low_revision_independent_noise | last_write | 0.698 ± 0.013 | 0.604 ± 0.026 | 8.35 ± 0.35 | 0.302 ± 0.013 | 4112 |
| low_revision_independent_noise | edrn_v04_hard | 0.667 ± 0.040 | 0.667 ± 0.081 | 9.21 ± 1.11 | 0.333 ± 0.040 | 530 |
| low_revision_independent_noise | brn_v06_fixed_base | 0.698 ± 0.013 | 0.347 ± 0.011 | 0.50 ± 0.03 | 0.105 ± 0.017 | 1753 |
| low_revision_independent_noise | brn_v06_rate_oracle | 0.698 ± 0.013 | 0.315 ± 0.018 | 0.46 ± 0.03 | 0.026 ± 0.011 | 1753 |
| low_revision_independent_noise | brn_v07_online_noise_grid | 0.665 ± 0.039 | 0.474 ± 0.053 | 0.68 ± 0.07 | 0.228 ± 0.036 | 11449 |
| low_revision_independent_noise | brn_v08_score_noise | 0.665 ± 0.039 | 0.400 ± 0.043 | 0.56 ± 0.05 | 0.169 ± 0.035 | 1777 |
| low_revision_independent_noise | aem_v09 | 0.696 ± 0.014 | 0.608 ± 0.027 | 8.40 ± 0.38 | 0.304 ± 0.014 | 523 |
| low_revision_independent_noise | edrn_v07_fixed | 0.698 ± 0.013 | 0.408 ± 0.023 | 1.61 ± 0.87 | 0.165 ± 0.015 | 626 |
| low_revision_independent_noise | edrn_v07_rate_oracle | 0.698 ± 0.013 | 0.338 ± 0.033 | 1.53 ± 0.89 | 0.025 ± 0.010 | 626 |
| base_revision_independent_noise | last_write | 0.873 ± 0.026 | 0.254 ± 0.052 | 3.51 ± 0.72 | 0.127 ± 0.026 | 4112 |
| base_revision_independent_noise | edrn_v04_hard | 0.344 ± 0.023 | 1.312 ± 0.047 | 18.13 ± 0.64 | 0.656 ± 0.023 | 530 |
| base_revision_independent_noise | brn_v06_fixed_base | 0.873 ± 0.026 | 0.253 ± 0.027 | 0.44 ± 0.03 | 0.117 ± 0.017 | 1753 |
| base_revision_independent_noise | brn_v06_rate_oracle | 0.873 ± 0.026 | 0.224 ± 0.031 | 0.40 ± 0.04 | 0.042 ± 0.019 | 1753 |
| base_revision_independent_noise | brn_v07_online_noise_grid | 0.360 ± 0.033 | 0.573 ± 0.033 | 0.82 ± 0.03 | 0.327 ± 0.023 | 11449 |
| base_revision_independent_noise | brn_v08_score_noise | 0.600 ± 0.054 | 0.422 ± 0.025 | 0.64 ± 0.03 | 0.279 ± 0.017 | 1777 |
| base_revision_independent_noise | aem_v09 | 0.698 ± 0.203 | 0.604 ± 0.407 | 8.35 ± 5.62 | 0.302 ± 0.203 | 523 |
| base_revision_independent_noise | edrn_v07_fixed | 0.873 ± 0.026 | 0.237 ± 0.035 | 1.60 ± 0.46 | 0.043 ± 0.017 | 626 |
| base_revision_independent_noise | edrn_v07_rate_oracle | 0.873 ± 0.026 | 0.237 ± 0.035 | 1.60 ± 0.46 | 0.043 ± 0.017 | 626 |
| high_revision_independent_noise | last_write | 0.879 ± 0.016 | 0.242 ± 0.032 | 3.34 ± 0.44 | 0.121 ± 0.016 | 4112 |
| high_revision_independent_noise | edrn_v04_hard | 0.196 ± 0.051 | 1.608 ± 0.102 | 22.22 ± 1.42 | 0.804 ± 0.051 | 530 |
| high_revision_independent_noise | brn_v06_fixed_base | 0.879 ± 0.016 | 0.262 ± 0.022 | 0.47 ± 0.03 | 0.167 ± 0.012 | 1753 |
| high_revision_independent_noise | brn_v06_rate_oracle | 0.879 ± 0.016 | 0.211 ± 0.024 | 0.39 ± 0.04 | 0.011 ± 0.009 | 1753 |
| high_revision_independent_noise | brn_v07_online_noise_grid | 0.662 ± 0.046 | 0.491 ± 0.028 | 0.78 ± 0.03 | 0.359 ± 0.038 | 11449 |
| high_revision_independent_noise | brn_v08_score_noise | 0.863 ± 0.025 | 0.358 ± 0.024 | 0.61 ± 0.03 | 0.269 ± 0.011 | 1777 |
| high_revision_independent_noise | aem_v09 | 0.244 ± 0.109 | 1.512 ± 0.218 | 20.90 ± 3.01 | 0.756 ± 0.109 | 523 |
| high_revision_independent_noise | edrn_v07_fixed | 0.879 ± 0.016 | 0.253 ± 0.018 | 2.11 ± 0.39 | 0.081 ± 0.008 | 626 |
| high_revision_independent_noise | edrn_v07_rate_oracle | 0.879 ± 0.016 | 0.226 ± 0.022 | 2.06 ± 0.38 | 0.011 ± 0.009 | 626 |
| base_revision_recurring_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 0.094 ± 0.000 | 4112 |
| base_revision_recurring_noise | edrn_v04_hard | 0.242 ± 0.028 | 1.517 ± 0.056 | 20.95 ± 0.77 | 0.758 ± 0.028 | 530 |
| base_revision_recurring_noise | brn_v06_fixed_base | 0.906 ± 0.000 | 0.322 ± 0.006 | 1.56 ± 0.01 | 0.312 ± 0.005 | 1753 |
| base_revision_recurring_noise | brn_v06_rate_oracle | 0.906 ± 0.000 | 0.253 ± 0.003 | 1.58 ± 0.01 | 0.245 ± 0.004 | 1753 |
| base_revision_recurring_noise | brn_v07_online_noise_grid | 0.283 ± 0.040 | 0.694 ± 0.019 | 1.11 ± 0.02 | 0.477 ± 0.014 | 11449 |
| base_revision_recurring_noise | brn_v08_score_noise | 0.496 ± 0.064 | 0.550 ± 0.014 | 1.29 ± 0.01 | 0.438 ± 0.009 | 1777 |
| base_revision_recurring_noise | aem_v09 | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 0.094 ± 0.000 | 523 |
| base_revision_recurring_noise | edrn_v07_fixed | 0.906 ± 0.000 | 0.258 ± 0.003 | 2.76 ± 0.01 | 0.247 ± 0.006 | 626 |
| base_revision_recurring_noise | edrn_v07_rate_oracle | 0.906 ± 0.000 | 0.258 ± 0.003 | 2.76 ± 0.01 | 0.247 ± 0.006 | 626 |

Per-seed and per-task results: `results/raw/M03-ONLINE-RELIABILITY-TRANSFER-V01_V01.json`.

## Result interpretation

The online estimators performed poorly on this event stream: the grid BRN inferred noise around .55 across independent schedules, while the score-gradient BRN inferred roughly .38–.43. Both were well above the generated noise rate and substantially worse than the rate-matched BRN in proper scores; AEM did not improve on last-write. The stream omitted ordinary stable observations, so it contained too little evidence to identify the model's repeat/revision/noise mixture. This is a design limitation, not a clean rejection of online estimation.

EDRN V0.7's fixed-prior forecast beat last-write's one-hot forecast on low-change Brier by 0.196 ± 0.018 (5/5 seeds) and on base-change by −0.017 ± 0.018 (4/5), with 626 B vs 4,112 B state. It still failed to beat the full rate-matched BRN. The next full-coverage stream test addresses the missing stable observations.

## Limits and decision

This evaluates transfer on a small synthetic key-value stream. Revision rate is supplied to adaptive Bayesian controls, so this is not a fully unsupervised change/noise-rate estimate. Repeated same-key noise and true repeated evidence are observationally confounded without source or context cues. Treat this as a comparison among existing candidate families, not a new primitive or language result.

## Reproduction

Run `python scripts/run_m03_online_reliability_transfer_v01.py` in the lab environment.
