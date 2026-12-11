# M03-ONLINE-RELIABILITY-TRANSFER-V02 — adaptive baseline transfer

- **Question:** Do prior online-noise estimators and adaptive event memory transfer to the corrected V0.7 stream?
- **Design:** Five fresh seeds; corrected initial map; low/base/high revision rates, independent noise and recurring noise. Reuse exact V02 scenario generator; same events for all methods. Late metrics average tasks 4–6 within seed, then mean ± sample SD across seeds.
- **Methods:** Last-write; hard EDRN V0.4; fixed-base BRN V0.6; rate-oracle BRN V0.6; online-noise grid BRN V0.7; score-gradient BRN V0.8; AEM V0.9; fixed-prior and rate-oracle EDRN V0.7.
- **Oracle inputs:** Adaptive Bayesian models receive the true revision hazard because their documented interface requires it; they estimate noise online. Rate-matched controls receive both generating rates. No method receives scenario IDs during event updates. There is no revision-rate-adaptive model in this comparison.
- **Metrics:** Accuracy, multiclass Brier, NLL, ECE, model-state estimate, total update+query time, and final estimated noise where exposed. Hard predictors use one-hot forecasts, so their NLL is infinite-limit clipped at 1e-12 on errors.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Late-stage results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | ECE ↓ | State bytes |
|---|---|---:|---:|---:|---:|---:|
| low_revision_independent_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 0.094 ± 0.000 | 4112 |
| low_revision_independent_noise | edrn_v04_hard | 0.912 ± 0.006 | 0.175 ± 0.011 | 2.42 ± 0.16 | 0.088 ± 0.006 | 530 |
| low_revision_independent_noise | brn_v06_fixed_base | 0.906 ± 0.000 | 0.105 ± 0.004 | 0.15 ± 0.01 | 0.037 ± 0.002 | 1753 |
| low_revision_independent_noise | brn_v06_rate_oracle | 0.906 ± 0.000 | 0.092 ± 0.006 | 0.13 ± 0.01 | 0.012 ± 0.002 | 1753 |
| low_revision_independent_noise | brn_v07_online_noise_grid | 0.919 ± 0.014 | 0.092 ± 0.006 | 0.13 ± 0.01 | 0.016 ± 0.007 | 11449 |
| low_revision_independent_noise | brn_v08_score_noise | 0.915 ± 0.005 | 0.093 ± 0.006 | 0.13 ± 0.01 | 0.018 ± 0.005 | 1777 |
| low_revision_independent_noise | aem_v09 | 0.910 ± 0.006 | 0.179 ± 0.011 | 2.48 ± 0.16 | 0.090 ± 0.006 | 523 |
| low_revision_independent_noise | edrn_v07_fixed | 0.906 ± 0.000 | 0.120 ± 0.001 | 0.16 ± 0.00 | 0.052 ± 0.001 | 626 |
| low_revision_independent_noise | edrn_v07_rate_oracle | 0.906 ± 0.000 | 0.091 ± 0.003 | 0.13 ± 0.00 | 0.008 ± 0.003 | 626 |
| base_revision_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 0.062 ± 0.000 | 4112 |
| base_revision_independent_noise | edrn_v04_hard | 0.744 ± 0.009 | 0.512 ± 0.019 | 7.08 ± 0.26 | 0.256 ± 0.009 | 530 |
| base_revision_independent_noise | brn_v06_fixed_base | 0.938 ± 0.000 | 0.107 ± 0.004 | 0.17 ± 0.01 | 0.039 ± 0.002 | 1753 |
| base_revision_independent_noise | brn_v06_rate_oracle | 0.938 ± 0.000 | 0.100 ± 0.002 | 0.16 ± 0.01 | 0.008 ± 0.001 | 1753 |
| base_revision_independent_noise | brn_v07_online_noise_grid | 0.938 ± 0.000 | 0.100 ± 0.002 | 0.16 ± 0.01 | 0.008 ± 0.004 | 11449 |
| base_revision_independent_noise | brn_v08_score_noise | 0.938 ± 0.000 | 0.111 ± 0.004 | 0.18 ± 0.01 | 0.055 ± 0.009 | 1777 |
| base_revision_independent_noise | aem_v09 | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 0.062 ± 0.000 | 523 |
| base_revision_independent_noise | edrn_v07_fixed | 0.938 ± 0.000 | 0.104 ± 0.002 | 0.37 ± 0.12 | 0.009 ± 0.002 | 626 |
| base_revision_independent_noise | edrn_v07_rate_oracle | 0.938 ± 0.000 | 0.104 ± 0.002 | 0.37 ± 0.12 | 0.009 ± 0.002 | 626 |
| high_revision_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 0.062 ± 0.000 | 4112 |
| high_revision_independent_noise | edrn_v04_hard | 0.558 ± 0.034 | 0.883 ± 0.068 | 12.20 ± 0.95 | 0.442 ± 0.034 | 530 |
| high_revision_independent_noise | brn_v06_fixed_base | 0.938 ± 0.000 | 0.151 ± 0.011 | 0.28 ± 0.03 | 0.106 ± 0.014 | 1753 |
| high_revision_independent_noise | brn_v06_rate_oracle | 0.938 ± 0.000 | 0.113 ± 0.003 | 0.22 ± 0.03 | 0.012 ± 0.007 | 1753 |
| high_revision_independent_noise | brn_v07_online_noise_grid | 0.938 ± 0.000 | 0.115 ± 0.005 | 0.23 ± 0.02 | 0.028 ± 0.011 | 11449 |
| high_revision_independent_noise | brn_v08_score_noise | 0.938 ± 0.000 | 0.129 ± 0.007 | 0.24 ± 0.02 | 0.074 ± 0.013 | 1777 |
| high_revision_independent_noise | aem_v09 | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 0.062 ± 0.000 | 523 |
| high_revision_independent_noise | edrn_v07_fixed | 0.938 ± 0.000 | 0.134 ± 0.009 | 0.91 ± 0.25 | 0.066 ± 0.019 | 626 |
| high_revision_independent_noise | edrn_v07_rate_oracle | 0.938 ± 0.000 | 0.118 ± 0.005 | 0.88 ± 0.24 | 0.022 ± 0.012 | 626 |
| base_revision_recurring_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 0.094 ± 0.000 | 4112 |
| base_revision_recurring_noise | edrn_v04_hard | 0.660 ± 0.006 | 0.679 ± 0.011 | 9.38 ± 0.16 | 0.340 ± 0.006 | 530 |
| base_revision_recurring_noise | brn_v06_fixed_base | 0.906 ± 0.000 | 0.238 ± 0.002 | 1.39 ± 0.00 | 0.173 ± 0.002 | 1753 |
| base_revision_recurring_noise | brn_v06_rate_oracle | 0.906 ± 0.000 | 0.212 ± 0.001 | 1.47 ± 0.00 | 0.149 ± 0.002 | 1753 |
| base_revision_recurring_noise | brn_v07_online_noise_grid | 0.906 ± 0.000 | 0.204 ± 0.000 | 1.45 ± 0.02 | 0.138 ± 0.001 | 11449 |
| base_revision_recurring_noise | brn_v08_score_noise | 0.906 ± 0.000 | 0.231 ± 0.003 | 1.18 ± 0.01 | 0.165 ± 0.003 | 1777 |
| base_revision_recurring_noise | aem_v09 | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 0.094 ± 0.000 | 523 |
| base_revision_recurring_noise | edrn_v07_fixed | 0.906 ± 0.000 | 0.214 ± 0.001 | 2.65 ± 0.00 | 0.150 ± 0.001 | 626 |
| base_revision_recurring_noise | edrn_v07_rate_oracle | 0.906 ± 0.000 | 0.214 ± 0.001 | 2.65 ± 0.00 | 0.150 ± 0.001 | 626 |

Per-seed and per-task results: `results/raw/M03-ONLINE-RELIABILITY-TRANSFER-V02_V01.json`.

## Result interpretation

Adding ordinary stable observations fixed the adaptive estimators' earlier rate inflation. On the base independent-noise stream, the grid BRN reached the oracle BRN Brier score (.100 vs .100) and estimated noise at .076 ± .003 vs the generated .075. At low revision its Brier also matched the oracle (.092), and at high revision it trailed slightly (.115 vs .113). The score-gradient BRN tracked noise reasonably but had worse Brier than the oracle on base/high schedules and took about twice the update/query time. The grid model was ~7× slower and used ~6.5× the oracle model's state.

EDRN V0.7 fixed prior beat last-write on Brier in the low and base independent schedules (paired differences −.067 ± .001 and −.021 ± .002; 5/5 seeds), with the same MAP accuracy and 626 B vs 4,112 B state; it remained behind BRN proper scores. The rate-oracle V0.7 only narrowly beat the oracle BRN at low change (paired Brier −.0008 ± .0035, 3/5), which is inconclusive. Under recurring false reports, all methods shared the same MAP accuracy and the full BRN/last-write had better calibration than EDRN V0.7. No broad superiority claim follows.

AEM's `estimated_noise_rate()` reports its normalized revision/noise evidence share, not a calibrated event-rate estimate; raw records store it separately as `aem_noise_evidence_share`.

## Limits and decision

This evaluates transfer on a small synthetic key-value stream. Revision rate is supplied to adaptive Bayesian controls, so this is not a fully unsupervised change/noise-rate estimate. Repeated same-key noise and true repeated evidence are observationally confounded without source or context cues. Treat this as a comparison among existing candidate families, not a new primitive or language result.

## Reproduction

Run `python scripts/run_m03_online_reliability_transfer_v02.py` and `python scripts/plot_m03_online_reliability_transfer_v02.py` in the lab environment.
