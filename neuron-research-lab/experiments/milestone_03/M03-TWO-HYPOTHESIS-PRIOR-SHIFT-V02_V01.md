# M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V02 — prior and recurring-noise sensitivity

- **Question:** Does V07's two-value posterior remain useful under revision-rate mismatch and repeated same-value noise?
- **Hypothesis:** Rate-matched odds will improve V07 proper scores over its fixed default in low/high revision regimes; repeated false reports may make both V07 variants overconfident.
- **Seeds:** [8501, 8507, 8511, 8517, 8523]; same event stream for every memory method within each scenario and seed.
- **Protocol:** Six stages: one clean initial observation per key, followed by five revision/noise stages; 32 keys, 12 values, one-observation revisions, 10% stable-key noise, no random observation corruption. Revision fractions .10/.25/.40. Noise is either independently reselected per stage or repeats the same wrong value for a fixed set of stable keys. All revisions and noise are direct symbolic observations.
- **Methods:** Last-write; hard EDRN V0.4; rate-matched BRN V0.6; V07 with fixed prior (.25/.075); V07 with scenario-matched prior. Brier, NLL, ECE, MAP accuracy, state and update time.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Late-stage forecast results (tasks 4–6 averaged within seed; mean ± sample SD over five seeds)

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | ECE ↓ | State bytes |
|---|---|---:|---:|---:|---:|---:|
| low_revision_independent_noise | last_write | 0.744 ± 0.016 | 0.512 ± 0.032 | 7.080 ± 0.437 | 0.256 ± 0.016 | 4112 |
| low_revision_independent_noise | edrn_v04_hard | 0.690 ± 0.037 | 0.621 ± 0.074 | 8.577 ± 1.026 | 0.310 ± 0.037 | 530 |
| low_revision_independent_noise | brn_v06_rate_matched | 0.744 ± 0.016 | 0.301 ± 0.024 | 0.482 ± 0.082 | 0.036 ± 0.008 | 1753 |
| low_revision_independent_noise | v07_fixed_prior | 0.744 ± 0.016 | 0.356 ± 0.022 | 1.644 ± 0.376 | 0.138 ± 0.023 | 626 |
| low_revision_independent_noise | v07_rate_matched | 0.744 ± 0.016 | 0.308 ± 0.013 | 1.593 ± 0.359 | 0.033 ± 0.007 | 626 |
| base_revision_independent_noise | last_write | 0.848 ± 0.026 | 0.304 ± 0.052 | 4.202 ± 0.722 | 0.152 ± 0.026 | 4112 |
| base_revision_independent_noise | edrn_v04_hard | 0.348 ± 0.033 | 1.304 ± 0.067 | 18.018 ± 0.924 | 0.652 ± 0.033 | 530 |
| base_revision_independent_noise | brn_v06_rate_matched | 0.848 ± 0.026 | 0.253 ± 0.035 | 0.439 ± 0.077 | 0.045 ± 0.023 | 1753 |
| base_revision_independent_noise | v07_fixed_prior | 0.848 ± 0.026 | 0.275 ± 0.030 | 1.959 ± 0.391 | 0.042 ± 0.020 | 626 |
| base_revision_independent_noise | v07_rate_matched | 0.848 ± 0.026 | 0.275 ± 0.030 | 1.959 ± 0.391 | 0.042 ± 0.020 | 626 |
| high_revision_independent_noise | last_write | 0.879 ± 0.019 | 0.242 ± 0.038 | 3.339 ± 0.523 | 0.121 ± 0.019 | 4112 |
| high_revision_independent_noise | edrn_v04_hard | 0.200 ± 0.057 | 1.600 ± 0.114 | 22.105 ± 1.569 | 0.800 ± 0.057 | 530 |
| high_revision_independent_noise | brn_v06_rate_matched | 0.879 ± 0.019 | 0.214 ± 0.031 | 0.384 ± 0.053 | 0.026 ± 0.015 | 1753 |
| high_revision_independent_noise | v07_fixed_prior | 0.879 ± 0.019 | 0.263 ± 0.037 | 2.546 ± 0.535 | 0.098 ± 0.022 | 626 |
| high_revision_independent_noise | v07_rate_matched | 0.879 ± 0.019 | 0.232 ± 0.036 | 2.479 ± 0.527 | 0.021 ± 0.009 | 626 |
| base_revision_recurring_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.590 ± 0.000 | 0.094 ± 0.000 | 4112 |
| base_revision_recurring_noise | edrn_v04_hard | 0.260 ± 0.045 | 1.479 ± 0.091 | 20.435 ± 1.255 | 0.740 ± 0.045 | 530 |
| base_revision_recurring_noise | brn_v06_rate_matched | 0.906 ± 0.000 | 0.251 ± 0.005 | 1.576 ± 0.011 | 0.242 ± 0.011 | 1753 |
| base_revision_recurring_noise | v07_fixed_prior | 0.906 ± 0.000 | 0.256 ± 0.005 | 2.760 ± 0.012 | 0.243 ± 0.010 | 626 |
| base_revision_recurring_noise | v07_rate_matched | 0.906 ± 0.000 | 0.256 ± 0.005 | 2.760 ± 0.012 | 0.243 ± 0.010 | 626 |

Stable/revised subsets and per-seed data: `results/raw/M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V02_V01.json`.

## Result interpretation

The MAP predictor is unchanged among last-write, BRN, and V07; differences are in probability quality. Matching the V07 revision prior improved paired Brier at low change by 0.047 ± 0.020 (lower in 5/5 seeds) and high change by 0.031 ± 0.005 (5/5). This is a real within-benchmark improvement over fixed V07, but the full BRN still has lower Brier and NLL in each independent-noise regime. V07’s repeated-evidence likelihood turns two same-value reports into near-certain revision belief; under recurring false reports, it wrongly commits. V07 therefore shows a memory/forecast tradeoff, not a baseline win.

## Interpretation limits

These schedules test explicit prior mismatch and repeated adversarial reports, not a public continual-learning benchmark. V01 omitted all initial map observations and is retained as an invalid pilot; V02 corrects that startup omission. Recurring false reports then repeatedly contradict known stable values and can be judged against retained evidence. A rate-matched prior uses the data-generating rate and is an oracle sensitivity control, not a deployable learner. No language or broad architecture claim follows.

## Reproduction

Run `python scripts/run_m03_two_hypothesis_prior_shift_v02.py` in the lab CPU environment.
