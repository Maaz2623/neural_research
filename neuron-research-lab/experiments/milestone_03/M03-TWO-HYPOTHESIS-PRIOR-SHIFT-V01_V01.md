# M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V01 — INVALID PILOT

> **Invalid for the intended memory comparison.** This pilot omitted all initial key→value observations. Stable keys therefore began uninitialized, so its accuracy/subset results do not measure retention. Raw data are preserved for provenance; see corrected V02 at `M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V02_V01.md`.

- **Question:** Does V07's two-value posterior remain useful under revision-rate mismatch and repeated same-value noise?
- **Hypothesis:** Rate-matched odds will improve V07 proper scores over its fixed default in low/high revision regimes; repeated false reports may make both V07 variants overconfident.
- **Seeds:** [8501, 8507, 8511, 8517, 8523]; same event stream for every memory method within each scenario and seed.
- **Protocol:** Six stages, 32 keys, 12 values, one-observation revisions, 10% stable-key noise, no random observation corruption. Revision fractions .10/.25/.40. Noise is either independently reselected per stage or repeats the same wrong value for a fixed set of stable keys. All revisions and noise are direct symbolic observations.
- **Methods:** Last-write; hard EDRN V0.4; rate-matched BRN V0.6; V07 with fixed prior (.25/.075); V07 with scenario-matched prior. Brier, NLL, ECE, MAP accuracy, state and update time.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Late-stage forecast results (tasks 4–6 averaged within seed; mean ± sample SD over five seeds)

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | ECE ↓ | State bytes |
|---|---|---:|---:|---:|---:|---:|
| low_revision_independent_noise | last_write | 0.335 ± 0.054 | 0.981 ± 0.060 | 20.032 ± 1.264 | 0.317 ± 0.045 | 2417 |
| low_revision_independent_noise | edrn_v04_hard | 0.287 ± 0.069 | 1.077 ± 0.074 | 21.356 ± 1.459 | 0.365 ± 0.035 | 530 |
| low_revision_independent_noise | brn_v06_rate_matched | 0.335 ± 0.054 | 0.934 ± 0.045 | 18.921 ± 0.981 | 0.236 ± 0.037 | 1753 |
| low_revision_independent_noise | v07_fixed_prior | 0.335 ± 0.054 | 0.941 ± 0.053 | 19.236 ± 1.291 | 0.276 ± 0.042 | 626 |
| low_revision_independent_noise | v07_rate_matched | 0.335 ± 0.054 | 0.939 ± 0.053 | 19.243 ± 1.296 | 0.234 ± 0.039 | 626 |
| base_revision_independent_noise | last_write | 0.627 ± 0.040 | 0.548 ± 0.046 | 10.937 ± 0.955 | 0.175 ± 0.041 | 3670 |
| base_revision_independent_noise | edrn_v04_hard | 0.354 ± 0.072 | 1.094 ± 0.094 | 18.478 ± 1.473 | 0.448 ± 0.038 | 530 |
| base_revision_independent_noise | brn_v06_rate_matched | 0.627 ± 0.040 | 0.535 ± 0.045 | 9.609 ± 0.906 | 0.143 ± 0.040 | 1753 |
| base_revision_independent_noise | v07_fixed_prior | 0.627 ± 0.040 | 0.543 ± 0.047 | 10.038 ± 1.243 | 0.143 ± 0.041 | 626 |
| base_revision_independent_noise | v07_rate_matched | 0.627 ± 0.040 | 0.543 ± 0.047 | 10.038 ± 1.243 | 0.143 ± 0.041 | 626 |
| high_revision_independent_noise | last_write | 0.773 ± 0.041 | 0.356 ± 0.029 | 6.505 ± 0.968 | 0.129 ± 0.022 | 3928 |
| high_revision_independent_noise | edrn_v04_hard | 0.296 ± 0.071 | 1.310 ± 0.110 | 19.687 ± 1.958 | 0.606 ± 0.053 | 530 |
| high_revision_independent_noise | brn_v06_rate_matched | 0.773 ± 0.041 | 0.336 ± 0.033 | 4.410 ± 1.181 | 0.066 ± 0.026 | 1753 |
| high_revision_independent_noise | v07_fixed_prior | 0.773 ± 0.041 | 0.366 ± 0.046 | 5.605 ± 1.818 | 0.112 ± 0.040 | 626 |
| high_revision_independent_noise | v07_rate_matched | 0.773 ± 0.041 | 0.346 ± 0.037 | 5.564 ± 1.798 | 0.066 ± 0.026 | 626 |
| base_revision_recurring_noise | last_write | 0.646 ± 0.059 | 0.440 ± 0.072 | 10.419 ± 1.633 | 0.085 ± 0.032 | 3450 |
| base_revision_recurring_noise | edrn_v04_hard | 0.371 ± 0.071 | 0.990 ± 0.099 | 18.018 ± 1.872 | 0.360 ± 0.043 | 530 |
| base_revision_recurring_noise | brn_v06_rate_matched | 0.646 ± 0.059 | 0.463 ± 0.069 | 9.712 ± 1.080 | 0.140 ± 0.028 | 1753 |
| base_revision_recurring_noise | v07_fixed_prior | 0.646 ± 0.059 | 0.467 ± 0.072 | 10.491 ± 1.634 | 0.142 ± 0.029 | 626 |
| base_revision_recurring_noise | v07_rate_matched | 0.646 ± 0.059 | 0.467 ± 0.072 | 10.491 ± 1.634 | 0.142 ± 0.029 | 626 |

Stable/revised subsets and per-seed data: `results/raw/M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V01_V01.json`.

## Interpretation limits

These schedules test explicit prior mismatch and repeated adversarial reports, not a public continual-learning benchmark. Recurring false reports are indistinguishable from a real stable revision without extra information such as source reliability or contradictory evidence. A rate-matched prior uses the data-generating rate and is an oracle sensitivity control, not a deployable learner. No language or broad architecture claim follows.

## Reproduction

Run `python scripts/run_m03_two_hypothesis_prior_shift_v01.py` in the lab CPU environment.
