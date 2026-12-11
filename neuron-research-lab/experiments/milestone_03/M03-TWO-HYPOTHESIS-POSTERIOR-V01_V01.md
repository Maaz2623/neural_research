# M03-TWO-HYPOTHESIS-POSTERIOR-V01 — compressed two-hypothesis posterior

- **Question:** Can a compact two-hypothesis event-driven memory retain uncertainty after ambiguous single conflicts and match full Bayesian categorical forecasts with lower state?
- **Hypothesis:** A two-value stable/candidate posterior will improve Brier/NLL calibration over hard EDRN under one-shot ambiguity, while approaching BRN V0.6 forecast quality with substantially less per-key state; repeated evidence should still allow fast commitment.
- **Seeds:** [8401, 8407, 8411, 8417, 8423]; all methods receive identical per-seed mapping trajectories and events within each schedule.
- **Protocol:** Four revision schedules (1, 2, or 4 confirmations; plus 2 confirmations with evidence window 8), 32 keys, 12 values, six stages, 25% revised keys/stage, one-off conflicts on 10% of stable keys, and 5% label noise.
- **Methods:** EDRN V0.4 hard stable output; last-write; full-distribution BRN V0.6; V07 stable/candidate posterior. V07's declared priors are revision .25, false-candidate .075; confirmation likelihood .95 vs false-repeat .05/11; commits at posterior ≥.95.
- **Metrics:** Accuracy, multiclass Brier score, negative log likelihood, 10-bin expected calibration error (ECE), persistent-state estimate, and update seconds. Late metrics average stages 4–6 within seed before mean ± sample SD over five seeds.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Late-stage overall forecasts

| Schedule | Model | Accuracy | Brier ↓ | NLL ↓ | ECE ↓ | State bytes |
|---|---|---:|---:|---:|---:|---:|
| one_confirmation | edrn_v04_hard | 0.400 ± 0.057 | 1.200 ± 0.115 | 16.579 ± 1.584 | 0.600 ± 0.057 | 530 |
| one_confirmation | last_write | 0.794 ± 0.041 | 0.413 ± 0.083 | 5.699 ± 1.140 | 0.206 ± 0.041 | 4112 |
| one_confirmation | brn_v06_full_posterior | 0.794 ± 0.041 | 0.323 ± 0.060 | 1.308 ± 0.879 | 0.063 ± 0.028 | 1753 |
| one_confirmation | edrn_v07_two_hypothesis | 0.794 ± 0.041 | 0.348 ± 0.069 | 3.050 ± 1.154 | 0.061 ± 0.022 | 626 |
| two_confirmations | edrn_v04_hard | 0.929 ± 0.023 | 0.142 ± 0.045 | 1.957 ± 0.624 | 0.071 ± 0.023 | 530 |
| two_confirmations | last_write | 0.785 ± 0.045 | 0.429 ± 0.089 | 5.929 ± 1.231 | 0.215 ± 0.045 | 4112 |
| two_confirmations | brn_v06_full_posterior | 0.785 ± 0.045 | 0.218 ± 0.049 | 0.409 ± 0.299 | 0.139 ± 0.040 | 1753 |
| two_confirmations | edrn_v07_two_hypothesis | 0.785 ± 0.045 | 0.281 ± 0.061 | 1.520 ± 0.949 | 0.162 ± 0.040 | 626 |
| four_confirmations | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 530 |
| four_confirmations | last_write | 0.794 ± 0.052 | 0.412 ± 0.105 | 5.699 ± 1.445 | 0.206 ± 0.052 | 4112 |
| four_confirmations | brn_v06_full_posterior | 0.794 ± 0.052 | 0.189 ± 0.046 | 0.244 ± 0.060 | 0.139 ± 0.034 | 1753 |
| four_confirmations | edrn_v07_two_hypothesis | 0.794 ± 0.052 | 0.244 ± 0.062 | 0.302 ± 0.077 | 0.159 ± 0.040 | 626 |
| two_confirmations_window8 | edrn_v04_hard | 0.744 ± 0.053 | 0.512 ± 0.107 | 7.080 ± 1.476 | 0.256 ± 0.053 | 530 |
| two_confirmations_window8 | last_write | 0.785 ± 0.045 | 0.429 ± 0.089 | 5.929 ± 1.231 | 0.215 ± 0.045 | 4112 |
| two_confirmations_window8 | brn_v06_full_posterior | 0.785 ± 0.045 | 0.218 ± 0.049 | 0.409 ± 0.299 | 0.139 ± 0.040 | 1753 |
| two_confirmations_window8 | edrn_v07_two_hypothesis | 0.785 ± 0.045 | 0.309 ± 0.068 | 2.163 ± 1.072 | 0.124 ± 0.035 | 626 |

![Brier score by revision schedule](../../results/plots/M03-TWO-HYPOTHESIS-POSTERIOR-V01_V01.svg)

Stable and revised-key subsets, per-seed records, and update timings are in `results/raw/M03-TWO-HYPOTHESIS-POSTERIOR-V01_V01.json`.

## Literature and interpretation

Online change-point methods commonly keep a posterior over possible change times rather than collapsing immediately to one state; V07 uses a far simpler two-value approximation. Bayesian online change-point detection provides a relevant probabilistic framing ([Adams & MacKay, 2007](https://www.cs.princeton.edu/~rpa/pubs/adams2007changepoint.pdf)). Continual-learning work also treats calibration as a separate concern from accuracy ([Calibration of Continual Learning Models, CVPRW 2024](https://openaccess.thecvf.com/content/CVPR2024W/CLVISION/papers/Li_Calibration_of_Continual_Learning_Models_CVPRW_2024_paper.pdf)). This small symbolic benchmark does not validate general change-point inference. V07's posterior is assumption-dependent; prior mismatch and recurring noise can make it confidently wrong.

## Reproduction

Run `python scripts/run_m03_two_hypothesis_posterior_v01.py` in the lab CPU environment. The runner writes all per-seed/per-stage records and summaries.
