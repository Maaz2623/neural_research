# M03-SOURCE-PATTERN-TRANSFER-V01 — source-pattern transfer

- **Question:** Can source-aware EDRN use provenance to separate one-off and persistent false reports from true revisions?
- **Seeds:** [8801, 8807, 8811, 8817, 8823]; six stages, 32 keys, 12 values; low/base/high revisions and recurring-noise conditions.
- **Protocol:** Full coverage, one report per key per stage. Baseline and ordinary reports are source 1; true changes and one-off noise use unique source IDs; repeated false reports use source 2. Identical events are supplied to every model. Source IDs are visible, but trusted flags and noise labels are not.
- **Models:** Last-write, hard EDRN V0.4, oracle BRN V0.6, provenance EDRN V0.5, reputation EDRN V0.6, source-blind posterior EDRN V0.7.
- **Metrics:** Late-stage MAP accuracy, Brier, NLL, ECE, state, and update+query time; mean ± sample SD over five fresh seeds.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | State bytes |
|---|---|---:|---:|---:|---:|
| low_change_independent_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| low_change_independent_noise | edrn_v04_hard | 0.890 ± 0.019 | 0.221 ± 0.038 | 3.05 ± 0.52 | 530 |
| low_change_independent_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.098 ± 0.007 | 0.14 ± 0.01 | 1753 |
| low_change_independent_noise | edrn_v05_provenance | 0.877 ± 0.029 | 0.246 ± 0.058 | 3.40 ± 0.80 | 738 |
| low_change_independent_noise | edrn_v06_reputation | 0.900 ± 0.009 | 0.200 ± 0.019 | 2.76 ± 0.26 | 7785 |
| low_change_independent_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.125 ± 0.005 | 0.33 ± 0.25 | 626 |
| base_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| base_change_independent_noise | edrn_v04_hard | 0.731 ± 0.019 | 0.537 ± 0.037 | 7.43 ± 0.51 | 530 |
| base_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.101 ± 0.002 | 0.17 ± 0.01 | 1753 |
| base_change_independent_noise | edrn_v05_provenance | 0.723 ± 0.025 | 0.554 ± 0.050 | 7.66 ± 0.69 | 738 |
| base_change_independent_noise | edrn_v06_reputation | 0.744 ± 0.012 | 0.512 ± 0.024 | 7.08 ± 0.33 | 12561 |
| base_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.108 ± 0.003 | 0.54 ± 0.15 | 626 |
| high_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| high_change_independent_noise | edrn_v04_hard | 0.550 ± 0.020 | 0.900 ± 0.040 | 12.43 ± 0.55 | 530 |
| high_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.110 ± 0.003 | 0.20 ± 0.02 | 1753 |
| high_change_independent_noise | edrn_v05_provenance | 0.531 ± 0.030 | 0.938 ± 0.061 | 12.95 ± 0.84 | 738 |
| high_change_independent_noise | edrn_v06_reputation | 0.577 ± 0.019 | 0.846 ± 0.038 | 11.69 ± 0.52 | 17161 |
| high_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.132 ± 0.005 | 0.97 ± 0.23 | 626 |
| base_change_recurring_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| base_change_recurring_noise | edrn_v04_hard | 0.667 ± 0.010 | 0.667 ± 0.021 | 9.21 ± 0.29 | 530 |
| base_change_recurring_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.212 ± 0.001 | 1.47 ± 0.00 | 1753 |
| base_change_recurring_noise | edrn_v05_provenance | 0.760 ± 0.010 | 0.479 ± 0.021 | 6.62 ± 0.29 | 738 |
| base_change_recurring_noise | edrn_v06_reputation | 0.760 ± 0.010 | 0.479 ± 0.021 | 6.62 ± 0.29 | 9809 |
| base_change_recurring_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.213 ± 0.001 | 2.65 ± 0.00 | 626 |

Per-seed/task data and source-reputation diagnostics: `results/raw/M03-SOURCE-PATTERN-TRANSFER-V01_V01.json`.

## Limits

This synthetic benchmark gives explicit source identity and a favorable source-generation pattern. It does not establish that source IDs can be inferred from raw text, that real sources remain stationary, or that reputation resists collusion. Scores are conditional on this metadata being available.

## Reproduction

Run `python scripts/run_m03_source_pattern_transfer_v01.py` in the lab environment.
