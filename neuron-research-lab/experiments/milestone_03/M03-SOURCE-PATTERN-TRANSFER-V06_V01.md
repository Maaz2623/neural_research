# M03-SOURCE-PATTERN-TRANSFER-V06 — source-pattern transfer

- **Question:** Can source-aware EDRN use provenance to separate one-off and persistent false reports from true revisions?
- **Seeds:** [9501, 9507, 9511, 9517, 9523]; six stages, 32 keys, 12 values; low/base/high revisions, one-source recurring noise, and two-source collusion.
- **Protocol:** Full coverage, one report per key per stage except true revisions, which receive a second matching report from an independent source in the same stage. Baseline and ordinary reports are source 1; the first true-change report and one-off noise use unique source IDs; repeated false reports use source 2; in the collusion condition, sources 2 and 3 alternate on the same false value. Identical events are supplied to every model. Source IDs are visible, but trusted flags and noise labels are not.
- **Models:** Last-write, hard EDRN V0.4, oracle BRN V0.6, provenance EDRN V0.5, reputation EDRN V0.6, source-blind posterior EDRN V0.7.
- **Metrics:** Late-stage MAP accuracy, Brier, NLL, ECE, state, and update+query time; mean ± sample SD over five fresh seeds.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | State bytes |
|---|---|---:|---:|---:|---:|
| low_change_independent_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| low_change_independent_noise | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 530 |
| low_change_independent_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.055 ± 0.002 | 0.08 ± 0.00 | 1753 |
| low_change_independent_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| low_change_independent_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 6644 |
| low_change_independent_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.111 ± 0.000 | 0.14 ± 0.00 | 626 |
| low_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| low_change_independent_noise | edrn_v09_outcome_gate | 0.846 ± 0.032 | 0.308 ± 0.065 | 4.26 ± 0.90 | 1601 |
| base_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| base_change_independent_noise | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 530 |
| base_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.075 ± 0.002 | 0.10 ± 0.01 | 1753 |
| base_change_independent_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| base_change_independent_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 8227 |
| base_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.074 ± 0.000 | 0.09 ± 0.00 | 626 |
| base_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_independent_noise | edrn_v09_outcome_gate | 0.652 ± 0.074 | 0.696 ± 0.148 | 9.61 ± 2.04 | 1601 |
| high_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| high_change_independent_noise | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 530 |
| high_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.095 ± 0.001 | 0.13 ± 0.01 | 1753 |
| high_change_independent_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| high_change_independent_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 12451 |
| high_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.074 ± 0.000 | 0.09 ± 0.00 | 626 |
| high_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| high_change_independent_noise | edrn_v09_outcome_gate | 0.604 ± 0.067 | 0.792 ± 0.133 | 10.94 ± 1.84 | 1601 |
| base_change_recurring_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| base_change_recurring_noise | edrn_v04_hard | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 530 |
| base_change_recurring_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.188 ± 0.000 | 1.41 ± 0.00 | 1753 |
| base_change_recurring_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| base_change_recurring_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 6681 |
| base_change_recurring_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 626 |
| base_change_recurring_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_recurring_noise | edrn_v09_outcome_gate | 0.648 ± 0.075 | 0.704 ± 0.151 | 9.73 ± 2.08 | 1601 |
| base_change_two_source_collusion | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| base_change_two_source_collusion | edrn_v04_hard | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 530 |
| base_change_two_source_collusion | brn_v06_oracle | 0.906 ± 0.000 | 0.188 ± 0.000 | 1.41 ± 0.00 | 1753 |
| base_change_two_source_collusion | edrn_v05_provenance | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 738 |
| base_change_two_source_collusion | edrn_v06_reputation | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 8079 |
| base_change_two_source_collusion | edrn_v07_blind | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 626 |
| base_change_two_source_collusion | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_two_source_collusion | edrn_v09_outcome_gate | 0.648 ± 0.075 | 0.704 ± 0.151 | 9.73 ± 2.08 | 1601 |

Per-seed/task data and source-reputation diagnostics: `results/raw/M03-SOURCE-PATTERN-TRANSFER-V06_V01.json`.

## Limits

This synthetic benchmark gives explicit source identity and a favorable source-generation pattern. It deliberately includes two independent reports for true changes and only one recurring source for persistent false reports, and adds a two-source collusion condition that alternates two identities on the same false value. It does not establish that source IDs can be inferred from raw text, that real sources remain stationary, or that reputation resists collusion. Scores are conditional on this metadata being available.

## Reproduction

Run `python scripts/run_m03_source_pattern_transfer_v06.py` and render its SVG with `python scripts/plot_m03_source_pattern_transfer.py --raw results/raw/M03-SOURCE-PATTERN-TRANSFER-V06_V01.json`.
