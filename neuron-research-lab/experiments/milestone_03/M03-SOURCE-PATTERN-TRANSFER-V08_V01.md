# M03-SOURCE-PATTERN-TRANSFER-V08 — source-pattern transfer

- **Question:** Can source-aware EDRN use provenance to separate one-off and persistent false reports from true revisions?
- **Seeds:** [9923, 9929, 9931, 9941, 9949]; six stages, 32 keys, 12 values; low/base/high revisions, one-source recurring noise, and two-source collusion.
- **Protocol:** Full coverage, one report per key per stage except true revisions, which receive a second matching report from an independent source in the same stage. Baseline and ordinary reports are source 1; the first true-change report and one-off noise use unique source IDs; repeated false reports use source 2; in the collusion condition, sources 2 and 3 alternate on the same false value. Identical events are supplied to every model. Source IDs are visible, but trusted flags and noise labels are not.
- **Models:** Last-write, hard EDRN V0.4, oracle BRN V0.6, provenance EDRN V0.5, reputation EDRN V0.6, source-blind EDRN V0.7, compact gate V0.8, outcome gate V0.9, order-invariant V1.0, and per-fact-age V1.1.
- **Metrics:** Late-stage MAP accuracy, Brier, NLL, ECE, state, and update+query time; mean ± sample SD over five fresh seeds.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | State bytes |
|---|---|---:|---:|---:|---:|
| low_change_independent_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| low_change_independent_noise | edrn_v04_hard | 0.994 ± 0.009 | 0.012 ± 0.019 | 0.17 ± 0.26 | 530 |
| low_change_independent_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.059 ± 0.008 | 0.09 ± 0.02 | 1753 |
| low_change_independent_noise | edrn_v05_provenance | 0.994 ± 0.009 | 0.012 ± 0.019 | 0.17 ± 0.26 | 738 |
| low_change_independent_noise | edrn_v06_reputation | 0.996 ± 0.006 | 0.008 ± 0.011 | 0.12 ± 0.16 | 6681 |
| low_change_independent_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.115 ± 0.005 | 0.25 ± 0.15 | 626 |
| low_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| low_change_independent_noise | edrn_v09_outcome_gate | 0.842 ± 0.041 | 0.317 ± 0.083 | 4.37 ± 1.14 | 1601 |
| low_change_independent_noise | edrn_v10_order_invariant | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| low_change_independent_noise | edrn_v11_per_fact | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 2017 |
| base_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| base_change_independent_noise | edrn_v04_hard | 0.998 ± 0.005 | 0.004 ± 0.009 | 0.06 ± 0.13 | 530 |
| base_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.077 ± 0.003 | 0.11 ± 0.02 | 1753 |
| base_change_independent_noise | edrn_v05_provenance | 0.998 ± 0.005 | 0.004 ± 0.009 | 0.06 ± 0.13 | 738 |
| base_change_independent_noise | edrn_v06_reputation | 0.998 ± 0.005 | 0.004 ± 0.009 | 0.06 ± 0.13 | 8374 |
| base_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.076 ± 0.004 | 0.15 ± 0.12 | 626 |
| base_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_independent_noise | edrn_v09_outcome_gate | 0.646 ± 0.045 | 0.708 ± 0.090 | 9.79 ± 1.24 | 1601 |
| base_change_independent_noise | edrn_v10_order_invariant | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 1601 |
| base_change_independent_noise | edrn_v11_per_fact | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 2017 |
| high_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| high_change_independent_noise | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 530 |
| high_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.096 ± 0.002 | 0.15 ± 0.03 | 1753 |
| high_change_independent_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| high_change_independent_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 12230 |
| high_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.074 ± 0.000 | 0.09 ± 0.00 | 626 |
| high_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| high_change_independent_noise | edrn_v09_outcome_gate | 0.575 ± 0.068 | 0.850 ± 0.136 | 11.74 ± 1.88 | 1601 |
| high_change_independent_noise | edrn_v10_order_invariant | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 1601 |
| high_change_independent_noise | edrn_v11_per_fact | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 2017 |
| base_change_recurring_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| base_change_recurring_noise | edrn_v04_hard | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 530 |
| base_change_recurring_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.188 ± 0.000 | 1.41 ± 0.00 | 1753 |
| base_change_recurring_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| base_change_recurring_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 6718 |
| base_change_recurring_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 626 |
| base_change_recurring_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_recurring_noise | edrn_v09_outcome_gate | 0.640 ± 0.035 | 0.721 ± 0.070 | 9.96 ± 0.97 | 1601 |
| base_change_recurring_noise | edrn_v10_order_invariant | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 1601 |
| base_change_recurring_noise | edrn_v11_per_fact | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 2017 |
| base_change_two_source_collusion | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| base_change_two_source_collusion | edrn_v04_hard | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 530 |
| base_change_two_source_collusion | brn_v06_oracle | 0.906 ± 0.000 | 0.188 ± 0.000 | 1.41 ± 0.00 | 1753 |
| base_change_two_source_collusion | edrn_v05_provenance | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 738 |
| base_change_two_source_collusion | edrn_v06_reputation | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 8190 |
| base_change_two_source_collusion | edrn_v07_blind | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 626 |
| base_change_two_source_collusion | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_two_source_collusion | edrn_v09_outcome_gate | 0.640 ± 0.035 | 0.721 ± 0.070 | 9.96 ± 0.97 | 1601 |
| base_change_two_source_collusion | edrn_v10_order_invariant | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 1601 |
| base_change_two_source_collusion | edrn_v11_per_fact | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 2017 |

Per-seed/task data and source-reputation diagnostics: `results/raw/M03-SOURCE-PATTERN-TRANSFER-V08_V01.json`.

## V1.1 result

V1.1 reached 1.000 ± 0.000 in the low-change schedule and 0.994 ± 0.014 in the other four schedules, including two-source collusion. It matched V1.0 within this protocol (V1.0 also scored 0.994 in four schedules) and did not improve on V0.8, which scored 1.000 throughout. V1.1 estimated state was 2,017 bytes vs 1,601 for V0.8/V1.0; time was about 1.6–4.8 ms per stream across schedules. The per-fact timeout did not regress source-pattern transfer, but it has no accuracy advantage here.

## Limits

This synthetic benchmark gives explicit source identity and a favorable source-generation pattern. It deliberately includes two independent reports for true changes and only one recurring source for persistent false reports, and adds a two-source collusion condition that alternates two identities on the same false value. It does not establish that source IDs can be inferred from raw text, that real sources remain stationary, or that reputation resists collusion. Scores are conditional on this metadata being available.

## Reproduction

Run `python scripts/run_m03_source_pattern_transfer_v08.py` and render its SVG with `python scripts/plot_m03_source_pattern_transfer.py --raw results/raw/M03-SOURCE-PATTERN-TRANSFER-V08_V01.json`.
