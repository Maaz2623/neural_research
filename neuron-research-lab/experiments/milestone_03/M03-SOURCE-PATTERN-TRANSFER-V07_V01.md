# M03-SOURCE-PATTERN-TRANSFER-V07 — source-pattern transfer

- **Question:** Can source-aware EDRN use provenance to separate one-off and persistent false reports from true revisions?
- **Seeds:** [9601, 9607, 9611, 9617, 9623]; six stages, 32 keys, 12 values; low/base/high revisions, one-source recurring noise, and two-source collusion.
- **Protocol:** Full coverage, one report per key per stage except true revisions, which receive a second matching report from an independent source in the same stage. Baseline and ordinary reports are source 1; the first true-change report and one-off noise use unique source IDs; repeated false reports use source 2; in the collusion condition, sources 2 and 3 alternate on the same false value. Identical events are supplied to every model. Source IDs are visible, but trusted flags and noise labels are not.
- **Models:** Last-write, hard EDRN V0.4, oracle BRN V0.6, provenance EDRN V0.5, reputation EDRN V0.6, source-blind posterior EDRN V0.7, compact gate V0.8, outcome gate V0.9, order-invariant V1.0.
- **Metrics:** Late-stage MAP accuracy, Brier, NLL, ECE, state, and update+query time; mean ± sample SD over five fresh seeds.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | State bytes |
|---|---|---:|---:|---:|---:|
| low_change_independent_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| low_change_independent_noise | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 530 |
| low_change_independent_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.056 ± 0.003 | 0.08 ± 0.01 | 1753 |
| low_change_independent_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| low_change_independent_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 6755 |
| low_change_independent_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.111 ± 0.000 | 0.14 ± 0.00 | 626 |
| low_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| low_change_independent_noise | edrn_v09_outcome_gate | 0.831 ± 0.032 | 0.338 ± 0.065 | 4.66 ± 0.90 | 1601 |
| low_change_independent_noise | edrn_v10_order_invariant | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| base_change_independent_noise | edrn_v04_hard | 0.998 ± 0.005 | 0.004 ± 0.009 | 0.06 ± 0.13 | 530 |
| base_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.077 ± 0.004 | 0.11 ± 0.02 | 1753 |
| base_change_independent_noise | edrn_v05_provenance | 0.998 ± 0.005 | 0.004 ± 0.009 | 0.06 ± 0.13 | 738 |
| base_change_independent_noise | edrn_v06_reputation | 0.998 ± 0.005 | 0.004 ± 0.009 | 0.06 ± 0.13 | 8999 |
| base_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.076 ± 0.004 | 0.15 ± 0.12 | 626 |
| base_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_independent_noise | edrn_v09_outcome_gate | 0.708 ± 0.063 | 0.583 ± 0.126 | 8.06 ± 1.74 | 1601 |
| base_change_independent_noise | edrn_v10_order_invariant | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| high_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| high_change_independent_noise | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 530 |
| high_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.097 ± 0.002 | 0.15 ± 0.02 | 1753 |
| high_change_independent_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| high_change_independent_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 11900 |
| high_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.074 ± 0.000 | 0.09 ± 0.00 | 626 |
| high_change_independent_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| high_change_independent_noise | edrn_v09_outcome_gate | 0.548 ± 0.054 | 0.904 ± 0.108 | 12.49 ± 1.49 | 1601 |
| high_change_independent_noise | edrn_v10_order_invariant | 0.994 ± 0.014 | 0.013 ± 0.028 | 0.17 ± 0.39 | 1601 |
| base_change_recurring_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| base_change_recurring_noise | edrn_v04_hard | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 530 |
| base_change_recurring_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.188 ± 0.000 | 1.41 ± 0.00 | 1753 |
| base_change_recurring_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| base_change_recurring_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 7123 |
| base_change_recurring_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 626 |
| base_change_recurring_noise | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_recurring_noise | edrn_v09_outcome_gate | 0.708 ± 0.063 | 0.583 ± 0.126 | 8.06 ± 1.74 | 1601 |
| base_change_recurring_noise | edrn_v10_order_invariant | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_two_source_collusion | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| base_change_two_source_collusion | edrn_v04_hard | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 530 |
| base_change_two_source_collusion | brn_v06_oracle | 0.906 ± 0.000 | 0.188 ± 0.000 | 1.41 ± 0.00 | 1753 |
| base_change_two_source_collusion | edrn_v05_provenance | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 738 |
| base_change_two_source_collusion | edrn_v06_reputation | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 8447 |
| base_change_two_source_collusion | edrn_v07_blind | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 626 |
| base_change_two_source_collusion | edrn_v08_compact_gate | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |
| base_change_two_source_collusion | edrn_v09_outcome_gate | 0.708 ± 0.063 | 0.583 ± 0.126 | 8.06 ± 1.74 | 1601 |
| base_change_two_source_collusion | edrn_v10_order_invariant | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 1601 |

Per-seed/task data and source-reputation diagnostics: `results/raw/M03-SOURCE-PATTERN-TRANSFER-V07_V01.json`.

## Interpretation

V1.0 scored 1.000 ± 0.000 in low/base independent noise, recurring single-source noise, and two-source collusion (5/5 seeds in each), and 0.994 ± 0.014 under high change (4/5 seeds perfect). Estimated state was 1,601 bytes. V0.8 also scored 1.000 across these schedules; V1.0 therefore transfers the V0.8 gate behavior but does not improve its accuracy. V0.9 scored 0.548–0.831 by schedule and collapsed under randomized report order. The order-invariant endorsement hypothesis is supported on this source-pattern suite.

V1.0 does not improve on EDRN V0.4/V0.5 in accuracy or compact state on the independent-noise schedules; it offers robustness to the particular two-source collusion schedule where V0.5/V0.6 failed. It runs slower than the simple V0.4/V0.5 controls (roughly 0.8–1.0 ms per full stream here vs 0.3–0.5 ms), and source IDs are given to it. This is a narrow synthetic memory result, not a broad baseline or language-model win.

## Limits

This synthetic benchmark gives explicit source identity and a favorable source-generation pattern. It deliberately includes two independent reports for true changes and only one recurring source for persistent false reports, and adds a two-source collusion condition that alternates two identities on the same false value. It does not establish that source IDs can be inferred from raw text, that real sources remain stationary, or that reputation resists collusion. Scores are conditional on this metadata being available.

## Reproduction

Run `python scripts/run_m03_source_pattern_transfer_v07.py` and render its SVG with `python scripts/plot_m03_source_pattern_transfer.py --raw results/raw/M03-SOURCE-PATTERN-TRANSFER-V07_V01.json`.
