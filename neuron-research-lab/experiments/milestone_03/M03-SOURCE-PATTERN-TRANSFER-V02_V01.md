# M03-SOURCE-PATTERN-TRANSFER-V02 — source-pattern transfer

- **Question:** Can source-aware EDRN use provenance to separate one-off and persistent false reports from true revisions?
- **Seeds:** [8901, 8907, 8911, 8917, 8923]; six stages, 32 keys, 12 values; low/base/high revisions and recurring-noise conditions.
- **Protocol:** Full coverage, one report per key per stage except true revisions, which receive a second matching report from an independent source in the same stage. Baseline and ordinary reports are source 1; the first true-change report and one-off noise use unique source IDs; repeated false reports use source 2. Identical events are supplied to every model. Source IDs are visible, but trusted flags and noise labels are not.
- **Models:** Last-write, hard EDRN V0.4, oracle BRN V0.6, provenance EDRN V0.5, reputation EDRN V0.6, source-blind posterior EDRN V0.7.
- **Metrics:** Late-stage MAP accuracy, Brier, NLL, ECE, state, and update+query time; mean ± sample SD over five fresh seeds.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Results

| Scenario | Model | Accuracy | Brier ↓ | NLL ↓ | State bytes |
|---|---|---:|---:|---:|---:|
| low_change_independent_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| low_change_independent_noise | edrn_v04_hard | 0.996 ± 0.009 | 0.008 ± 0.019 | 0.12 ± 0.26 | 530 |
| low_change_independent_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.062 ± 0.009 | 0.10 ± 0.04 | 1753 |
| low_change_independent_noise | edrn_v05_provenance | 0.996 ± 0.009 | 0.008 ± 0.019 | 0.12 ± 0.26 | 738 |
| low_change_independent_noise | edrn_v06_reputation | 0.996 ± 0.009 | 0.008 ± 0.019 | 0.12 ± 0.26 | 6865 |
| low_change_independent_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.114 ± 0.006 | 0.25 ± 0.24 | 626 |
| base_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| base_change_independent_noise | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 530 |
| base_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.075 ± 0.002 | 0.10 ± 0.01 | 1753 |
| base_change_independent_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| base_change_independent_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 8521 |
| base_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.074 ± 0.000 | 0.09 ± 0.00 | 626 |
| high_change_independent_noise | last_write | 0.938 ± 0.000 | 0.125 ± 0.000 | 1.73 ± 0.00 | 4112 |
| high_change_independent_noise | edrn_v04_hard | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 530 |
| high_change_independent_noise | brn_v06_oracle | 0.938 ± 0.000 | 0.095 ± 0.001 | 0.13 ± 0.01 | 1753 |
| high_change_independent_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| high_change_independent_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 12487 |
| high_change_independent_noise | edrn_v07_blind | 0.938 ± 0.000 | 0.074 ± 0.000 | 0.09 ± 0.00 | 626 |
| base_change_recurring_noise | last_write | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 4112 |
| base_change_recurring_noise | edrn_v04_hard | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 530 |
| base_change_recurring_noise | brn_v06_oracle | 0.906 ± 0.000 | 0.188 ± 0.000 | 1.41 ± 0.00 | 1753 |
| base_change_recurring_noise | edrn_v05_provenance | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 738 |
| base_change_recurring_noise | edrn_v06_reputation | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.00 ± 0.00 | 6865 |
| base_change_recurring_noise | edrn_v07_blind | 0.906 ± 0.000 | 0.188 ± 0.000 | 2.59 ± 0.00 | 626 |

Per-seed/task data and source-reputation diagnostics: `results/raw/M03-SOURCE-PATTERN-TRANSFER-V02_V01.json`.

## Interpretation

With two-source confirmation on true changes, provenance EDRN V0.5 and reputation EDRN V0.6 improved over last-write in every condition. On the recurring-noise condition, both reached 100% late accuracy and zero Brier, versus last-write and source-blind EDRN V0.7 at 90.6% and Brier .188 (paired accuracy +.0938, Brier −.1875, 5/5 seeds). They also matched hard EDRN V0.4 on independent-noise schedules, where two-hit confirmation already solves the generated protocol. V0.5 used ~738 B vs ~4,112 B for last-write; V0.6 reputation added several KB and produced no score gain over V0.5.

This is a conditional result: true changes get two sources while recurring false reports use one identity. V0.1 showed that source-aware models do not update after an unconfirmed one-shot change; V0.2 intentionally supplies that confirmation. Source identity is given as metadata. The setup does not establish learned provenance, robustness to collusion, or real-world source reliability.

## Limits

This synthetic benchmark gives explicit source identity and a favorable source-generation pattern. It deliberately includes two independent reports for true changes and only one recurring source for persistent false reports. It does not establish that source IDs can be inferred from raw text, that real sources remain stationary, or that reputation resists collusion. Scores are conditional on this metadata being available.

## Reproduction

Run `python scripts/run_m03_source_pattern_transfer_v02.py` in the lab environment.
