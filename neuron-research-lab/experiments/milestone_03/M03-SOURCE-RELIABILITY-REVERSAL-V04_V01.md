# M03-SOURCE-RELIABILITY-REVERSAL-V04 — source reliability reversal

- **Question:** Can source reputation adapt after a trusted source becomes unreliable?
- **Design:** Five fresh seeds, reversal at stage 3 or 5, 32 facts, six stages. Sources 1 and 2 each own half the initial facts and receive three pre-shift stages of correct reports. After reversal, source 1 reports a persistent false value for 25% of facts; source 2 immediately reports truth. Forecasts are measured after each report to expose transient commits and recovery.
- **Methods:** Last-write, fixed-rate BRN, EDRN V0.4/V0.5/V0.6/V0.7 blind/V0.7 gate/V0.8 compact gate. Source IDs are visible; noise/reversal labels are not.
- **Metrics:** Accuracy after the source-1 report and after the source-2 correction; Brier, NLL, ECE, state and total update/query time. Means ± sample SD across five seeds.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Results

| Shift stage | Model | Accuracy after source 1 | Accuracy after source 2 | Brier after source 1 | State bytes | Seconds/stream |
|---:|---|---:|---:|---:|---:|---:|
| 3 | last_write | 0.000 | 1.000 | 2.000 | 4112 | 0.0008 |
| 3 | brn_v06_fixed | 0.000 | 1.000 | 1.278 | 1753 | 0.0096 |
| 3 | edrn_v04_hard | 1.000 | 1.000 | 0.000 | 530 | 0.0012 |
| 3 | edrn_v05_provenance | 1.000 | 1.000 | 0.000 | 738 | 0.0012 |
| 3 | edrn_v06_reputation | 1.000 | 1.000 | 0.000 | 1505 | 0.0016 |
| 3 | edrn_v07_blind | 0.000 | 1.000 | 1.183 | 626 | 0.0013 |
| 3 | edrn_v07_gate | 0.000 | 1.000 | 2.000 | 1505 | 0.0029 |
| 3 | edrn_v08_gate | 0.000 | 1.000 | 2.000 | 1841 | 0.0034 |
| 3 | edrn_v09_outcome_gate | 1.000 | 1.000 | 0.000 | 1841 | 0.0028 |
| 3 | edrn_v10_order_invariant | 1.000 | 1.000 | 0.000 | 1841 | 0.0030 |
| 3 | edrn_v11_per_fact | 1.000 | 1.000 | 0.000 | 2257 | 0.0033 |
| 5 | last_write | 0.000 | 1.000 | 2.000 | 4112 | 0.0008 |
| 5 | brn_v06_fixed | 0.000 | 1.000 | 1.078 | 1753 | 0.0092 |
| 5 | edrn_v04_hard | 1.000 | 1.000 | 0.000 | 530 | 0.0011 |
| 5 | edrn_v05_provenance | 1.000 | 1.000 | 0.000 | 738 | 0.0012 |
| 5 | edrn_v06_reputation | 1.000 | 1.000 | 0.000 | 1505 | 0.0014 |
| 5 | edrn_v07_blind | 0.000 | 1.000 | 1.183 | 626 | 0.0012 |
| 5 | edrn_v07_gate | 0.000 | 1.000 | 2.000 | 1505 | 0.0022 |
| 5 | edrn_v08_gate | 0.000 | 1.000 | 2.000 | 1841 | 0.0030 |
| 5 | edrn_v09_outcome_gate | 1.000 | 1.000 | 0.000 | 1841 | 0.0027 |
| 5 | edrn_v10_order_invariant | 1.000 | 1.000 | 0.000 | 1841 | 0.0028 |
| 5 | edrn_v11_per_fact | 1.000 | 1.000 | 0.000 | 2257 | 0.0032 |

Per-seed and per-event observations: `results/raw/M03-SOURCE-RELIABILITY-REVERSAL-V04_V01.json`.

![Corrupted-key accuracy across reliability reversal](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-SOURCE-RELIABILITY-REVERSAL-V04_V01.svg)

## V1.1 result

V1.1 retained 1.000 ± 0.000 corrupted-key accuracy after the false source report and after correction at both shift times (five fresh seeds each). V0.8 scored zero immediately after the false report, while V1.0 also retained 1.000. V1.1 state was 2,257 bytes vs 1,841 for V0.8/V1.0; stream time was 3.2–3.3 ms vs about 2.8–3.0 ms for V1.0. This fresh-seed run confirms V1.1 inherits the source-turnover behavior, but it does not improve on V1.0 for this test.

## Limits

This is a source-turnover stress test with explicit source IDs, a persistent known false subset, and fixed source ordering. It measures immediate trust failure and recovery on a synthetic key-value task; it does not show that source identity is inferable from natural text.

## Reproduction

Run `python scripts/run_m03_source_reliability_reversal_v04.py`.
