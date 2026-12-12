# M03-SOURCE-RELIABILITY-REVERSAL-V03 — source reliability reversal

- **Question:** Can source reputation adapt after a trusted source becomes unreliable?
- **Design:** Five fresh seeds, reversal at stage 3 or 5, 32 facts, six stages. Sources 1 and 2 each own half the initial facts and receive three pre-shift stages of correct reports. After reversal, source 1 reports a persistent false value for 25% of facts; source 2 immediately reports truth. Forecasts are measured after each report to expose transient commits and recovery.
- **Methods:** Last-write, fixed-rate BRN, EDRN V0.4/V0.5/V0.6/V0.7 blind/V0.7 gate/V0.8 compact gate/V0.9 outcome gate/V1.0 order-invariant. Source IDs are visible; noise/reversal labels are not.
- **Metrics:** Accuracy after the source-1 report and after the source-2 correction; Brier, NLL, ECE, state and total update/query time. Means ± sample SD across five seeds.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Results

| Shift stage | Model | Corrupted-key accuracy after source 1 | Corrupted-key accuracy after source 2 | Brier after source 1 | State bytes | Seconds/stream |
|---:|---|---:|---:|---:|---:|---:|
| 3 | last_write | 0.000 | 1.000 | 2.000 | 4112 | 0.0008 |
| 3 | brn_v06_fixed | 0.000 | 1.000 | 1.278 | 1753 | 0.0092 |
| 3 | edrn_v04_hard | 1.000 | 1.000 | 0.000 | 530 | 0.0013 |
| 3 | edrn_v05_provenance | 1.000 | 1.000 | 0.000 | 738 | 0.0014 |
| 3 | edrn_v06_reputation | 1.000 | 1.000 | 0.000 | 1505 | 0.0017 |
| 3 | edrn_v07_blind | 0.000 | 1.000 | 1.183 | 626 | 0.0014 |
| 3 | edrn_v07_gate | 0.000 | 1.000 | 2.000 | 1505 | 0.0026 |
| 3 | edrn_v08_gate | 0.000 | 1.000 | 2.000 | 1841 | 0.0037 |
| 3 | edrn_v09_outcome_gate | 1.000 | 1.000 | 0.000 | 1841 | 0.0030 |
| 3 | edrn_v10_order_invariant | 1.000 | 1.000 | 0.000 | 1841 | 0.0026 |
| 5 | last_write | 0.000 | 1.000 | 2.000 | 4112 | 0.0010 |
| 5 | brn_v06_fixed | 0.000 | 1.000 | 1.078 | 1753 | 0.0113 |
| 5 | edrn_v04_hard | 1.000 | 1.000 | 0.000 | 530 | 0.0015 |
| 5 | edrn_v05_provenance | 1.000 | 1.000 | 0.000 | 738 | 0.0016 |
| 5 | edrn_v06_reputation | 1.000 | 1.000 | 0.000 | 1505 | 0.0018 |
| 5 | edrn_v07_blind | 0.000 | 1.000 | 1.183 | 626 | 0.0016 |
| 5 | edrn_v07_gate | 0.000 | 1.000 | 2.000 | 1505 | 0.0028 |
| 5 | edrn_v08_gate | 0.000 | 1.000 | 2.000 | 1841 | 0.0041 |
| 5 | edrn_v09_outcome_gate | 1.000 | 1.000 | 0.000 | 1841 | 0.0036 |
| 5 | edrn_v10_order_invariant | 1.000 | 1.000 | 0.000 | 1841 | 0.0032 |

Per-seed and per-event observations: `results/raw/M03-SOURCE-RELIABILITY-REVERSAL-V03_V01.json`.

## Interpretation

V1.0 preserved the stable correct value after source 1 became wrong and remained at 1.000 ± 0.000 corrupted-key accuracy after both reports, for both shift stages (five fresh seeds each). V0.9 had the same result on this protocol. V1.0 used an estimated 1,841 bytes and took about 2.6–3.2 ms per stream. This supports the source-reversal behavior, but V1.0 is not more accurate than V0.8/V0.9 here; its contribution is order-invariant transfer to the earlier randomized source-pattern schedule.

## Limits

This is a source-turnover stress test with explicit source IDs, a persistent known false subset, and fixed source ordering. It measures immediate trust failure and recovery on a synthetic key-value task; it does not show that source identity is inferable from natural text.

## Reproduction

Run `python scripts/run_m03_source_reliability_reversal_v03.py`.
