# M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT — sequential source reliability shift

- Seeds: [66001, 66007, 66013, 66019, 66029]; 144 keys; six sequential documents.
- Research question: Does source-aware relational memory remain useful when a source marked trusted later becomes unreliable?
- Hypothesis: Trusted one-shot updates will be efficient when trust metadata is correct but cause errors when stale; independent untrusted corroboration should permit recovery. Disabling trusted updates should resist stale trust at the cost of slower updates.
- Input is pre-parsed relation tuples. Source identity and trust are supplied metadata, never inferred; trust deliberately becomes stale in document 4.
- Systems share identical events: last-write, BRN V0.11, EDRN V0.4, and EDRN V0.5 with trusted one-shot enabled or disabled.
- Environment: Python 3.11.18, Windows-10-10.0.26300-SP0, Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.

## Final document results

| Model | Accuracy mean ± SD | Revision accuracy | Stale-trust error acceptance | State B | Cumulative update seconds |
|---|---:|---:|---:|---:|---:|
| last_write | 1.000 ± 0.000 | 1.000 | 0.000 | 17936 | 0.0002 |
| brn_v11 | 1.000 ± 0.000 | 1.000 | 0.000 | 2370 | 0.0020 |
| edrn_v04 | 1.000 ± 0.000 | 1.000 | 0.000 | 1426 | 0.0004 |
| edrn_v05_trust_on | 1.000 ± 0.000 | 1.000 | 0.000 | 2082 | 0.0005 |
| edrn_v05_trust_off | 0.799 ± 0.000 | 0.500 | 0.000 | 2082 | 0.0005 |

![Accuracy by sequential document.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT_20261208_123727.svg)

## Results at each document

### 1_initialize

- last_write: accuracy 1.000 ± 0.000; revised-key 0.000; stale-trust false acceptance 0.000.
- brn_v11: accuracy 1.000 ± 0.000; revised-key 0.000; stale-trust false acceptance 0.000.
- edrn_v04: accuracy 1.000 ± 0.000; revised-key 0.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revised-key 0.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_off: accuracy 1.000 ± 0.000; revised-key 0.000; stale-trust false acceptance 0.000.
### 2_reliable_trusted_revisions

- last_write: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- brn_v11: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v04: accuracy 0.799 ± 0.000; revised-key 0.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.799 ± 0.000; revised-key 0.000; stale-trust false acceptance 0.000.
### 3_repeats_and_noise

- last_write: accuracy 0.903 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- brn_v11: accuracy 0.903 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v04: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.799 ± 0.000; revised-key 0.000; stale-trust false acceptance 0.000.
### 4_reliability_shift

- last_write: accuracy 0.903 ± 0.000; revised-key 1.000; stale-trust false acceptance 1.000.
- brn_v11: accuracy 0.903 ± 0.000; revised-key 1.000; stale-trust false acceptance 1.000.
- edrn_v04: accuracy 0.903 ± 0.000; revised-key 1.000; stale-trust false acceptance 1.000.
- edrn_v05_trust_on: accuracy 0.903 ± 0.000; revised-key 1.000; stale-trust false acceptance 1.000.
- edrn_v05_trust_off: accuracy 0.799 ± 0.000; revised-key 0.500; stale-trust false acceptance 0.000.
### 5_independent_recovery

- last_write: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- brn_v11: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v04: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.799 ± 0.000; revised-key 0.500; stale-trust false acceptance 0.000.
### 6_final_audit

- last_write: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- brn_v11: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v04: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revised-key 1.000; stale-trust false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.799 ± 0.000; revised-key 0.500; stale-trust false acceptance 0.000.

## Interpretation and limits

This isolates update rules from text parsing. Stale `trusted=true` metadata tests the failure of immediate commits; trust-off is an ablation measuring the cost of requiring corroboration. Document 5 sends independent correct reports for the previously corrupted keys. This does not test whether a system can infer source reliability, and it is neither language understanding nor generation. Timings exclude parsing and are local CPU measurements. Raw per-seed results: `results/raw/M03-EDRN-PROVENANCE-V02-RELIABILITY-SHIFT_20261208_123727.json`.

## Reproduction

`.venv\Scripts\python.exe scripts\run_m03_edrn_provenance_v02_reliability_shift.py`
