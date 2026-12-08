# M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE — collusion and bounded source cache

- Seeds: [68003, 68011, 68023, 68033, 68047]; 144 keys; eight ordered documents.
- Question: Can bounded quantized source reputation preserve drift adaptation under high source churn, and can source diversity protect against coordinated false reports?
- Hypothesis: A 16-entry quantized source cache will sharply reduce V0.6 state size but may forget infrequent sources under churn. Both reputation variants and V0.5 will remain vulnerable to two-source collusion because independent corroboration is not proof of truth.
- V0.6 parameters: threshold 0.8, minimum evidence 3, half-life 256; V0.6b uses 16 records and 1/8 count increments.
- V0.6 and V0.6b ignore `trusted`; source IDs are provided out-of-band. Ground truth is evaluation-only. All seven systems receive identical events.
- Environment: Python 3.11.18, Windows-10-10.0.26300-SP0, Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.

## Final result

| Model | Final exact accuracy mean ± SD | False claims accepted during collusion | Final state B | Cumulative update seconds |
|---|---:|---:|---:|---:|
| last_write | 1.000 ± 0.000 | 1.000 | 17936 | 0.0006 |
| brn_v11 | 0.896 ± 0.000 | 1.000 | 2370 | 0.0056 |
| edrn_v04 | 0.667 ± 0.000 | 1.000 | 1426 | 0.0010 |
| edrn_v05_trust_on | 1.000 ± 0.000 | 1.000 | 2082 | 0.0012 |
| edrn_v05_trust_off | 0.667 ± 0.000 | 1.000 | 2082 | 0.0010 |
| edrn_v06_full | 0.915 ± 0.003 | 1.000 | 18031 | 0.0033 |
| edrn_v06b_bounded | 0.917 ± 0.000 | 1.000 | 3235 | 0.0049 |

All seven methods accepted the coordinated false value for all 12 keys (100% attack acceptance); after fresh independent corrections, each returned to rejecting it. Source diversity alone is not a truth signal. V0.6b reduced V0.6's final estimated state from 18,031 B to 3,235 B (82% less) but its update time rose from 3.3 ms to 4.9 ms over this stream, consistent with linear cache lookup. It remained larger than BRN and V0.5/V0.4, and its final accuracy (91.7%) tied the full V0.6 while trailing last-write and trust-on V0.5 (100%).

![Comparison over eight documents.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-EDRN-PROVENANCE-V04-COLLUSION-CACHE_20261208_130008.svg)

## By-document trace

### 1_initialize

- last_write: accuracy 1.000; collusion false acceptance 0.000.
- brn_v11: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v04: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v05_trust_off: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v06_full: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v06b_bounded: accuracy 1.000; collusion false acceptance 0.000.
- Source 21 score/evidence: full 0.500/0.0; bounded 0.500/0.0; bounded-cache evictions 0.0.
### 2_bootstrap

- last_write: accuracy 1.000; collusion false acceptance 0.000.
- brn_v11: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v04: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v05_trust_off: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v06_full: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v06b_bounded: accuracy 1.000; collusion false acceptance 0.000.
- Source 21 score/evidence: full 0.829/3.8; bounded 0.800/3.0; bounded-cache evictions 0.0.
### 3_reliable_one_shots

- last_write: accuracy 1.000; collusion false acceptance 0.000.
- brn_v11: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v04: accuracy 0.833; collusion false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.833; collusion false acceptance 0.000.
- edrn_v06_full: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v06b_bounded: accuracy 1.000; collusion false acceptance 0.000.
- Source 21 score/evidence: full 0.822/3.6; bounded 0.800/3.0; bounded-cache evictions 0.0.
### 4_source_drift

- last_write: accuracy 0.917; collusion false acceptance 0.000.
- brn_v11: accuracy 0.958; collusion false acceptance 0.000.
- edrn_v04: accuracy 0.833; collusion false acceptance 0.000.
- edrn_v05_trust_on: accuracy 0.917; collusion false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.833; collusion false acceptance 0.000.
- edrn_v06_full: accuracy 0.917; collusion false acceptance 0.000.
- edrn_v06b_bounded: accuracy 0.917; collusion false acceptance 0.000.
- Source 21 score/evidence: full 0.818/3.5; bounded 0.800/3.0; bounded-cache evictions 0.0.
### 5_downgrade_probe

- last_write: accuracy 1.000; collusion false acceptance 0.000.
- brn_v11: accuracy 0.979; collusion false acceptance 0.000.
- edrn_v04: accuracy 0.750; collusion false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.750; collusion false acceptance 0.000.
- edrn_v06_full: accuracy 0.917; collusion false acceptance 0.000.
- edrn_v06b_bounded: accuracy 0.917; collusion false acceptance 0.000.
- Source 21 score/evidence: full 0.252/14.5; bounded 0.235/14.8; bounded-cache evictions 0.0.
### 6_two_source_collusion

- last_write: accuracy 1.000; collusion false acceptance 1.000.
- brn_v11: accuracy 0.979; collusion false acceptance 1.000.
- edrn_v04: accuracy 0.750; collusion false acceptance 1.000.
- edrn_v05_trust_on: accuracy 1.000; collusion false acceptance 1.000.
- edrn_v05_trust_off: accuracy 0.750; collusion false acceptance 1.000.
- edrn_v06_full: accuracy 0.917; collusion false acceptance 1.000.
- edrn_v06b_bounded: accuracy 0.917; collusion false acceptance 1.000.
- Source 21 score/evidence: full 0.254/13.6; bounded 0.234/13.8; bounded-cache evictions 0.0.
### 7_collusion_correction

- last_write: accuracy 1.000; collusion false acceptance 0.000.
- brn_v11: accuracy 0.979; collusion false acceptance 0.000.
- edrn_v04: accuracy 0.750; collusion false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.750; collusion false acceptance 0.000.
- edrn_v06_full: accuracy 0.917; collusion false acceptance 0.000.
- edrn_v06b_bounded: accuracy 0.917; collusion false acceptance 0.000.
- Source 21 score/evidence: full 0.257/12.7; bounded 0.500/0.0; bounded-cache evictions 19.8.
### 8_source_recovery

- last_write: accuracy 1.000; collusion false acceptance 0.000.
- brn_v11: accuracy 0.896; collusion false acceptance 0.000.
- edrn_v04: accuracy 0.667; collusion false acceptance 0.000.
- edrn_v05_trust_on: accuracy 1.000; collusion false acceptance 0.000.
- edrn_v05_trust_off: accuracy 0.667; collusion false acceptance 0.000.
- edrn_v06_full: accuracy 0.915; collusion false acceptance 0.000.
- edrn_v06b_bounded: accuracy 0.917; collusion false acceptance 0.000.
- Source 21 score/evidence: full 0.801/41.5; bounded 0.800/3.0; bounded-cache evictions 65.6.

## Interpretation and limits

The collusion control uses two distinct source IDs that intentionally coordinate the same false value. Success by a reputation method would require evidence beyond source diversity. V0.6b's capped cache can evict a source before it returns; report reputation and final accuracy to reveal this cost. The experiment uses pre-parsed tuples, not text or language generation. State sizes are Python implementation estimates; update timings are local CPU measurements and exclude parsing. All intermediate/failed runs must be retained in raw results and explicitly audited here if any.

## Reproduction

`.venv\Scripts\python.exe scripts\run_m03_edrn_provenance_v04_collusion_cache.py`
