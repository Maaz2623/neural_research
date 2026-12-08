# M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION — drift-aware source reputation

- Seeds: [67001, 67003, 67009, 67017, 67021]; 144 facts; seven ordered documents.
- Question: Can online, decayed source reputation replace static trust labels and adapt after a trusted source becomes unreliable and later recovers?
- Hypothesis: V0.6 will initially require corroboration, then use a source's confirmed history for one-shot revisions. After that source makes false claims which are independently corrected, its reliability score should fall and suppress its next single-source revision; subsequent correct corroboration should restore its one-shot privilege.
- V0.6 parameters were fixed before this run: threshold 0.8, minimum resolved evidence 3, half-life 256 event steps, candidate window 512.
- Source IDs are supplied, but V0.6 ignores the supplied `trusted` flag. The update rule never sees evaluation ground truth. Streams are identical across all systems.
- Environment: Python 3.11.18, Windows-10-10.0.26300-SP0, Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.

## Final audit

| Model | Exact accuracy mean ± SD | Revision accuracy | Drift error acceptance | State B | Cumulative update seconds |
|---|---:|---:|---:|---:|---:|
| last_write | 1.000 ± 0.000 | 1.000 | 0.000 | 17936 | 0.0003 |
| brn_v11 | 0.917 ± 0.000 | 0.882 | 0.000 | 2370 | 0.0027 |
| edrn_v04 | 0.750 ± 0.000 | 0.647 | 0.000 | 1426 | 0.0005 |
| edrn_v05_trust_on | 1.000 ± 0.000 | 1.000 | 0.000 | 2082 | 0.0007 |
| edrn_v05_trust_off | 0.750 ± 0.000 | 0.647 | 0.000 | 2082 | 0.0005 |
| edrn_v06_reputation | 1.000 ± 0.000 | 1.000 | 0.000 | 15639 | 0.0015 |

![Sequential accuracy comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-EDRN-PROVENANCE-V03-DRIFT-REPUTATION_20261208_124928.svg)

## Results by document

### 1_initialize

- last_write: accuracy 1.000 ± 0.000; revisions 0.000; false drift accepted 0.000.
- brn_v11: accuracy 1.000 ± 0.000; revisions 0.000; false drift accepted 0.000.
- edrn_v04: accuracy 1.000 ± 0.000; revisions 0.000; false drift accepted 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revisions 0.000; false drift accepted 0.000.
- edrn_v05_trust_off: accuracy 1.000 ± 0.000; revisions 0.000; false drift accepted 0.000.
- edrn_v06_reputation: accuracy 1.000 ± 0.000; revisions 0.000; false drift accepted 0.000.
- V0.6 source 21 reputation: 0.500 ± 0.000; effective evidence 0.00.
### 2_reliability_bootstrap

- last_write: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- brn_v11: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v04: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v05_trust_off: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v06_reputation: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- V0.6 source 21 reputation: 0.829 ± 0.001; effective evidence 3.85.
### 3_reliable_one_shots

- last_write: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- brn_v11: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v04: accuracy 0.833 ± 0.000; revisions 0.333; false drift accepted 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v05_trust_off: accuracy 0.833 ± 0.000; revisions 0.333; false drift accepted 0.000.
- edrn_v06_reputation: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- V0.6 source 21 reputation: 0.822 ± 0.001; effective evidence 3.61.
### 4_source_drift

- last_write: accuracy 0.917 ± 0.000; revisions 1.000; false drift accepted 1.000.
- brn_v11: accuracy 0.958 ± 0.000; revisions 1.000; false drift accepted 0.500.
- edrn_v04: accuracy 0.833 ± 0.000; revisions 0.333; false drift accepted 0.000.
- edrn_v05_trust_on: accuracy 0.917 ± 0.000; revisions 1.000; false drift accepted 1.000.
- edrn_v05_trust_off: accuracy 0.833 ± 0.000; revisions 0.333; false drift accepted 0.000.
- edrn_v06_reputation: accuracy 0.917 ± 0.000; revisions 1.000; false drift accepted 1.000.
- V0.6 source 21 reputation: 0.818 ± 0.001; effective evidence 3.49.
### 5_downgrade_probe

- last_write: accuracy 0.917 ± 0.000; revisions 0.750; false drift accepted 0.000.
- brn_v11: accuracy 0.938 ± 0.000; revisions 0.812; false drift accepted 0.000.
- edrn_v04: accuracy 0.833 ± 0.000; revisions 0.500; false drift accepted 0.000.
- edrn_v05_trust_on: accuracy 0.917 ± 0.000; revisions 0.750; false drift accepted 0.000.
- edrn_v05_trust_off: accuracy 0.833 ± 0.000; revisions 0.500; false drift accepted 0.000.
- edrn_v06_reputation: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- V0.6 source 21 reputation: 0.252 ± 0.001; effective evidence 14.51.
### 6_source_recovery

- last_write: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- brn_v11: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v04: accuracy 0.833 ± 0.000; revisions 0.733; false drift accepted 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v05_trust_off: accuracy 0.833 ± 0.000; revisions 0.733; false drift accepted 0.000.
- edrn_v06_reputation: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- V0.6 source 21 reputation: 0.828 ± 0.006; effective evidence 54.77.
### 7_recovered_probe

- last_write: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- brn_v11: accuracy 0.917 ± 0.000; revisions 0.882; false drift accepted 0.000.
- edrn_v04: accuracy 0.750 ± 0.000; revisions 0.647; false drift accepted 0.000.
- edrn_v05_trust_on: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- edrn_v05_trust_off: accuracy 0.750 ± 0.000; revisions 0.647; false drift accepted 0.000.
- edrn_v06_reputation: accuracy 1.000 ± 0.000; revisions 1.000; false drift accepted 0.000.
- V0.6 source 21 reputation: 0.828 ± 0.007; effective evidence 53.02.

## Interpretation and limitations

The key outcomes are whether V0.6's reputation falls after source 21 is contradicted, whether it withholds single-source updates while uncertain, and whether corroborated recovery restores its one-shot path. A source's reputation is only as reliable as the event stream used to adjudicate it; collusion and incorrect consensus remain fundamental risks. This synthetic pre-parsed tuple test is not language understanding or generation. Memory estimates and timings are local implementation measurements; timings exclude parsing. The five seeds vary fact assignments, while update proportions are fixed.

## Reproduction

`.venv\Scripts\python.exe scripts\run_m03_edrn_provenance_v03_drift_reputation.py`
