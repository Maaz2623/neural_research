# M03-STALE-CONFIRMATION-IDENTIFIABILITY-V01 — delayed-confirmation identifiability limit

- **Question:** Can a memory distinguish a valid delayed revision from a stale false confirmation when all observations are identical?
- **Design:** five seeds. Both worlds have the same initial values, four rounds of source reliability evidence, an untrusted candidate report, 3,072 unrelated truthful events, and the same matching confirmation from a trusted source. Only the hidden target differs: in the valid world the candidate is true; in the stale world the stable value remains true.
- **Models:** last-write, EDRN V0.5, V0.8, V1.0 with 512/2,048/4,096 global windows, and V1.1 per-fact age.

## Results

| Model | Valid-world accuracy | Stale-world accuracy | Balanced accuracy | Estimated state bytes |
|---|---:|---:|---:|---:|
| last_write | 1.000 | 0.000 | 0.500 | 1088 |
| edrn_v05 | 1.000 | 0.000 | 0.500 | 450 |
| edrn_v08 | 1.000 | 0.000 | 0.500 | 1481 |
| edrn_v10_512 | 0.000 | 1.000 | 0.500 | 1481 |
| edrn_v10_2048 | 0.000 | 1.000 | 0.500 | 1481 |
| edrn_v10_4096 | 1.000 | 0.000 | 0.500 | 1481 |
| edrn_v11_per_fact | 1.000 | 0.000 | 0.500 | 1705 |

![Paired-world outcomes](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-STALE-CONFIRMATION-IDENTIFIABILITY-V01_V01.svg)

Every model receives the same events in both worlds, and each model's predictions are identical between paired worlds on all five seeds. The maximum possible accuracy on an equal mixture of these opposite labels is 50%; this is an information limit, not a training or architecture defect.

## Interpretation and next step

V1.1's long-delay behavior selects the candidate after corroboration; that is correct in the valid world and wrong in the stale world. A short global window favors the stable fact after long gaps, reversing which world is correct. No rule can guarantee both outcomes from these observations alone. A system must receive extra information (for example, a timestamp/freshness policy, independent source evidence, or an explicit revision context) or accept a measurable latency/error tradeoff.

This falsifies the broad hypothesis that per-fact age alone solves stale-candidate risk. Retain V1.1 as an evidence-window mechanism only. Next milestone should add an explicit freshness/revision cue to the task and test whether a learned or local rule uses it without oracle labels; then integrate the validated mechanism into the continual byte-LM study. This is synthetic relational memory, not a language-model result.

Raw records: `results/raw/M03-STALE-CONFIRMATION-IDENTIFIABILITY-V01_V01.json`. Reproduce with `.venv\Scripts\python.exe scripts/run_m03_stale_confirmation_identifiability_v01.py`.
