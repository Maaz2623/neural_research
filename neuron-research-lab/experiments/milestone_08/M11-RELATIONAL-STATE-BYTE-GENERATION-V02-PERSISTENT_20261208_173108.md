# M11-RELATIONAL-STATE-BYTE-GENERATION-V02-PERSISTENT — generation from relational state

Five paired seeds; parser field accuracy 99.98%. No answer-byte hints are provided. Retrieved value ID is represented only through a learned embedding concatenated to each recurrent byte input, keeping the relational context available at every decoding step.

| Route | Exact generation | Similarity | Stop rate | Repetition stops | Retrieval | State B | Queries/s | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.00% ± 0.00 | 0.247 | 100.0% | 0.0 | — | 0 | 204 | 12.42 ± 0.24 |
| last_write | 12.57% ± 3.35 | 0.486 | 98.0% | 7.0 | 60.0% | 17862 | 198 | 11.46 ± 0.14 |
| brn_global | 16.71% ± 4.93 | 0.540 | 97.6% | 14.8 | 65.1% | 2370 | 214 | 11.45 ± 0.12 |
| brn_confidence | 14.79% ± 4.50 | 0.519 | 98.9% | 4.4 | 65.1% | 2370 | 214 | 11.59 ± 0.12 |
| edrn_v04_global | 8.22% ± 3.22 | 0.431 | 97.1% | 15.8 | 55.2% | 1426 | 239 | 11.45 ± 0.14 |
| edrn_v04_stability_confidence | 9.33% ± 2.83 | 0.444 | 98.2% | 10.8 | 55.2% | 1426 | 239 | 11.56 ± 0.14 |

EDRN stability-confidence minus EDRN-global: +1.11 ± 0.95 pp; positive on 4/5 seeds. EDRN minus BRN-confidence: -5.46 ± 4.01 pp; positive on 0/5.
Predeclared EDRN-global gate: **False**. Repetition counts are rows halted early by the simple repeated-four-byte-suffix diagnostic; this diagnostic does not alter model tokens in scoring.

Results are synthetic short-answer composition from a learned relation-value embedding, not natural-language modeling. The value identity is still an explicit conditioning signal, but its byte spelling is not supplied. Process and model costs are recorded in raw results.

![M11 exact generation comparison.](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V02-PERSISTENT_20261208_173108.svg)

## Reproduction

- Config: experiment_configs\m11_relational_state_generation_v02.json
- Runner: scripts/run_m11_relational_state_generation_v02.py
- Raw results: results/raw/M11-RELATIONAL-STATE-BYTE-GENERATION-V02-PERSISTENT_20261208_173108.json
- Plot: results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V02-PERSISTENT_20261208_173108.svg