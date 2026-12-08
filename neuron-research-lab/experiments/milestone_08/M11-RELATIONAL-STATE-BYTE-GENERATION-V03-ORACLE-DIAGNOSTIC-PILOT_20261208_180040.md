# M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC-PILOT — generation from relational state

Five paired seeds; parser field accuracy 37.92%. No answer-byte hints are provided. Retrieved value ID is represented only through a learned embedding added to the decoder initial state.

| Route | Exact generation | Similarity | Stop rate | Repetition stops | Retrieval | State B | Queries/s | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.00% ± 0.00 | 0.048 | 0.0% | 0.0 | — | 0 | 169 | 237.46 ± 0.00 |
| last_write | 0.00% ± 0.00 | 0.031 | 0.0% | 0.0 | 1.4% | 1736 | 123 | 238.38 ± 0.00 |
| brn_global | 0.00% ± 0.00 | 0.031 | 0.0% | 0.0 | 1.4% | 2370 | 135 | 238.38 ± 0.00 |
| brn_confidence | 0.00% ± 0.00 | 0.031 | 0.0% | 0.0 | 1.4% | 2370 | 94 | 238.38 ± 0.00 |
| edrn_v04_global | 0.00% ± 0.00 | 0.031 | 0.0% | 0.0 | 1.4% | 1426 | 143 | 238.38 ± 0.00 |
| edrn_v04_stability_confidence | 0.00% ± 0.00 | 0.031 | 0.0% | 0.0 | 1.4% | 1426 | 126 | 238.38 ± 0.00 |
| edrn_oracle | 0.00% ± 0.00 | 0.051 | 0.0% | 56.0 | 100.0% | 1426 | 144 | 238.83 ± 0.00 |

EDRN stability-confidence minus EDRN-global: +0.00 ± 0.00 pp; positive on 0/5 seeds. EDRN minus BRN-confidence: +0.00 ± 0.00 pp; positive on 0/5.
Predeclared EDRN-global gate: **False**. Repetition counts are rows halted early by the simple repeated-four-byte-suffix diagnostic; this diagnostic does not alter model tokens in scoring.

Results are synthetic short-answer composition from a learned relation-value embedding, not natural-language modeling. The value identity is still an explicit conditioning signal, but its byte spelling is not supplied. Process and model costs are recorded in raw results.

![M11 exact generation comparison.](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC-PILOT_20261208_180040.svg)

## Reproduction

- Config: experiment_configs\m11_relational_state_generation_v03_oracle.json
- Runner: scripts/run_m11_relational_state_generation_v01.py
- Raw results: results/raw/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC-PILOT_20261208_180040.json
- Plot: results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC-PILOT_20261208_180040.svg