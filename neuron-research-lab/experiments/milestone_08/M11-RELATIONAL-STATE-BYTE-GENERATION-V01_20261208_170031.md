# M11-RELATIONAL-STATE-BYTE-GENERATION-V01 — generation from relational state

Five paired seeds; parser field accuracy 37.92%. No answer-byte hints are provided. Retrieved value ID is represented only through a learned embedding added to the decoder initial state.

| Route | Exact generation | Similarity | Stop rate | Repetition stops | Retrieval | State B | Queries/s | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.00% ± 0.00 | 0.250 | 100.0% | 0.0 | nan% | 0 | 267 | 12.28 ± 0.00 |
| last_write | 1.39% ± 0.00 | 0.244 | 89.6% | 15.0 | 1.4% | 1736 | 216 | 12.22 ± 0.00 |
| brn_global | 1.39% ± 0.00 | 0.244 | 89.6% | 15.0 | 1.4% | 2370 | 235 | 12.22 ± 0.00 |
| brn_confidence | 1.39% ± 0.00 | 0.244 | 89.6% | 15.0 | 1.4% | 2370 | 234 | 12.22 ± 0.00 |
| edrn_v04_global | 1.39% ± 0.00 | 0.244 | 89.6% | 15.0 | 1.4% | 1426 | 223 | 12.22 ± 0.00 |
| edrn_v04_stability_confidence | 1.39% ± 0.00 | 0.244 | 89.6% | 15.0 | 1.4% | 1426 | 262 | 12.22 ± 0.00 |

EDRN stability-confidence minus EDRN-global: +0.00 ± 0.00 pp; positive on 0/5 seeds. EDRN minus BRN-confidence: +0.00 ± 0.00 pp; positive on 0/5.
Predeclared EDRN-global gate: **False**. Repetition counts are rows halted early by the simple repeated-four-byte-suffix diagnostic; this diagnostic does not alter model tokens in scoring.

Results are synthetic short-answer composition from a learned relation-value embedding, not natural-language modeling. The value identity is still an explicit conditioning signal, but its byte spelling is not supplied. Process and model costs are recorded in raw results.

![M11 exact generation comparison.](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V01_20261208_170031.svg)

## Reproduction

- Config: experiment_configs\m11_relational_state_generation_v01.json
- Runner: scripts/run_m11_relational_state_generation_v01.py
- Raw results: results/raw/M11-RELATIONAL-STATE-BYTE-GENERATION-V01_20261208_170031.json
- Plot: results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V01_20261208_170031.svg