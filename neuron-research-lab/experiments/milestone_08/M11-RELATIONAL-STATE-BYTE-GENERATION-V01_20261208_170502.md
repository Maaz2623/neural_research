# M11-RELATIONAL-STATE-BYTE-GENERATION-V01 — generation from relational state

Five paired seeds; parser field accuracy 99.95%. No answer-byte hints are provided. Retrieved value ID is represented only through a learned embedding added to the decoder initial state.

| Route | Exact generation | Similarity | Stop rate | Repetition stops | Retrieval | State B | Queries/s | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.00% ± 0.00 | 0.263 | 100.0% | 0.0 | — | 0 | 222 | 12.38 ± 0.09 |
| last_write | 0.00% ± 0.00 | 0.252 | 95.7% | 21.2 | 61.0% | 17847 | 215 | 12.34 ± 0.10 |
| brn_global | 0.00% ± 0.00 | 0.259 | 96.2% | 20.0 | 65.3% | 2370 | 237 | 12.35 ± 0.10 |
| brn_confidence | 0.00% ± 0.00 | 0.258 | 96.4% | 22.8 | 65.3% | 2370 | 232 | 12.36 ± 0.10 |
| edrn_v04_global | 0.00% ± 0.00 | 0.251 | 96.5% | 19.4 | 54.0% | 1426 | 222 | 12.34 ± 0.09 |
| edrn_v04_stability_confidence | 0.00% ± 0.00 | 0.254 | 97.4% | 17.2 | 54.0% | 1426 | 226 | 12.35 ± 0.09 |

EDRN stability-confidence minus EDRN-global: +0.00 ± 0.00 pp; positive on 0/5 seeds. EDRN minus BRN-confidence: +0.00 ± 0.00 pp; positive on 0/5.
Predeclared EDRN-global gate: **False**. Repetition counts are rows halted early by the simple repeated-four-byte-suffix diagnostic; this diagnostic does not alter model tokens in scoring.

Results are synthetic short-answer composition from a learned relation-value embedding, not natural-language modeling. The value identity is still an explicit conditioning signal, but its byte spelling is not supplied. Process and model costs are recorded in raw results.

![M11 exact generation comparison.](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V01_20261208_170502.svg)

## Reproduction

- Config: experiment_configs\m11_relational_state_generation_v01.json
- Runner: scripts/run_m11_relational_state_generation_v01.py
- Raw results: results/raw/M11-RELATIONAL-STATE-BYTE-GENERATION-V01_20261208_170502.json
- Plot: results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V01_20261208_170502.svg