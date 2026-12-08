# M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC — generation from relational state

Five paired seeds; parser field accuracy 99.94%. No answer-byte hints are provided. The persistent-context decoder concatenates a learned retrieved-value embedding to every recurrent byte input. No answer-byte hints are supplied. The edrn_oracle condition is a diagnostic upper bound: it receives the target value ID, not target bytes.

| Route | Exact generation | Similarity | Stop rate | Repetition stops | Retrieval | State B | Queries/s | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.00% ± 0.00 | 0.177 | 60.0% | 208.0 | — | 0 | 228 | 12.46 ± 0.33 |
| last_write | 12.52% ± 2.20 | 0.479 | 96.9% | 22.0 | 60.9% | 17844 | 260 | 11.28 ± 0.11 |
| brn_global | 15.58% ± 2.79 | 0.519 | 97.0% | 14.4 | 65.4% | 2370 | 253 | 11.25 ± 0.12 |
| brn_confidence | 12.34% ± 2.05 | 0.506 | 96.9% | 18.0 | 65.4% | 2370 | 250 | 11.38 ± 0.16 |
| edrn_v04_global | 8.36% ± 2.57 | 0.442 | 97.9% | 17.8 | 55.6% | 1426 | 261 | 11.26 ± 0.10 |
| edrn_v04_stability_confidence | 7.27% ± 1.28 | 0.444 | 98.3% | 7.2 | 55.6% | 1426 | 238 | 11.38 ± 0.16 |
| edrn_oracle | 83.26% ± 4.15 | 0.943 | 97.6% | 10.6 | 100.0% | 1426 | 228 | 10.93 ± 0.12 |

EDRN stability-confidence minus EDRN-global: -1.09 ± 2.18 pp; positive on 2/5 seeds. EDRN stability-confidence minus BRN-confidence: -5.07 ± 1.43 pp; positive on 0/5. The oracle diagnostic achieved 83.26% ± 4.15% exact answers (100% correct value IDs), versus 7.27% ± 1.28% for EDRN stability-confidence with its actual retrieval (55.63% ± 2.13% retrieval accuracy). This isolates a major retrieval bottleneck; the oracle is not a deployable system or fair baseline.
Predeclared EDRN-global gate: **False**. Repetition counts are rows halted early by the simple repeated-four-byte-suffix diagnostic; this diagnostic does not alter model tokens in scoring.

Results are synthetic short-answer composition from a learned relation-value embedding, not natural-language modeling. The value identity is still an explicit conditioning signal, but its byte spelling is not supplied. Process and model costs are recorded in raw results.

![M11 exact generation comparison.](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC_20261208_180058.svg)

## Reproduction

- Config: experiment_configs\m11_relational_state_generation_v03_oracle.json
- Runner: scripts/run_m11_relational_state_generation_v03_oracle.py
- Raw results: results/raw/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC_20261208_180058.json
- Plot: results/plots/M11-RELATIONAL-STATE-BYTE-GENERATION-V03-ORACLE-DIAGNOSTIC_20261208_180058.svg