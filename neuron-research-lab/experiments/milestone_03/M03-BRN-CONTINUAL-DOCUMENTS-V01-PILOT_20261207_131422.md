# M03-BRN-CONTINUAL-DOCUMENTS-V01-PILOT — continual learning over sequential relational documents

- **Research question:** Across a sequence of noisy relational documents, can sparse BRN maintain unchanged facts while updating confirmed revisions, and does online noise adaptation help over a fixed Bayesian memory?
- **Hypothesis:** The adaptive-noise BRN V0.11 will improve late-document exact recall over fixed-noise BRN V0.10 when documents contain 10% one-off contradictory observations and 20% confirmed fact revisions, without reducing retention of facts that remain unchanged.
- **Predeclared gate:** Across five paired fresh seeds, mean end-to-end query accuracy over documents 4-5 is at least 3 percentage points higher for BRN V0.11 than BRN V0.10, positive on at least 4/5 seeds, with mean observation parser field accuracy of at least 95%.
- **Seeds:** [63001]; same generated documents and parser outputs supplied to each memory condition per seed.
- **Protocol:** 5 documents over 144 relation keys; 20% of keys revised per document after the first; each true revision contains the previous assertion followed by two confirmations. 10% of keys/document receive a single contradictory noisy assertion. Parser predictions only are written to memories; gold tuples are scoring labels only.
- **Conditions:** last-write; fixed-noise BRN V0.10; adaptive-noise BRN V0.11; EDRN V0.3; packed EDRN V0.4.
- **Parser:** domain `experiment_configs/m09_brn_domain_b.json`; 256 controlled text examples, 1 epochs; one learned parser shared across all five memory conditions per seed.
- **Hardware/software:** CPU-only; PyTorch 2.15.0+cpu; 4 torch threads; Python 3.11.18 (main, Oct 26 2026, 14:08:50) [MSC v.1944 64 bit (AMD64)]; Windows-10-10.0.26300-SP0.

## Results by model

Late accuracy is averaged across documents 4–5. Stable retention measures keys never revised since document 1. Revision accuracy measures keys changed in that document.

| Model | Late query accuracy | Stable retention | Current-document revision accuracy | State bytes | Update s/doc | Read s/doc |
|---|---:|---:|---:|---:|---:|---:|
| brn_adaptive_v11 | 0.045 ± 0.000 | 0.039 ± 0.000 | 0.052 ± 0.000 | 2370 | 0.0016 | 0.0003 |
| brn_static_v10 | 0.045 ± 0.000 | 0.039 ± 0.000 | 0.052 ± 0.000 | 2370 | 0.0012 | 0.0003 |
| edrn_v03 | 0.056 ± 0.000 | 0.039 ± 0.000 | 0.069 ± 0.000 | 6974 | 0.0002 | 0.0002 |
| edrn_v04_packed | 0.056 ± 0.000 | 0.039 ± 0.000 | 0.069 ± 0.000 | 1426 | 0.0002 | 0.0002 |
| last_write | 0.045 ± 0.000 | 0.039 ± 0.000 | 0.052 ± 0.000 | 5450 | 0.0001 | 0.0002 |

![Query accuracy over six sequential documents.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-BRN-CONTINUAL-DOCUMENTS-V01-PILOT_20261207_131422.svg)

## Paired result

BRN V0.11 minus static BRN V0.10 on late-document query accuracy: **+0.00 ± 0.00 percentage points**, positive in 0/1 seeds. Mean observation parser exact-field accuracy: 32.03%. Preregistered gate met: **False**.

Results are memory-system comparisons using the same parser, generated stream, and query text. They do not establish language-model or neural-network architecture superiority. State bytes are implementation estimates; runtime was measured locally and is hardware-specific. Read/update timings exclude parser inference, which is shared. One-off noise is a controlled corruption process, and the documents remain synthetic.

## Reproduction

- Config: `experiment_configs/m03_brn_continual_documents_v01.json`
- Runner: `scripts/run_m03_brn_continual_documents_v01.py`
- Raw results: `results/raw/M03-BRN-CONTINUAL-DOCUMENTS-V01-PILOT_20261207_131422.json`
- Command: `.venv\Scripts\python.exe scripts\run_m03_brn_continual_documents_v01.py`
