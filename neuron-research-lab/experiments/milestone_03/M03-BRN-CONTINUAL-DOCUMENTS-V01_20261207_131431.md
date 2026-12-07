# M03-BRN-CONTINUAL-DOCUMENTS-V01 — continual learning over sequential relational documents

- **Research question:** Across a sequence of noisy relational documents, can sparse BRN maintain unchanged facts while updating confirmed revisions, and does online noise adaptation help over a fixed Bayesian memory?
- **Hypothesis:** The adaptive-noise BRN V0.11 will improve late-document exact recall over fixed-noise BRN V0.10 when documents contain 10% one-off contradictory observations and 20% confirmed fact revisions, without reducing retention of facts that remain unchanged.
- **Predeclared gate:** Across five paired fresh seeds, mean end-to-end query accuracy over documents 4-5 is at least 3 percentage points higher for BRN V0.11 than BRN V0.10, positive on at least 4/5 seeds, with mean observation parser field accuracy of at least 95%.
- **Seeds:** [63001, 63007, 63013, 63019, 63029]; same generated documents and parser outputs supplied to each memory condition per seed.
- **Protocol:** 6 documents over 144 relation keys; 20% of keys revised per document after the first; each true revision contains the previous assertion followed by two confirmations. 10% of keys/document receive a single contradictory noisy assertion. Parser predictions only are written to memories; gold tuples are scoring labels only.
- **Conditions:** last-write; fixed-noise BRN V0.10; adaptive-noise BRN V0.11; EDRN V0.3; packed EDRN V0.4.
- **Parser:** domain `experiment_configs/m09_brn_domain_b.json`; 20,000 controlled text examples, 10 epochs; one learned parser shared across all five memory conditions per seed.
- **Hardware/software:** CPU-only; PyTorch 2.15.0+cpu; 4 torch threads; Python 3.11.18 (main, Oct 26 2026, 14:08:50) [MSC v.1944 64 bit (AMD64)]; Windows-10-10.0.26300-SP0.

## Results by model

Late accuracy is averaged across documents 4–5. Stable retention measures keys never revised since document 1. Revision accuracy measures keys changed in that document.

## Event-driven update rule

For each key, the packed EDRN stores stable value `m`, pending candidate `z`, and support count `c`. A first observation initializes `m`. If a new observation `x` equals `m`, clear pending evidence. If `x` differs from `m` and equals `z`, increment `c`; otherwise set `z=x` and `c=1`. Commit `m←z` when `c≥2` within the 24-event evidence window, then clear `z,c`. A single conflicting assertion is therefore held provisionally and cannot overwrite stable memory by itself.

| Model | Late query accuracy | Stable retention | Current-document revision accuracy | State bytes | Update s/doc | Read s/doc |
|---|---:|---:|---:|---:|---:|---:|
| brn_adaptive_v11 | 0.953 ± 0.008 | 0.937 ± 0.005 | 0.970 ± 0.022 | 2370 | 0.0021 | 0.0005 |
| brn_static_v10 | 0.953 ± 0.008 | 0.937 ± 0.005 | 0.970 ± 0.022 | 2370 | 0.0016 | 0.0004 |
| edrn_v03 | 0.967 ± 0.012 | 0.954 ± 0.020 | 0.979 ± 0.013 | 20532 | 0.0003 | 0.0003 |
| edrn_v04_packed | 0.967 ± 0.012 | 0.954 ± 0.020 | 0.979 ± 0.013 | 1426 | 0.0003 | 0.0003 |
| last_write | 0.953 ± 0.008 | 0.937 ± 0.005 | 0.970 ± 0.022 | 17936 | 0.0002 | 0.0002 |

![Query accuracy over six sequential documents.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.svg)

## Paired result

BRN V0.11 minus static BRN V0.10 on late-document query accuracy: **+0.00 ± 0.00 percentage points**, positive in 0/5 seeds. The preregistered gate was **not met**. Parser exact-field accuracy averaged 100.00%. V0.11's online noise estimate varied from 0.001 to 0.156, but its predicted answers matched V0.10 exactly in this run.

As a secondary comparison, packed EDRN V0.4 exceeded adaptive BRN by **+1.39 ± 1.37 percentage points** on late-document accuracy, positive in 4/5 seeds. It matched dictionary EDRN V0.3's accuracy while using 1426 B instead of 20532 B estimated state. The stream explicitly represents revisions as the old fact followed by two adjacent confirmations and isolated noise as one contradictory observation; this protocol aligns with EDRN's confirmation rule and may favor it. A follow-up should vary confirmation count, spacing, and revision format.

Results are memory-system comparisons using the same parser, generated stream, and query text. They do not establish language-model or neural-network architecture superiority. State bytes are implementation estimates; runtime was measured locally and is hardware-specific. Read/update timings exclude parser inference, which is shared. One-off noise is a controlled corruption process, and the documents remain synthetic.

## Reproduction

- Config: `experiment_configs/m03_brn_continual_documents_v01.json`
- Runner: `scripts/run_m03_brn_continual_documents_v01.py`
- Raw results: `results/raw/M03-BRN-CONTINUAL-DOCUMENTS-V01_20261207_131431.json`
- Command: `.venv\Scripts\python.exe scripts\run_m03_brn_continual_documents_v01.py`
