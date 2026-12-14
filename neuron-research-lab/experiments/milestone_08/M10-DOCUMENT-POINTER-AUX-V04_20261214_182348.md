# M10-DOCUMENT-POINTER-AUX-V04

- **Question:** Can auxiliary vocabulary loss repair pointer V02's held-out text-NLL regression while preserving exact source-byte copying?
- **Hypothesis:** Combining pointer-mixture answer loss with raw byte-softmax answer loss trains the copy gate and shared language trunk together; weight 1.0 balances both objectives.
- **Protocol:** five fresh paired seeds `[82301, 82303, 82307, 82309, 82313]`; Tiny Shakespeare chronological 90/10; 64-unit GRU, same 180 QA+text paired iterations, AdamW, gradient clip 1.0. Pointer QA objective is `L_mix + 1.00 * L_vocab`; both routes then receive the same corpus next-byte update. Four train and two held-out question forms; 13 training-seen speakers / 26 repeated evaluation rows. Training-only memory and deterministic literal-copy reference. Same parameter count across routes.
- **Coverage:** 13 known speaker labels (552 tagged tail lines); 26 cold-start labels (365 lines). Payload bytes: 10,482.
- **Environment:** `{"python": "3.11.18", "torch": "2.15.0+cpu", "numpy": "2.4.6", "platform": "Windows-10-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "threads": 4, "device": "CPU"}`.

## Results (mean ± sample SD across five seeds)

| Route | Exact free-running answer | Teacher-forced answer NLL | Held-out text NLL | Train seconds | Generation seconds/query* | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | 0.00 ± 0.00% | 2.2862 ± 0.0134 | 2.4172 ± 0.0158 | 21.52 ± 1.20 | 1.4058 ± 0.0240 | 344381850 ± 1192550 | 58,113 |
| Pointer + vocab auxiliary | 100.00 ± 0.00% | 0.0070 ± 0.0016 | 2.4330 ± 0.0215 | 24.78 ± 0.31 | 0.1901 ± 0.0077 | 364957696 ± 3831754 | 58,113 |

Paired exact gain: **+100.00 ± 0.00 pp**, positive 5/5. Paired answer-NLL gain: **+2.2793 ± 0.0131 nats/byte** (positive means lower pointer loss). Paired held-out text NLL change: **+0.0158 ± 0.0107** (positive is worse).

*Seconds/query is affected by no-memory generation reaching the byte cap; do not treat it as matched-throughput evidence.

## Interpretation / decision

This evaluates a source-copying interface with explicit speaker IDs, not learned extraction, open-ended prose, or noisy retrieval. The known-speaker set has 13 unique keys. Keep this objective only if exact generation remains high and held-out byte loss approaches the matched no-memory route. A positive result is a component-level gain, not an LLM breakthrough. Roadmap remains 42.0% complete; 58.0% remains.

## Artifacts

- Raw: `results/raw/M10-DOCUMENT-POINTER-AUX-V04_20261214_182348.json`
- Runner/config: `scripts/run_m10_document_pointer_aux_v04.py`, `experiment_configs/m10_document_pointer_aux_v04.json`
- Leaderboard: `results/leaderboard/m10_document_pointer_aux_v04.csv`
