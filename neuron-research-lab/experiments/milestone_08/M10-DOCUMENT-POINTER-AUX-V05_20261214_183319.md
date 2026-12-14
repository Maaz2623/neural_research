# M10-DOCUMENT-POINTER-AUX-V05

- **Question:** Can auxiliary vocabulary loss repair pointer V02's held-out text-NLL regression while preserving exact source-byte copying?
- **Hypothesis:** Combining pointer-mixture answer loss with raw byte-softmax answer loss trains the copy gate and shared language trunk together; Doubling the raw byte-language auxiliary loss from V04 will recover held-out text NLL while preserving exact source-byte copying.
- **Protocol:** five fresh paired seeds `[82401, 82403, 82407, 82409, 82413]`; Tiny Shakespeare chronological 90/10; 64-unit GRU, same 180 QA+text paired iterations, AdamW, gradient clip 1.0. Pointer QA objective is `L_mix + 2.00 * L_vocab`; both routes then receive the same corpus next-byte update. Four train and two held-out question forms; 13 training-seen speakers / 26 repeated evaluation rows. Training-only memory and deterministic literal-copy reference. Same parameter count across routes.
- **Coverage:** 13 known speaker labels (552 tagged tail lines); 26 cold-start labels (365 lines). Payload bytes: 10,482.
- **Environment:** `{"python": "3.13.4", "torch": "2.15.0+cpu", "numpy": "2.3.0", "platform": "Windows-11-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "threads": 4, "device": "CPU"}`.

## Results (mean ± sample SD across five seeds)

| Route | Exact free-running answer | Teacher-forced answer NLL | Held-out text NLL | Train seconds | Generation seconds/query* | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | 0.00 ± 0.00% | 2.2858 ± 0.0267 | 2.4146 ± 0.0154 | 21.70 ± 1.65 | 1.3620 ± 0.1090 | 341311488 ± 2294109 | 58,113 |
| Pointer + vocab auxiliary | 100.00 ± 0.00% | 0.0076 ± 0.0010 | 2.4438 ± 0.0085 | 24.55 ± 0.94 | 0.1913 ± 0.0232 | 363049779 ± 2880374 | 58,113 |

Paired exact gain: **+100.00 ± 0.00 pp**, positive 5/5. Paired answer-NLL gain: **+2.2782 ± 0.0260 nats/byte** (positive means lower pointer loss). Paired held-out text NLL change: **+0.0292 ± 0.0081** (positive is worse).

*Seconds/query is affected by no-memory generation reaching the byte cap; do not treat it as matched-throughput evidence.

## Interpretation / decision

This evaluates a source-copying interface with explicit speaker IDs, not learned extraction, open-ended prose, or noisy retrieval. The known-speaker set has 13 unique keys. Keep this objective only if exact generation remains high and held-out byte loss approaches the matched no-memory route. A positive result is a component-level gain, not an LLM breakthrough. Roadmap remains 42.0% complete; 58.0% remains.

## Artifacts

- Raw: `results/raw/M10-DOCUMENT-POINTER-AUX-V05_20261214_183319.json`
- Runner/config: `scripts/run_m10_document_pointer_aux_v05.py`, `experiment_configs/m10_document_pointer_aux_v05.json`
- Leaderboard: `results/leaderboard/m10_document_pointer_aux_v05.csv`
