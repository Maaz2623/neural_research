# M10-DOCUMENT-POINTER-GENERATION-V02

- **Question:** Does a trainable copy/generate mixture convert training-document memory bytes into exact free-running answers, improving on the V01R1 additive hint?
- **Hypothesis:** A normalized mixture with a per-position gate can assign high probability to the retrieved byte while retaining a learned vocabulary distribution when memory is absent.
- **Protocol:** five fresh paired seeds `[82101, 82103, 82107, 82109, 82113]`; same 64-unit recurrent backbone and 180 paired iterations (one AdamW QA update plus one Tiny Shakespeare next-byte update per iteration, gradient clip 1.0). No-memory and pointer routes use the same expanded model parameterization. The pointer emits `log((1-p_copy)*p_vocab + p_copy*one_hot(memory_byte))`; `p_copy` is a sigmoid of the GRU output state and is trained by next-byte cross-entropy. Training-only speaker memory, chronological 90/10 split, four training question forms, two unseen test forms. Literal copy is a deterministic upper bound.
- **Coverage:** `13` known speaker labels / `552` tagged tail lines, plus `26` cold-start labels / `365` lines. Exact QA uses `26` repeated known-speaker prompt rows; cold-start roles have no retrieved payload.
- **Environment:** `{"python": "3.11.18", "torch": "2.15.0+cpu", "numpy": "2.4.6", "platform": "Windows-10-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "threads": 4, "device": "CPU"}`.

## Results (mean ± sample SD across seeds)

| Route | Exact free-running answer | Teacher-forced answer NLL | Held-out text NLL | Train s/seed | Generation s/query | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | 0.00 ± 0.00% | 2.2755 ± 0.0184 | 2.4183 ± 0.0207 | 21.32 ± 0.49 | 1.429777 ± 0.029193 | 342278963 ± 1713953 | 58,113 |
| Learned pointer | 100.00 ± 0.00% | 0.0047 ± 0.0005 | 2.4940 ± 0.0146 | 24.34 ± 1.11 | 0.197288 ± 0.009825 | 357903565 ± 2822185 | 58,113 |
| Literal copy | 100.00% | uncalibrated | not a language model | n/a | n/a | payload 10,482 bytes | 0 |

Paired exact gain, pointer minus no memory: **+100.00 ± 0.00 pp**, positive 5/5 seeds. Paired answer-NLL gain: **+2.2708 ± 0.0185 nats/byte** (positive is lower pointer loss). Paired ordinary-text NLL change: **+0.0757 ± 0.0260** (positive is worse). Per-seed values are in raw JSON.

![Pointer generation outcomes](../../results/plots/M10-DOCUMENT-POINTER-GENERATION-V02_20261214_180301.svg)

## Interpretation and limits

Speaker IDs are explicit corpus metadata, and each entity's stored answer is its last training-source line; no learned document parser is tested. The 26 query rows repeat only 13 identities. Copy inputs are correct by construction, so this experiment tests the decoder/memory interface rather than retrieval robustness. Exact copying alone is not a language-model breakthrough; free-running exact answer, held-out prose loss, and compute must be interpreted separately. Results are screen evidence, not broad-model superiority.

## Decision / next

Retain the pointer only if it improves exact free-running generation over no memory consistently while avoiding harm to ordinary text loss and meeting the predeclared gate. If it succeeds, replicate on fresh seeds and a second source before attempting open-prose document extraction. Roadmap remains 41.5% complete; 58.5% remains.

## Artifacts

- Raw: `results/raw/M10-DOCUMENT-POINTER-GENERATION-V02_20261214_180301.json`
- Config: `experiment_configs/m10_document_pointer_generation_v02.json`
- Runner: `scripts/run_m10_document_pointer_generation_v02.py`
- Leaderboard: `results/leaderboard/m10_document_pointer_generation_v02.csv`
