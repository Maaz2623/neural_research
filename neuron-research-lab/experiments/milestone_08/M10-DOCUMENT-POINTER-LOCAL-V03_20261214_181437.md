# M10-DOCUMENT-POINTER-LOCAL-V03

- **Question:** Did pointer V02's byte-model NLL regression arise because answer loss perturbs the shared LM trunk, and can local gate-only learning preserve both exact copying and language loss?
- **Hypothesis:** Detaching the memory QA gradient from the vocabulary/GRU trunk will retain free-running source-byte copying while reducing ordinary held-out byte NLL regression.
- **Protocol:** five fresh paired seeds `[82201, 82203, 82207, 82209, 82213]`, 90/10 chronological Tiny Shakespeare, 64-hidden-unit byte-GRU, 180 paired iterations per route. Each iteration runs one QA AdamW step and one next-byte AdamW step; gradient norm clip 1.0. `pointer_local` detaches the QA log-probability and gate features from the language-model trunk, so only the copy gate learns from answer hints; next-byte loss still trains the full model. No-memory uses the same parameterized model and receives no hints. Training uses four query forms; evaluation uses two held-out forms for 13 known speaker keys (26 repeated rows). The source memory is training-only.
- **Environment:** `{"python": "3.11.18", "torch": "2.15.0+cpu", "numpy": "2.4.6", "platform": "Windows-10-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "threads": 4, "device": "CPU"}`. Memory payload: 10,482 bytes; cold-start: 365 tagged tail lines across 26 speaker types.

## Results (mean ± sample SD across seeds)

| Route | Exact free-running answer | Teacher-forced answer NLL | Held-out byte NLL | Training seconds | Generation seconds/query* | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | 0.00 ± 0.00% | 2.2759 ± 0.0211 | 2.4053 ± 0.0146 | 23.48 ± 2.76 | 1.4734 ± 0.0625 | 343213670 ± 1960426 | 58,113 |
| Pointer, QA gradient local to gate | 100.00 ± 0.00% | 0.0140 ± 0.0006 | 2.6059 ± 0.0205 | 17.36 ± 0.90 | 0.1914 ± 0.0140 | 350919066 ± 2952541 | 58,113 |

Paired exact gain: **+100.00 ± 0.00 pp**, positive 5/5. Paired answer-NLL gain: **+2.2620 ± 0.0205** nats/byte (positive is lower pointer loss). Paired held-out text NLL change: **+0.2006 ± 0.0069** (positive is worse), per-seed values in raw JSON.

*Generation latency is not directly comparable if output lengths differ; no throughput conclusion should be drawn from seconds/query alone.

## Interpretation and limitations

This isolates the update path. Speaker labels are given; no learned text parser or noisy memory retrieval is evaluated. The test includes 13 entities repeated under two query forms. Exact answers demonstrate the pointer interface only. The copy gate can succeed while byte language loss regresses; retain the model only if the gate reduces that regression without losing exact copying. This is not an open-ended LM breakthrough.

## Decision / next

If the local gate preserves ordinary text NLL and exact recall, carry it to a second corpus and then learned document extraction. If not, test task-loss weighting or conditional pointer activation. Keep overall roadmap at 42.0% until a broader language gate is passed.

## Artifacts

- Raw: `results/raw/M10-DOCUMENT-POINTER-LOCAL-V03_20261214_181437.json`
- Config/runner: `experiment_configs/m10_document_pointer_local_v03.json`, `scripts/run_m10_document_pointer_local_v03.py`
- Leaderboard: `results/leaderboard/m10_document_pointer_local_v03.csv`
