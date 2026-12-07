# M08-ADDRESSABLE-MEMORY-V03-TRAINING-SCALE

- **Goal:** Test whether the addressable model's remaining accuracy gap to sparse BRN is caused by the short eight-epoch training budget; keep architecture and data count fixed, train both learned baselines for 24 epochs, and evaluate on fresh streams.
- **Predeclared primary success criterion:** Addressable memory exceeds sparse BRN in mean exact-answer accuracy and has positive paired differences on all three fresh seeds.
- **Started/completed UTC:** 2026-12-03T11:31:04.415863+00:00 / 2026-12-03T12:01:42.388523+00:00
- **Environment:** `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8}`
- **Protocol:** 3 paired seeds [28103, 28109, 28127]; fresh generated streams from seeds [28103, 28109, 28127], with no overlap with V01/V02; 96 training episodes × 96 final-state labels/episode; 24 epochs; AdamW lr 0.001; each event has a 144-way relation address and 64-way observed value; test is delayed-only with 12 episodes/seed × 24 queries. GRU and addressable model use the same optimizer, episode/query budget, and validation checkpoint rule. BRN and last-write are online reference controls; BRN uses the benchmark's 0.275 initial noise-rate prior and is not a matched-gradient baseline.

## Results (mean ± sample SD across three seed means)

| System | Accuracy | Trainable parameters | Training seconds/seed | State bytes | Inference seconds/episode |
|---|---:|---:|---:|---:|---:|
| gru | 0.0127 ± 0.0020 | 71904 | 258.71 | 384 | 0.040111 |
| addressable | 0.5903 ± 0.0400 | 11552 | 350.20 | 18432 | 0.185061 |
| last_write | 0.5926 ± 0.0246 | 0 | 0.00 | 17839 | 0.000616 |
| sparse_brn | 0.6470 ± 0.0256 | 0 | 0.00 | 2370 | 0.005959 |
| score_online | 0.6551 ± 0.0178 | 0 | 0.00 | 37217 | 0.018721 |

Addressable-minus-GRU paired difference: +0.5775 ± 0.0399; per seed `[0.5381944444444445, 0.6180555555555556, 0.576388888888889]`.

Primary comparison (addressable minus sparse_brn): -0.0567 ± 0.0289; per seed `[-0.06597222222222221, -0.02430555555555558, -0.07986111111111105]`. Primary criterion met: **False**.

Correction: the first report generator mistakenly evaluated the predeclared primary flag against GRU. The primary comparator was sparse BRN; correcting the paired analysis changes the flag to false. Episode measurements and model summaries are unchanged. The original raw JSON is preserved with suffix `_AS_REPORTED_BEFORE_CORRECTION`.

The GRU stores one 96-value episode state; the addressable model stores 144 recurrent slots of width 32 (18,432 B float32 state). The model-family comparison is matched on supervised data and optimization schedule, but parameter counts and runtime are measured/reported rather than forced equal. Online memory controls use a different learning rule and are contextual references only. The primary criterion was not met, so this training-scale change is not retained as an accuracy win over BRN. The addressable model remains a candidate because it beats the matched GRU, not because it beats BRN.

Raw results: `results\raw\M08-ADDRESSABLE-MEMORY-V03-TRAINING-SCALE_20261203_173142.json`
