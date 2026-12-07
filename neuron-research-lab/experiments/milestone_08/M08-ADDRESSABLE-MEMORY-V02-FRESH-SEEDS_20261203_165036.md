# M08-ADDRESSABLE-MEMORY-V02-FRESH-SEEDS

- **Goal:** Independently reproduce M08 addressable-memory V01 on new random seeds and unseen generated streams using the frozen architecture, optimizer, episode count, and evaluation protocol.
- **Predeclared primary success criterion:** Across three fresh paired seeds, addressable memory again exceeds GRU by at least 10 percentage points in mean exact-answer accuracy, with positive addressable-minus-GRU differences on all three seeds.
- **Started/completed UTC:** 2026-12-03T11:10:39.834014+00:00 / 2026-12-03T11:20:36.863892+00:00
- **Environment:** `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8}`
- **Protocol:** 3 paired seeds [27103, 27109, 27127]; identical V02 train/validation/test streams; 96 training episodes × 96 final-state labels/episode; 8 epochs; AdamW lr 0.001; each event has a 144-way relation address and 64-way observed value; test is delayed-only with 12 episodes/seed × 24 queries. GRU and addressable model use the same optimizer, episode/query budget, and validation checkpoint rule. BRN and last-write are online reference controls; BRN uses the benchmark's 0.275 initial noise-rate prior and is not a matched-gradient baseline.

## Results (mean ± sample SD across three seed means)

| System | Accuracy | Trainable parameters | Training seconds/seed | State bytes | Inference seconds/episode |
|---|---:|---:|---:|---:|---:|
| gru | 0.0127 ± 0.0053 | 71904 | 77.21 | 384 | 0.039229 |
| addressable | 0.5787 ± 0.0382 | 11552 | 118.09 | 18432 | 0.185518 |
| last_write | 0.6053 ± 0.0178 | 0 | 0.00 | 17808 | 0.000630 |
| sparse_brn | 0.6505 ± 0.0405 | 0 | 0.00 | 2370 | 0.006022 |
| score_online | 0.6447 ± 0.0448 | 0 | 0.00 | 37217 | 0.018265 |

Addressable-minus-GRU paired difference: +0.5660 ± 0.0335; per seed `[0.5902777777777778, 0.579861111111111, 0.5277777777777778]`. Primary criterion met: **True**.

The GRU stores one 96-value episode state; the addressable model stores 144 recurrent slots of width 32 (18,432 B float32 state). The model-family comparison is matched on supervised data and optimization schedule, but parameter counts and runtime are measured/reported rather than forced equal. Online memory controls use a different learning rule and are contextual references only. Three seeds are an initial evaluation; if the primary criterion is met, the next action is fresh-seed reproduction, not a broad superiority claim.

State bytes are episode-state estimates only: they exclude model weights, optimizer state, training activations, Python/process overhead, and allocator memory. Runtime is a CPU measurement for this implementation.

Raw results: `results\raw\M08-ADDRESSABLE-MEMORY-V02-FRESH-SEEDS_20261203_165036.json`
