# M08-ADDRESSABLE-MEMORY-V01

- **Goal:** Test whether learned relation-addressable recurrent state improves delayed relational recall over a conventional GRU when the data streams, supervised query labels, optimizer, training episodes, epochs, validation protocol, and final evaluation are matched.
- **Predeclared primary success criterion:** Across the three paired seeds, addressable memory exceeds GRU by at least 10 percentage points in mean exact-answer accuracy, with positive addressable-minus-GRU differences on all three seeds and no test-label or test-stream tuning.
- **Started/completed UTC:** 2026-12-03T10:59:07.393379+00:00 / 2026-12-03T11:09:19.948017+00:00
- **Environment:** `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8}`
- **Protocol:** 3 paired seeds [26101, 26117, 26129]; identical V02 train/validation/test streams; 96 training episodes × 96 final-state labels/episode; 8 epochs; AdamW lr 0.001; each event has a 144-way relation address and 64-way observed value; test is delayed-only with 12 episodes/seed × 24 queries. GRU and addressable model use the same optimizer, episode/query budget, and validation checkpoint rule. BRN and last-write are online reference controls; BRN uses the benchmark's 0.275 initial noise-rate prior and is not a matched-gradient baseline.

## Results (mean ± sample SD across three seed means)

| System | Accuracy | Trainable parameters | Training seconds/seed | State bytes | Inference seconds/episode |
|---|---:|---:|---:|---:|---:|
| gru | 0.0197 ± 0.0072 | 71904 | 80.68 | 384 | 0.040821 |
| addressable | 0.5718 ± 0.0387 | 11552 | 119.51 | 18432 | 0.193941 |
| last_write | 0.6100 ± 0.0411 | 0 | 0.00 | 17841 | 0.000678 |
| sparse_brn | 0.6377 ± 0.0365 | 0 | 0.00 | 2370 | 0.006146 |
| score_online | 0.6389 ± 0.0262 | 0 | 0.00 | 37217 | 0.019391 |

Addressable-minus-GRU paired difference: +0.5521 ± 0.0387; per seed `[0.5104166666666666, 0.5590277777777779, 0.5868055555555556]`. Primary criterion met: **True**.

The GRU stores one 96-value episode state; the addressable model stores 144 recurrent slots of width 32 (18,432 B float32 state). The model-family comparison is matched on supervised data and optimization schedule, but parameter counts and runtime are measured/reported rather than forced equal. Online memory controls use a different learning rule and are contextual references only. Three seeds are an initial evaluation; if the primary criterion is met, the next action is fresh-seed reproduction, not a broad superiority claim.

State bytes are episode-state estimates only: they exclude model weights, optimizer state, training activations, Python/process overhead, and allocator memory. Runtime is a CPU measurement for this implementation.

Raw results: `results\raw\M08-ADDRESSABLE-MEMORY-V01_20261203_163919.json`
