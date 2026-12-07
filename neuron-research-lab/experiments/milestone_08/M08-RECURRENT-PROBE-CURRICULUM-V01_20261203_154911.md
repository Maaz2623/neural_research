# M08-RECURRENT-PROBE-CURRICULUM-V01

- Started UTC: 2026-12-03T10:11:48.892470+00:00
- Finished UTC: 2026-12-03T10:19:11.475215+00:00
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu"}`
- Protocol: 3 seeds; 96 training and 12 validation episodes per seed; 720 events/episode; 8 epochs; 24 labels per training snapshot. Terminal mode uses all labels at the end; probe mode distributes the same label count over four event-prefix snapshots. Evaluation uses 12 untouched final-only episodes/seed, 24 questions/episode.
- Models: 96-hidden GRU with 64-value output queried by learned relation-key embeddings. Memory controls consume the same observed event streams.

## Accuracy and memory controls (mean ± SD across seed means)

| System | Accuracy | State estimate (B) | Memory seconds/episode |
|---|---:|---:|---:|
| terminal | 0.0162 ± 0.0072 | — | — |
| probe | 0.0139 ± 0.0092 | — | — |
| last_write | 0.6215 ± 0.0104 | 17861.888888888887 | 0.0005462569446434726 |
| sparse_brn | 0.6539 ± 0.0087 | 2370.0 | 0.005232148611185039 |
| score_online | 0.6609 ± 0.0100 | 37217.0 | 0.015799488888862675 |

This V01 run has an unequal supervision budget and is retained only as an exploratory pilot. Its results are superseded for hypothesis testing by corrected V02. This is not a neuron-family verdict. Auxiliary probes use simulator-generated current facts during training only. Test episodes remain delayed-query only. Model and memory controls have different learning procedures and compute budgets.

Raw per-episode data: `results\raw\M08-RECURRENT-PROBE-CURRICULUM-V01_20261203_154911.json`
