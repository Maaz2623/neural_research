# M08-RECURRENT-PROBE-CURRICULUM-V02

- Started UTC: 2026-12-03T10:20:21.267930+00:00
- Finished UTC: 2026-12-03T10:27:56.159894+00:00
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu"}`
- Protocol: 3 seeds; 96 training and 12 validation episodes per seed; 720 events/episode; 8 epochs; **96 supervised question labels per training episode in both modes**. Terminal mode asks all 96 at the final state; probe mode asks 24 at each of four event-prefix snapshots. Evaluation uses 12 untouched final-only episodes/seed, 24 questions/episode.
- Models: 96-hidden GRU with 64-value output queried by learned relation-key embeddings. Memory controls consume the same observed event streams.

GRU parameter count was 71,904. Mean training time per seed was 75.14 ± 5.79 s for terminal-only and 73.76 ± 7.26 s for probe supervision.

## Accuracy and memory controls (mean ± SD across seed means)

| System | Accuracy | State estimate (B) | Memory seconds/episode |
|---|---:|---:|---:|
| terminal | 0.0174 ± 0.0060 | — | — |
| probe | 0.0174 ± 0.0035 | — | — |
| last_write | 0.6100 ± 0.0411 | 17841.44444444444 | 0.0005760277777476908 |
| sparse_brn | 0.6377 ± 0.0365 | 2370.0 | 0.005605527777839192 |
| score_online | 0.6389 ± 0.0262 | 37217.0 | 0.018102794444454656 |

Paired probe-minus-terminal accuracy was 0.0000 ± 0.0092 across seeds: no observed mean effect. Both models remained close to the 1/64 = 1.5625% chance level. This is a training-signal diagnostic, not a neuron-family verdict. Auxiliary probes use simulator-generated current facts during training only. Test episodes remain delayed-query only. Model and memory controls use different learning procedures and compute budgets.

Raw per-episode data: `results\raw\M08-RECURRENT-PROBE-CURRICULUM-V02_20261203_155756.json`
