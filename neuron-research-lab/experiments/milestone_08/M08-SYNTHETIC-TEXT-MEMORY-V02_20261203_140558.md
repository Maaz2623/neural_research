# M08-SYNTHETIC-TEXT-MEMORY-V02

- Started: 2026-12-03T08:34:21.751231+00:00
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpus": 8, "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4}`
- Training utterances per parser seed: 16000; epochs: 10; parser parameters: 41507; training time by seed: `[{"seed": 20107, "train_seconds": 18.80511089999891, "epoch_loss": [5.131412195205688, 1.2722443935871124, 0.26744942820072176, 0.1207893055677414, 0.0711077606678009, 0.04753482836484909, 0.03433013589680195, 0.026111204549670218, 0.020603937566280366, 0.01671920194476843]}, {"seed": 20117, "train_seconds": 23.58769840000059, "epoch_loss": [5.167955690383911, 1.28207408952713, 0.26753372442722323, 0.1199789599776268, 0.07002165025472641, 0.046524868696928026, 0.03344478081166744, 0.0253431861102581, 0.01997235319763422, 0.016178872756659985]}, {"seed": 20129, "train_seconds": 24.106394500000533, "epoch_loss": [5.213577873229981, 1.367725658416748, 0.28632093918323515, 0.12737374007701874, 0.07442498910427094, 0.049593511313199994, 0.03573419752717018, 0.027152168706059455, 0.021421927869319915, 0.017375615283846856]}]`
- Vocabulary: 108 tokens. Synthetic short fact/query templates; 3 seeds; 32 test episodes per seed and template condition.
- Question: can a trained text parser route fact/query utterances into relational memory, including on unseen wording templates?
- Hypothesis: the BRN advantage may survive seen templates; unseen paraphrases may expose a text-interface generalization bottleneck.
- Conditions: exact canonical parser is an upper reference; neural GRU parser trains on 6 fact and 6 query templates; held-out condition uses two paraphrases absent from training. Last-write, sparse BRN, and full score-gradient BRN receive identical parsed streams. Episodes use 720 updates, 144 relation slots, 64 values and delayed final queries.
- Rates: revision 0.25; observation noise shifts [0.15, 0.4] at fraction 0.5. Online BRN initial noise estimate 0.275 and rate step 0.002; key-token corruption 0.0.
- Trainable parameters: parser only, 41507; memory-rule parameters: zero. Memory state is reported separately.

## Results (mean ± sample SD across seeds)

| Template condition | Parser | Memory | Query accuracy | Field parse accuracy | State estimate | End-to-end s/episode |
|---|---|---|---:|---:|---:|---:|
| seen | exact | last_write | 0.6166 ± 0.0030 | 1.0000 ± 0.0000 | 17850 B | 0.001719 |
| seen | exact | sparse_brn | 0.6528 ± 0.0083 | 1.0000 ± 0.0000 | 2370 B | 0.007387 |
| seen | exact | score_online | 0.6538 ± 0.0081 | 1.0000 ± 0.0000 | 37217 B | 0.020687 |
| seen | neural | last_write | 0.6166 ± 0.0030 | 1.0000 ± 0.0000 | 17850 B | 0.081746 |
| seen | neural | sparse_brn | 0.6528 ± 0.0083 | 1.0000 ± 0.0000 | 2370 B | 0.087327 |
| seen | neural | score_online | 0.6538 ± 0.0081 | 1.0000 ± 0.0000 | 37217 B | 0.100392 |
| held out | exact | last_write | 0.6166 ± 0.0030 | 1.0000 ± 0.0000 | 17850 B | 0.001669 |
| held out | exact | sparse_brn | 0.6528 ± 0.0083 | 1.0000 ± 0.0000 | 2370 B | 0.007088 |
| held out | exact | score_online | 0.6538 ± 0.0081 | 1.0000 ± 0.0000 | 37217 B | 0.019662 |
| held out | neural | last_write | 0.3879 ± 0.0048 | 0.9584 ± 0.0155 | 17850 B | 0.078908 |
| held out | neural | sparse_brn | 0.4113 ± 0.0086 | 0.9584 ± 0.0155 | 2370 B | 0.084252 |
| held out | neural | score_online | 0.4117 ± 0.0089 | 0.9584 ± 0.0155 | 37217 B | 0.096482 |

## Paired accuracy differences (mean ± sample SD across seeds)

Positive values favor the first method in the pair. Seeds and generated streams are paired within each condition.

### seen_templates, exact parser
- sparse_brn minus last_write: +0.03617 ± 0.00651.
- score_online minus sparse_brn: +0.00101 ± 0.00098.
- score_online minus last_write: +0.03718 ± 0.00598.
### heldout_templates, neural parser
- sparse_brn minus last_write: +0.02344 ± 0.00604.
- score_online minus sparse_brn: +0.00043 ± 0.00038.
- score_online minus last_write: +0.02387 ± 0.00639.

## Interpretation and limitations

This is a controlled synthetic text interface, not natural-language understanding or a language model. Exact parsing is a ceiling, not a learned system. Seen-template accuracy tests the memory pipeline with a trained parser; held-out-template results test compositional robustness to paraphrases. State sizes are architecture-reported estimates rather than process RSS. Parser training cost is separate from per-episode memory processing. Three seeds are an initial pilot, not a broad superiority claim.

## Decision

Compare held-out wording against V01 to assess template augmentation; compare sparse and full BRN against last-write under the denser shifted-noise stream. Next: add a Transformer transcript-answer baseline on exactly the same episodes, then test initial-fact/query key corruption.

Raw record: `results\raw\M08-SYNTHETIC-TEXT-MEMORY-V02_20261203_140558.json`
