# M08-SYNTHETIC-TEXT-MEMORY-V01

- Started: 2026-12-03T08:21:03.876176+00:00
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpus": 8, "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4}`
- Training utterances per parser seed: 12000; epochs: 10; parser parameters: 35662; training time by seed: `[{"seed": 19001, "train_seconds": 13.439958799999658, "epoch_loss": [4.343726886079667, 0.7489232194233448, 0.12892775927135286, 0.06023178079185334, 0.036840144782624346, 0.02542874494448621, 0.018849558870684593, 0.014637623864047706, 0.011760913182367036, 0.009688938383330056]}, {"seed": 19013, "train_seconds": 14.638693599999897, "epoch_loss": [4.200750818912019, 0.6817489087264589, 0.12342362399113939, 0.05832203037719777, 0.035785482502839666, 0.02472523471063122, 0.018345476019176396, 0.014259306218554365, 0.01146197653910581, 0.009452461760411871]}, {"seed": 19027, "train_seconds": 14.704545999999027, "epoch_loss": [4.276644609075912, 0.6954233568716557, 0.12299509972650954, 0.058778345584869385, 0.03625624704154882, 0.025125033598630987, 0.018664413864942307, 0.014510284346389644, 0.011665196584022425, 0.009614006299129191]}]`
- Vocabulary: 61 tokens. Synthetic short fact/query templates; 3 seeds; 48 test episodes per seed and template condition.
- Question: can a trained text parser route fact/query utterances into relational memory, including on unseen wording templates?
- Hypothesis: the BRN advantage may survive seen templates; unseen paraphrases may expose a text-interface generalization bottleneck.
- Conditions: exact canonical parser is an upper reference; neural GRU parser is trained only on four templates; held-out condition uses two paraphrase templates absent from parser training. Both memory rules receive identical parsed streams. Each stream has 160 updates, 64 relation slots, 32 values and delayed final queries.
- Rates: revision 0.25; stationary observation noise 0.15 for this pilot. The online BRN starts from noise estimate 0.275 (`rate_step=0.002`) and estimates it online, so its prior is mildly mismatched to this fixed-noise task. Key-token corruption is zero in V01. The configured 0.40 rate was not used to generate events; it contributed to the initial estimate only. V02 should use explicit, matched priors or a true shifting schedule.
- Trainable parameters: 35,662 in the text parser; both memory rules have zero trainable parameters. Memory state is measured separately above.

## Results (mean ± sample SD across seeds)

| Template condition | Parser | Memory | Query accuracy | Field parse accuracy | State estimate | End-to-end s/episode |
|---|---|---|---:|---:|---:|---:|
| seen | exact | last_write | 0.7802 ± 0.0025 | 1.0000 ± 0.0000 | 7666 B | 0.000409 |
| seen | exact | sparse_brn | 0.7398 ± 0.0075 | 1.0000 ± 0.0000 | 1250 B | 0.001532 |
| seen | neural | last_write | 0.7802 ± 0.0025 | 1.0000 ± 0.0000 | 7666 B | 0.021785 |
| seen | neural | sparse_brn | 0.7398 ± 0.0075 | 1.0000 ± 0.0000 | 1250 B | 0.022855 |
| held out | exact | last_write | 0.7802 ± 0.0025 | 1.0000 ± 0.0000 | 7666 B | 0.000414 |
| held out | exact | sparse_brn | 0.7398 ± 0.0075 | 1.0000 ± 0.0000 | 1250 B | 0.001491 |
| held out | neural | last_write | 0.4590 ± 0.0866 | 0.9153 ± 0.0206 | 7615 B | 0.023445 |
| held out | neural | sparse_brn | 0.4117 ± 0.0790 | 0.9153 ± 0.0206 | 1250 B | 0.024560 |

## Interpretation and limitations

This is a controlled synthetic text interface, not natural-language understanding or a language model. Exact parsing is a ceiling, not a learned system. Seen-template accuracy tests the memory pipeline with a trained parser; held-out-template results test compositional robustness to paraphrases. State sizes are architecture-reported estimates rather than process RSS. Parser training cost is separate from per-episode memory processing. Three seeds are an initial pilot, not a broad superiority claim.

## Decision

Use the measured parse errors to decide whether to improve the interface or memory update. Next: add a trained Transformer event parser, train on more paraphrase diversity, and include key corruption on initial facts and queries before attempting corpus language modeling.

Raw record: `results\raw\M08-SYNTHETIC-TEXT-MEMORY-V01_20261203_135156.json`
