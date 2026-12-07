# M08-TRANSFORMER-STRUCTURED-MEMORY-V04

- Started UTC: 2026-12-03T10:02:51.129154+00:00
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpus": 8, "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4}`
- Task: 144 relation slots, 64 values, 720 updates, revision 0.25, noise 0.15→0.40 halfway; 3 seeds.
- Structured Transformer receives all 720 events as predicted context/subject/relation/value IDs from the frozen text parser, embeds those fields plus event positions, and cross-attends from each query key over the full episode. The same parser predictions feed the memory controls; no evaluator IDs are supplied. Test uses 12 episodes/seed/wording, 24 paired questions/episode.
- QA training: 128 episodes, 96 questions/episode, 12 epochs, best validation-accuracy checkpoint. Direct reader parameters: 97088; event parser: 34499.

## Exact-answer results (mean ± sample SD across seeds)

| Wording | System | Accuracy | Fact parse | Query key parse | State estimate | Parser s/episode | Reader/memory s/episode | End-to-end s/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| familiar | structured_transformer | 0.0185 ± 0.0072 | 0.9994 ± 0.0007 | 1.0000 ± 0.0000 | — | 0.032115 | 0.001632 ± 0.000304 | 0.033747 |
| familiar | last_write | 0.6481 ± 0.0244 | 0.9994 ± 0.0007 | 1.0000 ± 0.0000 | 17864 B | 0.032115 | 0.001164 ± 0.000237 | 0.033279 |
| familiar | sparse_brn | 0.6539 ± 0.0087 | 0.9994 ± 0.0007 | 1.0000 ± 0.0000 | 2370 B | 0.032115 | 0.006328 ± 0.000732 | 0.038443 |
| familiar | score_online | 0.6597 ± 0.0092 | 0.9994 ± 0.0007 | 1.0000 ± 0.0000 | 37217 B | 0.032115 | 0.017340 ± 0.001556 | 0.049455 |
| heldout | structured_transformer | 0.0174 ± 0.0092 | 0.8916 ± 0.0669 | 0.7735 ± 0.0911 | — | 0.028332 | 0.001472 ± 0.000134 | 0.029804 |
| heldout | last_write | 0.2234 ± 0.1059 | 0.8916 ± 0.0669 | 0.7735 ± 0.0911 | 17668 B | 0.028332 | 0.001018 ± 0.000065 | 0.029350 |
| heldout | sparse_brn | 0.2037 ± 0.1233 | 0.8916 ± 0.0669 | 0.7735 ± 0.0911 | 2370 B | 0.028332 | 0.006275 ± 0.000752 | 0.034606 |
| heldout | score_online | 0.2025 ± 0.1271 | 0.8916 ± 0.0669 | 0.7735 ± 0.0911 | 37217 B | 0.028332 | 0.016943 ± 0.001316 | 0.045275 |

## Paired comparisons

### familiar
- sparse_brn minus last_write: +0.0058 ± 0.0197.
- score_online minus sparse_brn: +0.0058 ± 0.0020.
- sparse_brn minus structured_transformer: +0.6354 ± 0.0159.
- structured_transformer minus last_write: -0.6296 ± 0.0303.
### heldout
- sparse_brn minus last_write: -0.0197 ± 0.0313.
- score_online minus sparse_brn: -0.0012 ± 0.0040.
- sparse_brn minus structured_transformer: +0.1863 ± 0.1232.
- structured_transformer minus last_write: -0.2060 ± 0.1079.

## Per-seed training, validation, and encoding costs

| Seed | Parser params | Reader params | Parser train s | Feature-cache s | Reader train s | Train loss (first→last) | Val accuracy (first→best) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24101 | 34499 | 97088 | 7.31 | 5.01 | 11.47 | 4.278→3.430 | 0.019→0.021 |
| 24117 | 34499 | 97088 | 10.20 | 5.16 | 11.97 | 4.272→3.364 | 0.018→0.021 |
| 24129 | 34499 | 97088 | 9.73 | 5.08 | 12.30 | 4.276→3.382 | 0.015→0.020 |

## Limitations and interpretation

The parser is a small supervised Transformer trained on synthetic templates, not a pretrained language model. The reader gets continuous encoded events and learns cross-attention; memory systems get the same parser’s discrete event predictions. Both have access to all 720 updates, but their representations and learning procedures differ. Three seeds and a modest synthetic training set are an initial controlled comparison. State sizes are implementation estimates, not process RSS. Parser feature-cache time is reported separately from query-time attention or memory processing. Held-out wording tests only the configured synthetic templates. Do not claim language-model improvement from this task.

## Next experiment

The reader remained near chance despite full-context structured fields and the expanded training set. Diagnose the supervision/optimization bottleneck before another representation change: compare terminal-only training with interleaved auxiliary probes on matched training streams, and retain untouched delayed-query test episodes. Independently validate the Transformer on conventional synthetic grammar/QA. Do not infer a model-family result from this run.

Raw per-episode data: `results\raw\M08-TRANSFORMER-STRUCTURED-MEMORY-V04_20261203_153415.json`
