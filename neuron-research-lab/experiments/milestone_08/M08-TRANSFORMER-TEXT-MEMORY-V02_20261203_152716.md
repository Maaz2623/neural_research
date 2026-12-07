# M08-TRANSFORMER-TEXT-MEMORY-V02

- Started UTC: 2026-12-03T09:56:18.760810+00:00
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpus": 8, "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4}`
- Task: 144 relation slots, 64 values, 720 updates, revision 0.25, noise 0.15→0.40 halfway; 3 seeds.
- Direct reader sees all 720 encoded text events and attends from each query to the cached full episode representation. Parser is frozen and shared with the memory systems. Test uses 8 episodes/seed/wording, 24 paired questions/episode.
- QA training: 32 episodes, 32 questions/episode, 12 epochs, best validation-accuracy checkpoint. Direct reader parameters: 89984; event parser: 34499.

## Exact-answer results (mean ± sample SD across seeds)

| Wording | System | Accuracy | Fact parse | Query key parse | State estimate | Parser s/episode | Reader/memory s/episode | End-to-end s/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| familiar | full_context_transformer | 0.0122 ± 0.0030 | 0.9996 ± 0.0007 | 1.0000 ± 0.0000 | — | 0.034704 | 0.001622 ± 0.000109 | 0.036325 |
| familiar | last_write | 0.5816 ± 0.0131 | 0.9996 ± 0.0007 | 1.0000 ± 0.0000 | 17840 B | 0.034704 | 0.001179 ± 0.000095 | 0.035882 |
| familiar | sparse_brn | 0.6528 ± 0.0405 | 0.9996 ± 0.0007 | 1.0000 ± 0.0000 | 2370 B | 0.034704 | 0.007108 ± 0.000986 | 0.041812 |
| familiar | score_online | 0.6580 ± 0.0470 | 0.9996 ± 0.0007 | 1.0000 ± 0.0000 | 37217 B | 0.034704 | 0.020358 ± 0.001935 | 0.055061 |
| heldout | full_context_transformer | 0.0156 ± 0.0052 | 0.9234 ± 0.0499 | 0.7627 ± 0.0908 | — | 0.030448 | 0.001490 ± 0.000058 | 0.031937 |
| heldout | last_write | 0.2760 ± 0.0580 | 0.9234 ± 0.0499 | 0.7627 ± 0.0908 | 17760 B | 0.030448 | 0.001089 ± 0.000070 | 0.031537 |
| heldout | sparse_brn | 0.2882 ± 0.0672 | 0.9234 ± 0.0499 | 0.7627 ± 0.0908 | 2370 B | 0.030448 | 0.006227 ± 0.000376 | 0.036674 |
| heldout | score_online | 0.2847 ± 0.0659 | 0.9234 ± 0.0499 | 0.7627 ± 0.0908 | 37217 B | 0.030448 | 0.017433 ± 0.000292 | 0.047881 |

## Paired comparisons

### familiar
- sparse_brn minus last_write: +0.0712 ± 0.0339.
- score_online minus sparse_brn: +0.0052 ± 0.0156.
- sparse_brn minus full_context_transformer: +0.6406 ± 0.0426.
- full_context_transformer minus last_write: -0.5694 ± 0.0131.
### heldout
- sparse_brn minus last_write: +0.0122 ± 0.0267.
- score_online minus sparse_brn: -0.0035 ± 0.0060.
- sparse_brn minus full_context_transformer: +0.2726 ± 0.0659.
- full_context_transformer minus last_write: -0.2604 ± 0.0549.

## Per-seed training, validation, and encoding costs

| Seed | Parser params | Reader params | Parser train s | Feature-cache s | Reader train s | Train loss (first→last) | Val accuracy (first→best) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 22103 | 34499 | 89984 | 13.20 | 1.82 | 3.40 | 4.263→3.366 | 0.009→0.023 |
| 22111 | 34499 | 89984 | 11.85 | 1.55 | 3.54 | 4.270→3.439 | 0.012→0.018 |
| 22123 | 34499 | 89984 | 11.25 | 1.45 | 4.23 | 4.264→3.502 | 0.012→0.020 |

## Limitations and interpretation

The parser is a small supervised Transformer trained on synthetic templates, not a pretrained language model. The reader gets continuous encoded events and learns cross-attention; memory systems get the same parser’s discrete event predictions. Both have access to all 720 updates, but their representations and learning procedures differ. Three seeds and a modest synthetic training set are an initial controlled comparison. State sizes are implementation estimates, not process RSS. Parser feature-cache time is reported separately from query-time attention or memory processing. Held-out wording tests only the configured synthetic templates. Do not claim language-model improvement from this task.

## Next experiment

If the full-context reader learns, repeat with fresh seeds and a second wording set; test noisy initial facts and query keys. If it remains near chance, increase training data and check optimization before interpreting model-family differences. Then compare on a small text corpus only after the synthetic QA comparison is stable.

Raw per-episode data: `results\raw\M08-TRANSFORMER-TEXT-MEMORY-V02_20261203_152716.json`
