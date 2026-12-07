# M08-TRANSFORMER-TEXT-MEMORY-V03

- Started UTC: 2026-12-03T09:58:11.118380+00:00
- Hardware/software: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpus": 8, "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4}`
- Task: 144 relation slots, 64 values, 720 updates, revision 0.25, noise 0.15→0.40 halfway; 3 seeds.
- Direct reader sees all 720 encoded text events and attends from each query to the cached full episode representation. Parser is frozen and shared with the memory systems. Test uses 12 episodes/seed/wording, 24 paired questions/episode.
- QA training: 128 episodes, 96 questions/episode, 12 epochs, best validation-accuracy checkpoint. Direct reader parameters: 89984; event parser: 34499.

## Exact-answer results (mean ± sample SD across seeds)

| Wording | System | Accuracy | Fact parse | Query key parse | State estimate | Parser s/episode | Reader/memory s/episode | End-to-end s/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| familiar | full_context_transformer | 0.0174 ± 0.0104 | 0.9999 ± 0.0001 | 1.0000 ± 0.0000 | — | 0.031484 | 0.001557 ± 0.000305 | 0.033042 |
| familiar | last_write | 0.6377 ± 0.0231 | 0.9999 ± 0.0001 | 1.0000 ± 0.0000 | 17841 B | 0.031484 | 0.001118 ± 0.000128 | 0.032602 |
| familiar | sparse_brn | 0.6794 ± 0.0080 | 0.9999 ± 0.0001 | 1.0000 ± 0.0000 | 2370 B | 0.031484 | 0.006706 ± 0.000431 | 0.038191 |
| familiar | score_online | 0.6829 ± 0.0122 | 0.9999 ± 0.0001 | 1.0000 ± 0.0000 | 37217 B | 0.031484 | 0.018520 ± 0.001092 | 0.050005 |
| heldout | full_context_transformer | 0.0150 ± 0.0080 | 0.9214 ± 0.0565 | 0.8449 ± 0.0506 | — | 0.031768 | 0.001452 ± 0.000056 | 0.033220 |
| heldout | last_write | 0.2812 ± 0.1176 | 0.9214 ± 0.0565 | 0.8449 ± 0.0506 | 17788 B | 0.031768 | 0.001271 ± 0.000102 | 0.033038 |
| heldout | sparse_brn | 0.2917 ± 0.1367 | 0.9214 ± 0.0565 | 0.8449 ± 0.0506 | 2370 B | 0.031768 | 0.007031 ± 0.000844 | 0.038799 |
| heldout | score_online | 0.2940 ± 0.1487 | 0.9214 ± 0.0565 | 0.8449 ± 0.0506 | 37217 B | 0.031768 | 0.019719 ± 0.002182 | 0.051487 |

## Paired comparisons

### familiar
- sparse_brn minus last_write: +0.0417 ± 0.0151.
- score_online minus sparse_brn: +0.0035 ± 0.0060.
- sparse_brn minus full_context_transformer: +0.6620 ± 0.0053.
- full_context_transformer minus last_write: -0.6204 ± 0.0157.
### heldout
- sparse_brn minus last_write: +0.0104 ± 0.0208.
- score_online minus sparse_brn: +0.0023 ± 0.0157.
- sparse_brn minus full_context_transformer: +0.2766 ± 0.1417.
- full_context_transformer minus last_write: -0.2662 ± 0.1223.

## Per-seed training, validation, and encoding costs

| Seed | Parser params | Reader params | Parser train s | Feature-cache s | Reader train s | Train loss (first→last) | Val accuracy (first→best) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 23101 | 34499 | 89984 | 13.18 | 5.62 | 19.88 | 4.190→4.107 | 0.018→0.020 |
| 23117 | 34499 | 89984 | 10.47 | 5.74 | 20.34 | 4.190→4.131 | 0.019→0.023 |
| 23129 | 34499 | 89984 | 10.36 | 5.22 | 19.90 | 4.191→4.126 | 0.013→0.023 |

## Limitations and interpretation

The parser is a small supervised Transformer trained on synthetic templates, not a pretrained language model. The reader gets continuous encoded events and learns cross-attention; memory systems get the same parser’s discrete event predictions. Both have access to all 720 updates, but their representations and learning procedures differ. Three seeds and a modest synthetic training set are an initial controlled comparison. State sizes are implementation estimates, not process RSS. Parser feature-cache time is reported separately from query-time attention or memory processing. Held-out wording tests only the configured synthetic templates. Do not claim language-model improvement from this task.

## Next experiment

If the full-context reader learns, repeat with fresh seeds and a second wording set; test noisy initial facts and query keys. If it remains near chance, increase training data and check optimization before interpreting model-family differences. Then compare on a small text corpus only after the synthetic QA comparison is stable.

Raw per-episode data: `results\raw\M08-TRANSFORMER-TEXT-MEMORY-V03_20261203_153008.json`
