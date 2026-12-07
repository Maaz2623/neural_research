# M08-TRANSFORMER-TEXT-MEMORY-V01

- Started UTC: 2026-12-03T09:02:32.583446+00:00
- Environment: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpu_count": 8, "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "threads": 4}`
- Stream: 144 relation slots, 64 values, 720 updates, revision 0.25, noise 0.15→0.40 halfway; 3 seeds, 8 test episodes/seed/wording.
- Direct context model sees the most recent 96 fact updates plus each query. It is trained directly on answer labels. Window coverage ceiling is reported. The relational-memory path parses all 720 updates and queries with a trained Transformer event parser, then uses online memory.
- Parser is trained on 12000 utterances/seed; parser training and direct-QA training costs are shown in seed details below.
- This comparison is not equal-context: direct Transformer has a finite window while memory systems process the full stream. Treat accordingly.

- Chance exact-answer accuracy is 1/64 = 0.015625. A first all-144-query CPU attempt was stopped before producing results; the reported run uses 24 paired queries/episode for each system.
## Results (mean ± sample SD across seeds; exact answer accuracy)

| Wording | System | Accuracy | Fact-field parse | Query-key parse | State estimate | Processing s/episode | Window oracle |
|---|---|---:|---:|---:|---:|---:|---:|
| familiar | direct_transformer_window | 0.0208 ± 0.0361 | — | — | — | 0.5626 ± 0.0143 | 0.2778 ± 0.0060 |
| familiar | last_write | 0.6059 ± 0.0246 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 17836.3333 ± 35.1331 | 0.0008 ± 0.0001 | — |
| familiar | sparse_brn | 0.6649 ± 0.0210 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 2370.0000 ± 0.0000 | 0.0073 ± 0.0009 | — |
| familiar | score_online | 0.6684 ± 0.0241 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 37217.0000 ± 0.0000 | 0.0232 ± 0.0026 | — |
| heldout | direct_transformer_window | 0.0208 ± 0.0361 | — | — | — | 0.5695 ± 0.0182 | 0.2778 ± 0.0060 |
| heldout | last_write | 0.2465 ± 0.1042 | 0.9007 ± 0.0583 | 0.8223 ± 0.0574 | 17759.6667 ± 92.2393 | 0.0008 ± 0.0000 | — |
| heldout | sparse_brn | 0.2483 ± 0.1122 | 0.9007 ± 0.0583 | 0.8223 ± 0.0574 | 2370.0000 ± 0.0000 | 0.0073 ± 0.0008 | — |
| heldout | score_online | 0.2535 ± 0.1122 | 0.9007 ± 0.0583 | 0.8223 ± 0.0574 | 37217.0000 ± 0.0000 | 0.0226 ± 0.0013 | — |

## Per-seed training and resource details

| Seed | Parser parameters | Parser train s | QA Transformer parameters | QA train s | QA final loss | Window coverage (train) |
|---:|---:|---:|---:|---:|---:|---:|
| 21101 | 34499 | 43.25 | 140032 | 237.81 | 4.0529 | 0.458 |
| 21113 | 34499 | 44.65 | 139776 | 217.65 | 4.0542 | 0.514 |
| 21121 | 34499 | 44.44 | 139968 | 247.77 | 4.0751 | 0.510 |

## Paired accuracy differences (mean ± sample SD across seeds)

Positive values favor the first method; streams and sampled questions are paired.

### familiar wording
- sparse_brn minus last_write: +0.0590 ± 0.0418.
- score_online minus sparse_brn: +0.0035 ± 0.0030.
- sparse_brn minus direct_transformer_window: +0.6441 ± 0.0571.
### heldout wording
- sparse_brn minus last_write: +0.0017 ± 0.0131.
- score_online minus sparse_brn: +0.0052 ± 0.0000.
- sparse_brn minus direct_transformer_window: +0.2274 ± 0.0814.

### Parser metric definition

Fact rows score context, subject, relation and value. Query rows score only context, subject and relation. V01 accuracy and memory outputs are unchanged.
- Familiar relevant parse accuracy: 0.99996 ± 0.00004; query keys 1.0000.
- Held-out relevant parse accuracy: 0.8988 ± 0.0580; query keys 0.8223 ± 0.0574.

## Interpretation limits

All text is synthetic and templated. The parser, direct QA Transformer, and memory systems use different learning procedures. The direct Transformer has a limited window while online memories process all 720 updates, so this is an architectural feasibility comparison, not a compute-matched superiority claim. The direct model’s final training loss remains close to ln(64), and its test accuracy is near chance: this budget did not establish a capable Transformer QA baseline. Weights were not persisted in this completed run; future reruns through the updated script save both checkpoints. Estimated memory state excludes Python runtime overhead. Three seeds and 8×24 sampled test queries per seed/wording are an initial study. Held-out wording tests only controlled synthetic templates.

Architecture details: `architectures/experimental/text_transformer_v01.md`. Reproduction script: `scripts/run_m08_transformer_memory_v01.py`; parser metric recalculation: `scripts/recompute_transformer_parser_metrics_v01.py`.

## Next decision

The direct model is limited by both context coverage and learning budget. Optimize attention by encoding each episode context once and reusing it across queries, then scale supervised QA examples and seeds. Keep the last-write and BRN controls; improve parser generalization separately. Do not interpret this run as a general Transformer-vs-BRN result.

Raw record: `results\raw\M08-TRANSFORMER-TEXT-MEMORY-V01_20261203_145120.json`
