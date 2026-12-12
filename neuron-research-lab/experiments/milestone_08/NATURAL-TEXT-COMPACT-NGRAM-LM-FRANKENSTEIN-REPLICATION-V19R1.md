# Frankenstein compact-index replication — V19R1

**Question:** Does the compact index preserve the existing variable-order retrieval result on a second natural-text corpus? Five paired seeds, same chronological 90/10 split, byte-GRU (16,192 parameters), optimizer, and 120-update schedule as the stored packed-index run. The stored reference used Python 3.11.18 / NumPy 2.4.6; this rerun used Python 3.13.4 / NumPy 2.3.0, so use it as an NLL replication, not a matched memory/time comparison.

| Route | Packed reference NLL | Compact index NLL | Compact − reference per seed |
|---|---:|---:|---:|
| gru_no_retrieval | 3.1528070 ± 0.0180397 | 3.1528070 ± 0.0180397 | max abs 0.00e+00 |
| gru_fixed_retrieval_mix_093 | 1.5350061 ± 0.0008771 | 1.5350061 ± 0.0008771 | max abs 0.00e+00 |
| gru_backoff_retrieval_mix_093 | 1.5038007 ± 0.0003647 | 1.5038007 ± 0.0003647 | max abs 1.42e-09 |

The compact index stores 385,997 training observations over 25,658 exact-order contexts and 8,450 shorter-order contexts. Its estimate is 1,542,052 bytes; process RSS grew 7.39 MB during a 2.24s build. Backoff coverage was 100.0% with 2.05% of targets using fallback.

**Interpretation:** the compact index reproduces the prior packed-index language-model result on this second corpus. Backoff improves over no retrieval in this benchmark, but the gain comes from the count-based n-gram sidecar, not the compact representation. Because the stored reference used different Python/NumPy versions, this run does not establish a paired efficiency reduction on Frankenstein. The same-environment Shakespeare V17/V18 comparison remains the efficiency evidence.

**Next:** test learned fusion and optimized batched lookup with the compact index on both corpora; then evaluate causal online document updates and retention. This is still a small byte-LM retrieval system, not evidence of a novel language-model architecture.

Compact run: `experiments/milestone_08/NATURAL-TEXT-COMPACT-NGRAM-LM-FRANKENSTEIN-V19_20261212_220509.md`; packed reference: `experiments/milestone_08/NATURAL-TEXT-RETRIEVAL-LM-FRANKENSTEIN-PACKED-BACKOFF-V01_20261211_114932.md`; raw runs use matching IDs. Config: `experiment_configs/natural_text_compact_ngram_lm_frankenstein_v19.json`.