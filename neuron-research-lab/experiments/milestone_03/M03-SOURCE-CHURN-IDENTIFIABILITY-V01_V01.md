# M03 source-churn identifiability V01

For each seed, two worlds have identical old facts, six trusted-source warmups, and identical future-dated agreement from two new source IDs; hidden truth differs.

| Model | Balanced accuracy | Identical prediction in each paired world |
|---|---:|---|
| last_write | 0.500 | True |
| temporal_v12 | 0.500 | True |
| edrn_v11 | 0.500 | True |
| sgtm_v02 | 0.500 | True |

**Conclusion:** source-ID rotation alone cannot identify whether new-source agreement is a genuine update or coordinated misinformation. A trusted anchor, external provenance, or an explicit decision/latency tradeoff is required. Do not tune thresholds to this indistinguishable pair.

**Raw:** `results/raw/M03-SOURCE-CHURN-IDENTIFIABILITY-V01_V01.json`
