# M08-BRN-LANGUAGE-BRIDGE-V02

- **Goal:** Test whether sparse BRN memory conditions a small causal decoder on controlled symbolic relation streams, using one compositional event token per observation to reduce attention cost. Compare against the same decoder without memory and with last-write memory.
- **Predeclared criterion:** BRN improves exact held-out answer accuracy by at least 10 percentage points over the direct decoder, with positive paired gains on all three seeds.
- **Started/completed UTC:** 2026-12-03T12:27:34.645083+00:00 / 2026-12-03T12:28:57.519774+00:00
- **Environment:** `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8}`
- **Protocol:** One token represents each of 96 generated event tuples by summing learned subject, relation, value, and event-type embeddings. A one-layer, width-32 causal Transformer predicts one of 32 answer values after a query. Direct, last-write, and BRN conditions share the decoder, labels, splits, optimizer, epochs, and checkpoint rule. Three seeds `[29101, 29117, 29129]`; test queries are sampled from fresh episodes. BRN receives structured event fields, so this is not a learned prose parser.

## Results (mean ± sample SD across seed-level accuracies)

| Condition | Exact answer accuracy | Memory retrieval accuracy | Answer NLL | Parameters | Training seconds/seed | State estimate (B) |
|---|---:|---:|---:|---:|---:|---:|
| direct | 0.0405 ± 0.0178 | — | 3.478 | 19264 | 8.91 | 0 |
| last_write | 0.1597 ± 0.1377 | 0.5694444444444444 | 3.185 | 19264 | 8.60 | 4237 |
| brn | 0.1539 ± 0.1457 | 0.5752314814814814 | 3.188 | 19264 | 8.58 | 858 |

Paired BRN-minus-direct: +0.1134 ± 0.1358; per seed `[0.0763888888888889, 0.0, 0.26388888888888884]`. Criterion met: **False**.

**Scope:** This is a synthetic symbolic relation-recall interface test. It measures one-token answer accuracy, not natural-language generation, corpus perplexity, language quality, or general LLM ability. Memory state bytes are implementation estimates; timings are CPU measurements from this environment.

Raw data: `results\raw\M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.json`
