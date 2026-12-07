# M03-EDRN-CONTINUAL-RELATIONAL-CPU-V03

- Start UTC: 2026-12-02T13:29:54.466661+00:00
- Research question: can event-triggered relational storage retain and revise multiple changing relationships under repeated facts and single-event noise?
- Hypothesis: EDRN v0.2 will retain unchanged relations, commit corroborated revisions, and ignore isolated corrupt observations while making fewer committed state writes than last-write memory.
- Configuration: `{"experiment_id": "M03-EDRN-CONTINUAL-RELATIONAL-CPU-V03", "milestone": 3, "benchmark": "multi-context-changing-relations-v2-delayed-query", "stream_protocol": "delayed_queries_v2", "seeds": [2011, 2111, 2203], "train_episodes": 512, "test_episodes": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 12, "redundant_probability": 0.4, "revision_probability": 0.35, "single_noise_probability": 0.25, "query_block_size": 4, "epochs": 8, "batch_size": 64, "learning_rate": 0.003, "hidden_sizes": {"rnn": 32, "gru": 20, "rsn_v0_1": 16}, "rsn_concepts": 12}`
- Environment: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8, "threads": 4}`
- Dataset: each independent episode initializes all context×subject×relation slots, then applies redundant facts, duplicated true revisions (including some reversions), or one-off contradictory noise; queries test initial, changed, noisy, redundant and final relations.
- Neural training: AdamW, same episodes/epochs/batches/seeds; weight decay 0.01, gradient clipping 1.0; RSN reimplementation uses 12 learned prototypes. The event memory has no learned weights; online processing time is its adaptation cost.
- Query protocol: `delayed_queries_v2` interleaves four distinct relationship events before querying those relationships, avoiding an immediate answer cue after an update. The initial pilot used immediate queries and was superseded after a leakage review.

## Mean ± sample SD across three seeds

- **rnn**: overall 0.0910 ± 0.0057; by query initial=0.085 redundant=0.136 revision=0.176 noise=0.078 final=0.082; inference 0.028 ± 0.009s. train 1.90 ± 0.49s; params 2284; sampled RSS 351809536 bytes.
- **gru**: overall 0.1004 ± 0.0005; by query initial=0.089 redundant=0.185 revision=0.259 noise=0.078 final=0.084; inference 0.063 ± 0.008s. train 4.76 ± 0.23s; params 3072; sampled RSS 359535957 bytes.
- **rsn_v0_1**: overall 0.0840 ± 0.0018; by query initial=0.084 redundant=0.091 revision=0.078 noise=0.086 final=0.083; inference 0.191 ± 0.013s. train 12.67 ± 0.94s; params 2988; sampled RSS 359550976 bytes.
- **edrn_v02**: overall 1.0000 ± 0.0000; by query initial=1.000 redundant=1.000 revision=1.000 noise=1.000 final=1.000; inference 0.045 ± 0.005s. committed writes/observations 0.770; state size estimate 4704 bytes; params 0; online processing 0.045s.
- **last_write**: overall 0.9340 ± 0.0018; by query initial=1.000 redundant=1.000 revision=1.000 noise=0.000 final=0.927; inference 0.034 ± 0.004s. committed writes/observations 1.000; state size estimate 4480 bytes; params 0; online processing 0.034s.

- Statistical note: only three seeds; query-type results are paired by seed. This is a synthetic symbolic relational task; the EDRN gate is tailored to the explicitly repeated-revision/isolated-noise protocol.
- Decision: compare event gating with last-write storage and learned temporal baselines. Do not claim superiority beyond this task.
- Next: change revision/noise patterns, remove the repeated-revision cue, test memory capacity and transfer to unseen concept IDs.
- Raw record: `results\raw\M03-EDRN-CONTINUAL-RELATIONAL-CPU-V03_20261202_185954.json`
