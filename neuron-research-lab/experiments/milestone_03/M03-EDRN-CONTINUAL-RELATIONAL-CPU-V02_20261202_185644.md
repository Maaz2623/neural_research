# M03-EDRN-CONTINUAL-RELATIONAL-CPU-V02

- Start UTC: 2026-12-02T13:26:44.227118+00:00
- Research question: can event-triggered relational storage retain and revise multiple changing relationships under repeated facts and single-event noise?
- Hypothesis: EDRN v0.2 will retain unchanged relations, commit corroborated revisions, and ignore isolated corrupt observations while making fewer committed state writes than last-write memory.
- Configuration: `{"experiment_id": "M03-EDRN-CONTINUAL-RELATIONAL-CPU-V02", "milestone": 3, "benchmark": "multi-context-changing-relations-v1", "seeds": [1601, 1709, 1801], "train_episodes": 512, "test_episodes": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 12, "redundant_probability": 0.4, "revision_probability": 0.35, "single_noise_probability": 0.25, "epochs": 8, "batch_size": 64, "learning_rate": 0.003, "hidden_sizes": {"rnn": 32, "gru": 20, "rsn_v0_1": 16}, "rsn_concepts": 12}`
- Environment: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8, "threads": 4}`
- Dataset: each independent episode initializes all context×subject×relation slots, then applies redundant facts, duplicated true revisions (including some reversions), or one-off contradictory noise; queries test initial, changed, noisy, redundant and final relations.
- Neural training: AdamW, same episodes/epochs/batches/seeds; weight decay 0.01, gradient clipping 1.0; RSN reimplementation uses 12 learned prototypes. The event memory has no learned weights; online processing time is its adaptation cost.

## Mean ± sample SD across three seeds

- **rnn**: overall 0.1815 ± 0.0028; by query initial=0.090 redundant=0.990 revision=0.994 noise=0.001 final=0.088; inference 0.031 ± 0.003s. train 2.21 ± 0.27s; params 2284; sampled RSS 351248384 bytes.
- **gru**: overall 0.1590 ± 0.0087; by query initial=0.087 redundant=0.714 revision=0.882 noise=0.033 final=0.085; inference 0.067 ± 0.008s. train 5.04 ± 0.37s; params 3072; sampled RSS 359298389 bytes.
- **rsn_v0_1**: overall 0.0841 ± 0.0030; by query initial=0.084 redundant=0.084 revision=0.085 noise=0.078 final=0.085; inference 0.220 ± 0.043s. train 12.05 ± 0.80s; params 2988; sampled RSS 360972288 bytes.
- **edrn_v02**: overall 1.0000 ± 0.0000; by query initial=1.000 redundant=1.000 revision=1.000 noise=1.000 final=1.000; inference 0.045 ± 0.012s. committed writes/observations 0.770; state size estimate 4704 bytes; params 0; online processing 0.045s.
- **last_write**: overall 0.9318 ± 0.0011; by query initial=1.000 redundant=1.000 revision=1.000 noise=0.000 final=0.926; inference 0.041 ± 0.005s. committed writes/observations 1.000; state size estimate 4480 bytes; params 0; online processing 0.041s.

- Statistical note: only three seeds; query-type results are paired by seed. This is a synthetic symbolic relational task; the EDRN gate is tailored to the explicitly repeated-revision/isolated-noise protocol.
- Decision: compare event gating with last-write storage and learned temporal baselines. Do not claim superiority beyond this task.
- Next: change revision/noise patterns, remove the repeated-revision cue, test memory capacity and transfer to unseen concept IDs.
- Raw record: `results\raw\M03-EDRN-CONTINUAL-RELATIONAL-CPU-V02_20261202_185644.json`
