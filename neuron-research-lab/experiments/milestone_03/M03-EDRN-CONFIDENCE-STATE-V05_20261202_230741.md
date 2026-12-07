# M03-EDRN-CONFIDENCE-STATE-V05

- Started UTC: 2026-12-02T17:37:41.542220+00:00
- Config: `{"experiment_id": "M03-EDRN-CONFIDENCE-STATE-V05", "milestone": 3, "benchmark": "continual-relations-repeated-evidence-delayed-recall", "seeds": [4109, 4201, 4303], "train_episodes": 512, "test_episodes": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 108, "redundant_probability": 0.3, "revision_probability": 0.35, "noise_probability": 0.35, "support_threshold": 2, "evidence_window": 12, "epochs": 10, "batch_size": 64, "learning_rate": 0.003, "hidden_sizes": {"rnn": 32, "gru": 20, "lstm": 20}}`
- Environment: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8, "threads": 4}`
- Research question: does a provisional relationship with accumulating evidence improve continual updating under delayed recall?
- Hypothesis: v0.3 will retain real revisions when later observations corroborate them and reject one-off noise when the stable value recurs.
- Representation change: retain a stable slot→value map plus a provisional candidate per slot with support count and last-evidence step. Matching candidate observations accumulate across unrelated events; an observation of the stable value cancels the candidate; stale evidence expires after the configured horizon; threshold commits the candidate.
- Data: 36 initial bindings, 108 online updates over 36 slots, then delayed queries of every slot. True revisions change persistent truth; noise changes only the observation; later redundant observations can therefore provide independent temporal evidence. Train/test streams are independently generated.
- Neural baselines use identical train episodes, test episodes, splits, seed list, epochs, batches, optimizer and evaluation queries. Memory baselines are algorithmic references, not trained models.
- Metrics: final delayed-recall accuracy, train and inference time, parameter count, sampled peak RSS for learned models; event processing time, writes, and approximate Python state size for memory rules. Timing is CPU-only.

## Mean ± sample SD across seeds

- **edrn_v02**: accuracy 0.3759±0.0063; params 0; writes 36.5; state estimate 5648 B; processing 0.000165±0.000044s/episode.
- **edrn_v03**: accuracy 0.4321±0.0068; params 0; writes 40.1; state estimate 9907 B; processing 0.000150±0.000015s/episode.
- **last_write**: accuracy 0.6710±0.0046; params 0; writes 144.0; state estimate 4480 B; processing 0.000094±0.000025s/episode.
- **rnn**: accuracy 0.0828±0.0023; params 2284; train 3.01±0.76s; inference 0.028±0.004s; sampled RSS 390772053 B.
- **gru**: accuracy 0.0841±0.0053; params 3072; train 6.52±0.21s; inference 0.070±0.013s; sampled RSS 389632000 B.
- **lstm**: accuracy 0.0853±0.0033; params 4012; train 1.63±0.06s; inference 0.040±0.003s; sampled RSS 400095915 B.

- Interpretation: benchmark-specific evidence only; EDRN v0.3 has a hand-coded exact-ID gate, and the generator gives persistent revisions future chances for corroboration. No general language-learning or open-world inference is tested.
- Decision: retain v0.3 only if it improves the accuracy/resource trade-off over v0.2 and last-write; neural comparisons are same-task trained baselines.
- Next: test transfer to unseen relation/value IDs and robustness when genuine revisions do not recur, after reviewing the observed frontier.
- Raw record: `results\raw\M03-EDRN-CONFIDENCE-STATE-V05_20261202_230741.json`
