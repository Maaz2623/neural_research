# M03-EDRN-CONFIDENCE-CONFIRM-V07

- Started UTC: 2026-12-02T17:39:55.081720+00:00
- Config: `{"experiment_id": "M03-EDRN-CONFIDENCE-CONFIRM-V07", "milestone": 3, "benchmark": "continual-relations-repeated-evidence-delayed-recall", "seeds": [5101, 5209, 5303, 5407, 5501], "train_episodes": 512, "test_episodes": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 108, "redundant_probability": 0.3, "revision_probability": 0.35, "noise_probability": 0.35, "support_threshold": 2, "evidence_window": 24, "epochs": 10, "batch_size": 64, "learning_rate": 0.003, "hidden_sizes": {"rnn": 32, "gru": 20, "lstm": 20}}`
- Environment: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8, "threads": 4}`
- Research question: does a provisional relationship with accumulating evidence improve continual updating under delayed recall?
- Hypothesis: v0.3 will retain real revisions when later observations corroborate them and reject one-off noise when the stable value recurs.
- Representation change: retain a stable slot→value map plus a provisional candidate per slot with support count and last-evidence step. Matching candidate observations accumulate across unrelated events; an observation of the stable value cancels the candidate; stale evidence expires after the configured horizon; threshold commits the candidate.
- Data: 36 initial bindings, 108 online updates over 36 slots, then delayed queries of every slot. True revisions change persistent truth; noise changes only the observation; later redundant observations can therefore provide independent temporal evidence. Train/test streams are independently generated.
- Neural baselines use identical train episodes, test episodes, splits, seed list, epochs, batches, optimizer and evaluation queries. Memory baselines are algorithmic references, not trained models.
- Metrics: final delayed-recall accuracy, train and inference time, parameter count, sampled peak RSS for learned models; event processing time, writes, and approximate Python state size for memory rules. Timing is CPU-only.

## Mean ± sample SD across seeds

- **edrn_v02**: accuracy 0.3778±0.0040; params 0; writes 36.4; state estimate 5648 B; processing 0.000132±0.000018s/episode.
- **edrn_v03**: accuracy 0.4729±0.0065; params 0; writes 42.5; state estimate 9701 B; processing 0.000134±0.000021s/episode.
- **last_write**: accuracy 0.6651±0.0051; params 0; writes 144.0; state estimate 4480 B; processing 0.000075±0.000007s/episode.
- **rnn**: accuracy 0.0815±0.0055; params 2284; train 3.06±0.41s; inference 0.029±0.003s; sampled RSS 406082355 B.
- **gru**: accuracy 0.0825±0.0048; params 3072; train 6.61±0.10s; inference 0.069±0.010s; sampled RSS 402235392 B.
- **lstm**: accuracy 0.0832±0.0047; params 4012; train 1.99±0.83s; inference 0.035±0.005s; sampled RSS 412018278 B.

- Interpretation: benchmark-specific evidence only; EDRN v0.3 has a hand-coded exact-ID gate, and the generator gives persistent revisions future chances for corroboration. No general language-learning or open-world inference is tested.
- Decision: retain v0.3 only if it improves the accuracy/resource trade-off over v0.2 and last-write; neural comparisons are same-task trained baselines.
- Next: test transfer to unseen relation/value IDs and robustness when genuine revisions do not recur, after reviewing the observed frontier.
- Raw record: `results\raw\M03-EDRN-CONFIDENCE-CONFIRM-V07_20261202_230955.json`
