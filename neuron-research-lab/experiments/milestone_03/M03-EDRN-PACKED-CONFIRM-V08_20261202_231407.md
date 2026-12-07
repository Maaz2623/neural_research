# M03-EDRN-PACKED-CONFIRM-V08

- Started UTC: 2026-12-02T17:44:05.507503+00:00
- Config: `{"experiment_id": "M03-EDRN-PACKED-CONFIRM-V08", "milestone": 3, "benchmark": "continual-relations-repeated-evidence-delayed-recall", "reference_config": "m03_edrn_confidence_confirm_v07.json", "paired_neural_run": "M03-EDRN-CONFIDENCE-CONFIRM-V07_20261202_230955.json", "seeds": [5101, 5209, 5303, 5407, 5501], "test_episodes": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 108, "redundant_probability": 0.3, "revision_probability": 0.35, "noise_probability": 0.35, "support_threshold": 2, "evidence_window": 24}`
- Environment: `{"paired_neural_result": "M03-EDRN-CONFIDENCE-CONFIRM-V07_20261202_230955.json", "platform": "Windows-11-10.0.26300-SP0", "python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "torch": "2.15.0+cpu", "numpy": "2.3.0", "device": "cpu"}`
- Research question: can packed per-slot evidence state preserve v0.3 behavior while reducing memory and processing overhead?
- Hypothesis: primitive arrays will reduce Python object overhead without changing the v0.3 update decisions.
- Protocol: exact same five held-out seeds and generated test episodes as V07. The recurrent baseline scores are paired from V07, not retrained. Memory policies are replayed directly on identical streams.
- Representation: dense fixed-slot arrays encode stable value, provisional value, support count, and evidence timestamp. This introduces a bounded, known slot universe and is not directly applicable to unbounded entities without an allocation layer.

## Mean ± sample SD across five paired seeds

- **edrn_v02**: accuracy 0.3778±0.0040; writes 36.4; state estimate 5648 B; processing 0.000080s/episode.
- **edrn_v03**: accuracy 0.4729±0.0065; writes 42.5; state estimate 9701 B; processing 0.000084s/episode.
- **edrn_v04_packed**: accuracy 0.4729±0.0065; writes 42.5; state estimate 562 B; processing 0.000091s/episode.
- **last_write**: accuracy 0.6651±0.0051; writes 144.0; state estimate 4480 B; processing 0.000050s/episode.
- **rnn**: accuracy 0.0815±0.0055; params 2284; train 3.06s; inference 0.029s; sampled RSS 406082355 B (paired V07 run).
- **gru**: accuracy 0.0825±0.0048; params 3072; train 6.61s; inference 0.069s; sampled RSS 402235392 B (paired V07 run).
- **lstm**: accuracy 0.0832±0.0047; params 4012; train 1.99s; inference 0.035s; sampled RSS 412018278 B (paired V07 run).

- State-size caveat: packed representation includes four array headers and buffers via `sys.getsizeof`; dictionary estimates include Python keys and values. This is comparable as an in-process object estimate, but excludes interpreter/shared runtime overhead and is not peak RSS.
- Decision: keep packed storage only if replayed behavior matches v0.3 and its measured resource profile improves. This benchmark does not test open-world slot creation or unseen IDs.
- Paired recurrent baseline source: `M03-EDRN-CONFIDENCE-CONFIRM-V07_20261202_230955.json`
- Raw record: `results\raw\M03-EDRN-PACKED-CONFIRM-V08_20261202_231407.json`
