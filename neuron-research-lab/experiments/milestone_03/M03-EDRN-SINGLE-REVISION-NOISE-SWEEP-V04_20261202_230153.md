# M03-EDRN-SINGLE-REVISION-NOISE-SWEEP-V04

- Started UTC: 2026-12-02T17:31:45.791283+00:00
- Configuration: `{"experiment_id": "M03-EDRN-SINGLE-REVISION-NOISE-SWEEP-V04", "milestone": 3, "benchmark": "multi-context-single-event-revision-noise-sweep", "seeds": [3109, 3203, 3301, 3407, 3511], "episodes_per_seed": 256, "contexts": 3, "subjects": 6, "relations": 2, "values": 12, "updates_per_episode": 36, "revision_probability": 0.35, "noise_rates": [0.05, 0.15, 0.25, 0.35], "query_block_size": 4}`
- Environment: `{"python": "3.13.4 (tags/v3.13.4:8a526ec, Jun  3 2025, 17:46:04) [MSC v.1943 64 bit (AMD64)]", "platform": "Windows-11-10.0.26300-SP0", "numpy": "2.3.0", "device": "cpu", "logical_cpus": 8}`
- Research question: does EDRN v0.2 retain an advantage when the repeated-revision cue is removed and the rate of contradictory noise varies?
- Hypothesis: the immediate-duplicate confirmation rule will reject genuine single-event revisions; last-write will accept revisions but be corrupted by one-off noise.
- Protocol: each true revision and each noise event is one observation, indistinguishable in its slot/value encoding. Four distinct slots are updated before queries. Noise rate varies while revision rate remains fixed at the configured value; redundant events take the remaining probability. Five seeds; 256 independent episodes per seed and condition.
- Metrics: query accuracy by event class, state-size estimate, committed writes, and CPU stream-processing time. State size is a Python object estimate, not process peak memory.

## Mean ± sample SD over five seeds

- Noise 0.05, **edrn_v02**: total 0.7540±0.0065; initial 1.000±0.000; redundant 0.858±0.006; revision 0.013±0.002; noise 0.869±0.016; final 0.701±0.008; state 4711 B; writes 36.0; stream time 0.0433±0.0022s.
- Noise 0.05, **last_write**: total 0.9721±0.0015; initial 1.000±0.000; redundant 1.000±0.000; revision 1.000±0.000; noise 0.000±0.000; final 0.967±0.001; state 4480 B; writes 72.0; stream time 0.0352±0.0020s.
- Noise 0.15, **edrn_v02**: total 0.7524±0.0047; initial 1.000±0.000; redundant 0.856±0.009; revision 0.012±0.002; noise 0.858±0.012; final 0.699±0.005; state 4714 B; writes 36.0; stream time 0.0410±0.0033s.
- Noise 0.15, **last_write**: total 0.9176±0.0015; initial 1.000±0.000; redundant 1.000±0.000; revision 1.000±0.000; noise 0.000±0.000; final 0.904±0.003; state 4480 B; writes 72.0; stream time 0.0349±0.0043s.
- Noise 0.25, **edrn_v02**: total 0.7564±0.0038; initial 1.000±0.000; redundant 0.859±0.003; revision 0.014±0.001; noise 0.867±0.011; final 0.704±0.007; state 4717 B; writes 36.0; stream time 0.0462±0.0045s.
- Noise 0.25, **last_write**: total 0.8628±0.0007; initial 1.000±0.000; redundant 1.000±0.000; revision 1.000±0.000; noise 0.000±0.000; final 0.839±0.002; state 4480 B; writes 72.0; stream time 0.0362±0.0029s.
- Noise 0.35, **edrn_v02**: total 0.7575±0.0034; initial 1.000±0.000; redundant 0.859±0.004; revision 0.014±0.001; noise 0.860±0.007; final 0.707±0.003; state 4717 B; writes 36.0; stream time 0.0385±0.0011s.
- Noise 0.35, **last_write**: total 0.8059±0.0022; initial 1.000±0.000; redundant 1.000±0.000; revision 1.000±0.000; noise 0.000±0.000; final 0.770±0.003; state 4480 B; writes 72.0; stream time 0.0302±0.0008s.

- Interpretation: report empirical outcomes only; the protocol makes revision and noise locally unidentifiable, so any distinction requires additional temporal evidence, metadata, or a task prior.
- Decision: determine whether v0.2 is a useful noise filter or a generally better continual memory. Do not generalize beyond this symbolic stream.
- Next: if the measured trade-off matches the hypothesis, test an explicit bounded-evidence/confidence rule against v0.2 and last-write under matched event statistics.
- Raw result: `results\raw\M03-EDRN-SINGLE-REVISION-NOISE-SWEEP-V04_20261202_230153.json`
