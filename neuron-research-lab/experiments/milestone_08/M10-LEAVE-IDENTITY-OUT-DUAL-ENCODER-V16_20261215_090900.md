# M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16

V15 protocol retained exactly: 274 training-text candidate keys; fixed 219/55 identity split; five paired seeds; 600 updates; four train templates; ten held-out templates; all queries scored. CPU only.

| Measure | Mean ± sample SD |
|---|---:|
| Dual encoder, seen identities/new prompts | 0.7270 ± 0.0281 |
| Dual encoder, unseen identities | 0.5844 ± 0.0772 |
| Shuffled key, unseen identities | 0.0229 ± 0.0100 |
| Training retrieval | 0.9913 ± 0.0024 |
| Training seconds | 59.8291 ± 3.4455 |
| Exact lexical key matching, deterministic earliest-longest tie break | 98.1752% |
| Lexically ambiguous queries | 100 |
| Parameters | 37,409 |

Uniform candidate chance: 0.3650%. Paired unseen-identity gain over V15 cross-attention: 40.44 ± 12.99 percentage points; positive on 5/5 shared seeds. Per-template results follow (mean ± sample SD across seeds).

| Test template | Seen identity | Unseen identity |
|---:|---:|---:|
| 0 | 0.3525 ± 0.0930 | 0.2545 ± 0.0843 |
| 1 | 0.8082 ± 0.1039 | 0.6764 ± 0.1202 |
| 2 | 0.5836 ± 0.1371 | 0.4545 ± 0.1391 |
| 3 | 0.9616 ± 0.0332 | 0.8218 ± 0.0648 |
| 4 | 0.7059 ± 0.0983 | 0.5600 ± 0.1146 |
| 5 | 0.6237 ± 0.1168 | 0.4655 ± 0.1376 |
| 6 | 0.7753 ± 0.1280 | 0.6655 ± 0.1352 |
| 7 | 0.6119 ± 0.1453 | 0.4727 ± 0.2021 |
| 8 | 0.9251 ± 0.0454 | 0.7818 ± 0.1292 |
| 9 | 0.9132 ± 0.0371 | 0.7236 ± 0.0325 |

This tests key addressing only; it does not test copying or language loss. The lexical baseline uses prompt text and candidates only; tied longest matches resolve by earliest mention, never by the target label.

Decision: the dual encoder materially improves unseen-key matching over V15 and is much faster, but retrieval remains prompt-sensitive and far below the lexical baseline. It merits one held-out domain/corpus replication, then an end-to-end copy gate if it transfers. No language-model or architecture breakthrough is established.

Raw: `D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/raw/M10-LEAVE-IDENTITY-OUT-DUAL-ENCODER-V16_20261215_090900.json`
Runner/config: `scripts/run_m10_leave_identity_out_dual_encoder_v16.py`, `experiment_configs/m10_leave_identity_out_dual_encoder_v16.json`
