# NATURAL-TEXT-UNSUPERVISED-TARGET-NORMALIZATION-GATE-V26 — unlabeled target normalization

Five fresh seeds `[27601, 27607, 27613, 27617, 27623]`. Gate weights are fit on source-corpus calibration labels and frozen. Compare source-trained feature normalization with mean/scale estimated from target calibration features only (no target labels), fixed α=.93, and a source-calibrated scalar. Seven de-duplicated features: `['log_support', 'top_share', 'selected_order_div_4', 'gru_entropy', 'memory_entropy', 'kl_gru_memory', 'argmax_agreement']`. The gate has 145 parameters.

This tests test-time covariate adaptation, not zero-shot transfer. Adaptive likelihood-trained retrieval gates are known prior work; see [related work](../../docs/retrieval_fusion_related_work.md).
The GRU uses hidden size 24, 120 AdamW updates, batch 16, context 96, learning rate 0.001; each source gate and scalar use 100 calibration NLL steps (gate width 16, learning rate 0.01). The order-4 compact byte index is built from the source/target training prefix only.
Chronological splits are 80/10/10. Frankenstein: 428,891 bytes, 343,112 train, 42,889 calibration, 42,890 test. Shakespeare: 1,115,394 bytes, 892,315 train, 111,539 calibration, 111,540 test. Calibration and test sample every third byte; target scaling reads only target calibration features and never target labels.

## Target test: frankenstein → shakespeare

| Route | NLL mean ± SD | Accuracy mean ± SD | Mean α |
|---|---:|---:|---:|
| gru_only | 3.36031 ± 0.02728 | 0.1479 ± 0.0001 | 0.000 ± 0.000 |
| fixed_0.93 | 2.00068 ± 0.00567 | 0.4909 ± 0.0001 | 0.930 ± 0.000 |
| transferred_scalar | 1.99167 ± 0.00574 | 0.4909 ± 0.0001 | 0.918 ± 0.001 |
| source_normalized_gate | 1.98898 ± 0.04357 | 0.4910 ± 0.0001 | 0.947 ± 0.026 |
| target_normalized_gate | 1.95212 ± 0.00642 | 0.4910 ± 0.0001 | 0.914 ± 0.001 |

- Target-normalized gate minus source-normalized gate: -0.03686 ± 0.04010 nats/byte; ≥.005 gain on 3/5 seeds.
- Target-normalized gate minus fixed: -0.04857 ± 0.00308; ≥.005 gain on 5/5.
- Target-normalized gate minus scalar: -0.03955 ± 0.00286; ≥.005 gain on 5/5.
- Mean absolute standardized feature-mean shift: 0.581; target/source feature-scale ratio: 1.233.

## Target test: shakespeare → frankenstein

| Route | NLL mean ± SD | Accuracy mean ± SD | Mean α |
|---|---:|---:|---:|
| gru_only | 3.13844 ± 0.02637 | 0.1578 ± 0.0013 | 0.000 ± 0.000 |
| fixed_0.93 | 1.53911 ± 0.00143 | 0.5630 ± 0.0003 | 0.930 ± 0.000 |
| transferred_scalar | 1.53795 ± 0.00166 | 0.5631 ± 0.0003 | 0.900 ± 0.001 |
| source_normalized_gate | 1.49709 ± 0.00519 | 0.5628 ± 0.0003 | 0.904 ± 0.020 |
| target_normalized_gate | 1.49589 ± 0.00201 | 0.5627 ± 0.0003 | 0.912 ± 0.001 |

- Target-normalized gate minus source-normalized gate: -0.00120 ± 0.00566 nats/byte; ≥.005 gain on 1/5 seeds.
- Target-normalized gate minus fixed: -0.04322 ± 0.00201; ≥.005 gain on 5/5.
- Target-normalized gate minus scalar: -0.04206 ± 0.00209; ≥.005 gain on 5/5.
- Mean absolute standardized feature-mean shift: 0.401; target/source feature-scale ratio: 0.896.

![Target normalization transfer results](../../results/plots/NATURAL-TEXT-UNSUPERVISED-TARGET-NORMALIZATION-GATE-V26_20261213_004840.svg)

## Compute and environment

- frankenstein index_build_seconds: 1.61 ± 0.17s/seed.
- frankenstein gru_training_seconds: 4.59 ± 0.09s/seed.
- frankenstein calibration_inference_seconds: 1.25 ± 0.07s/seed.
- frankenstein test_inference_seconds: 1.25 ± 0.05s/seed.
- frankenstein index payload estimate 1,502,656 B; post-build RSS delta 3,391,488 ± 2,721,757 B.
- shakespeare index_build_seconds: 3.95 ± 0.08s/seed.
- shakespeare gru_training_seconds: 4.70 ± 0.14s/seed.
- shakespeare calibration_inference_seconds: 3.79 ± 0.17s/seed.
- shakespeare test_inference_seconds: 3.62 ± 0.21s/seed.
- shakespeare index payload estimate 2,743,317 B; post-build RSS delta 5,834,342 ± 2,460,946 B.

Elapsed 194.8s; CPU Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, 15.8 GiB RAM; Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0. GRU+index inference time is reported above; gate-forward latency is not separately timed.

## Decision

**Observed:** the compound criterion fails in Frankenstein→Shakespeare. Target normalization improves ≥.005 over source normalization on 3/5 seeds, while beating fixed/scalar on 5/5 and 5/5. In the reverse direction, it improves over source normalization on 1/5 seeds; it still beats fixed/scalar on 5/5 and 5/5. Target normalization lowers mean NLL by 0.03686 nats/byte and reduces across-seed NLL SD from 0.04357 to 0.00642 in the weak direction, but fails the predeclared requirement to reliably beat source normalization. Accuracy is unchanged.

Target feature statistics are computed from target calibration inputs only; labels are never read for this step. This remains an established retrieval-adaptor evaluation, not a new language-generation architecture. The result supports target-domain feature normalization as a way to stabilize the adaptor against simple fixed/scalar controls, but not a robust improvement over the source-normalized gate itself. Do not increase roadmap credit.

- Config: `experiment_configs/natural_text_target_norm_nll_gate_v26.json`
- Runner: `scripts/run_natural_text_target_norm_nll_gate_v26.py`
- Raw: `results/raw/NATURAL-TEXT-UNSUPERVISED-TARGET-NORMALIZATION-GATE-V26_20261213_004840.json`
- Plot: `results/plots/NATURAL-TEXT-UNSUPERVISED-TARGET-NORMALIZATION-GATE-V26_20261213_004840.svg`
