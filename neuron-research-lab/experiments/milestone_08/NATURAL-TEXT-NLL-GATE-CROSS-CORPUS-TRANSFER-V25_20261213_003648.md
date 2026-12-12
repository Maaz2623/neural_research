# NATURAL-TEXT-NLL-GATE-CROSS-CORPUS-TRANSFER-V25 — reciprocal frozen-gate transfer

Five fresh paired seeds `[27501, 27503, 27507, 27511, 27517]`. The gate and feature scaling are fit on source-corpus 80/10 segments, then frozen while evaluated on a separately trained target-corpus GRU/index final 10%. Feature vector is de-duplicated to seven inputs: `['log_support', 'top_share', 'selected_order_div_4', 'gru_entropy', 'memory_entropy', 'kl_gru_memory', 'argmax_agreement']`.

The core NLL-trained adaptive retrieval method is established prior work; see [related-work review](../../docs/retrieval_fusion_related_work.md). This study tests whether its learned gate transfers between two held-out corpora.

## Target evaluation: frankenstein → shakespeare

| Route | NLL mean ± SD | Accuracy mean ± SD | Mean α |
|---|---:|---:|---:|
| gru_only | 3.36624 ± 0.02077 | 0.1482 ± 0.0014 | 0.000 ± 0.000 |
| fixed_0.93 | 2.00035 ± 0.00519 | 0.4909 ± 0.0001 | 0.930 ± 0.000 |
| transferred_scalar | 1.99180 ± 0.00527 | 0.4909 ± 0.0001 | 0.919 ± 0.000 |
| transferred_feature_gate | 1.98680 ± 0.03137 | 0.4909 ± 0.0001 | 0.948 ± 0.018 |

- Gate minus fixed .93: -0.01356 ± 0.02854 nats/byte; 3/5 beat it, and 3/5 improve by at least .005.
- Gate minus transferred scalar: -0.00500 ± 0.02858 nats/byte; 3/5 beat it, and 2/5 improve by at least .005.
- Mean target feature shift in source-standardized units: 0.579; gate fit time 2.10s/seed.

## Target evaluation: shakespeare → frankenstein

| Route | NLL mean ± SD | Accuracy mean ± SD | Mean α |
|---|---:|---:|---:|
| gru_only | 3.14462 ± 0.01147 | 0.1611 ± 0.0075 | 0.000 ± 0.000 |
| fixed_0.93 | 1.54022 ± 0.00076 | 0.5631 ± 0.0001 | 0.930 ± 0.000 |
| transferred_scalar | 1.53916 ± 0.00078 | 0.5631 ± 0.0001 | 0.901 ± 0.000 |
| transferred_feature_gate | 1.50062 ± 0.00843 | 0.5627 ± 0.0001 | 0.902 ± 0.026 |

- Gate minus fixed .93: -0.03960 ± 0.00824 nats/byte; 5/5 beat it, and 5/5 improve by at least .005.
- Gate minus transferred scalar: -0.03854 ± 0.00823 nats/byte; 5/5 beat it, and 5/5 improve by at least .005.
- Mean target feature shift in source-standardized units: 0.318; gate fit time 4.84s/seed.

## Source-corpus held-out check

Frankenstein source gate NLL is **1.49278 ± 0.00085** vs **1.53881 ± 0.00078** for its scalar control. Shakespeare source gate NLL is **1.89658 ± 0.00695** vs **1.98264 ± 0.00538**. These source-tail targets were not used for adaptor fitting. Both gates work on their calibration domain; the weak Frankenstein→Shakespeare result is a transfer failure, not a source-fit failure.

![Reciprocal cross-corpus transfer NLL](../../results/plots/NATURAL-TEXT-NLL-GATE-CROSS-CORPUS-TRANSFER-V25_20261213_003648.svg)

## Compute and resources

- frankenstein index_build_seconds: 1.81 ± 0.42s/seed.
- frankenstein gru_training_seconds: 5.06 ± 0.43s/seed.
- frankenstein calibration_inference_seconds: 1.42 ± 0.22s/seed.
- frankenstein test_inference_seconds: 1.46 ± 0.23s/seed.
- frankenstein n-gram payload estimate 1,502,656 B; post-build RSS delta 3,237,478 ± 2,289,324 B.
- shakespeare index_build_seconds: 4.71 ± 0.97s/seed.
- shakespeare gru_training_seconds: 5.05 ± 0.86s/seed.
- shakespeare calibration_inference_seconds: 4.02 ± 0.61s/seed.
- shakespeare test_inference_seconds: 4.25 ± 1.38s/seed.
- shakespeare n-gram payload estimate 2,743,317 B; post-build RSS delta 4,765,286 ± 2,423,996 B.

Whole run elapsed 209.6s on CPU (Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, 8 logical CPUs, 15.8 GiB RAM); Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0. Inference timing covers GRU and index feature generation; gate-forward latency is not separately isolated.

## Interpretation and decision

**Observed decision:** Shakespeare→Frankenstein passes, with ≥.005-nat gains on all five seeds versus both controls. Frankenstein→Shakespeare fails: only 3/5 seeds beat fixed α=.93 and only 2/5 gain ≥.005 vs the source-calibrated scalar. The predeclared requirement of ≥4/5 seeds in both directions fails. Transfer is asymmetric; no pooled score is used. This does not show a new neuron, language architecture, or improved free generation.

**Decision:** keep the gate as a promising direction-dependent retrieval adaptor, not a general solution. Adaptive likelihood-trained retrieval adaptors are established prior work. Next test whether unlabeled target-domain feature normalization can correct the weak Frankenstein→Shakespeare direction while freezing source gate weights. A positive result would still need an independent corpus and free-generation evaluation.

The first V25 invocation aborted after its first seed because a progress-print call passed `flush` to `json.dumps`; it created no result artifact and is excluded. The corrected invocation reran all five seeds.

- Config: `experiment_configs/natural_text_nll_gate_transfer_v25.json`
- Runner: `scripts/run_natural_text_nll_gate_transfer_v25.py`
- Raw: `results/raw/NATURAL-TEXT-NLL-GATE-CROSS-CORPUS-TRANSFER-V25_20261213_003648.json`
- Plot: `results/plots/NATURAL-TEXT-NLL-GATE-CROSS-CORPUS-TRANSFER-V25_20261213_003648.svg`
