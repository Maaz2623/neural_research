# NATURAL-TEXT-NLL-CALIBRATED-FUSION-FRANKENSTEIN-V24 — NLL-calibrated fusion

**Date:** 20261213_002052 · **Milestone:** 8, language-learning feasibility probe · **Status:** Same-corpus gate gain found; transfer and independent confirmation pending.

## Question and hypothesis

Does predicting the mixture weight from context features and fitting it directly to next-byte negative log likelihood (NLL) improve later text prediction over fixed and scalar-only memory fusion? The hypothesis is that the best retrieval weight changes with support, context ambiguity, GRU uncertainty, and model-memory disagreement. This directly tests the objective mismatch found in V23, where a predictor of top-byte correctness harmed NLL.

## Model and method

The small GRU returns a 256-byte distribution p_LM. A training-only, variable-order byte n-gram index returns p_mem using the longest available 1–4-byte context, backing off when needed. The prediction is p=(1−α)p_LM+αp_mem. The feature route uses α=sigmoid(MLP(z)); z contains log support, normalized memory entropy, memory top-share, selected n-gram order, normalized GRU entropy, a second copy of normalized memory entropy, clipped KL(p_LM‖p_mem), and argmax agreement. The 16-unit tanh MLP has 161 parameters. Feature mean and scale are fit on calibration bytes only. Both the MLP and scalar α control minimize calibration next-byte NLL; test targets never enter fitting. The scalar starts at the fixed α=0.93 and has one trainable parameter.

## Data and reproducibility

- Dataset: `datasets/generated/frankenstein_byte/frankenstein.txt` (428,891 bytes). Chronological split: first 343,112 bytes for GRU/index; next 42,889 for calibration; last 42,890 for test. All retrieval queries use preceding bytes, and the index contains training bytes only.
- Every 3rd byte in calibration and test was sampled, yielding 14,264 calibration and 14,265 test positions per seed. Same sampled positions and corpus split were used for all routes.
- Five paired seeds: `[27401, 27407, 27409, 27427, 27431]`. GRU: 120 AdamW updates, batch 16, context 96, hidden size 24, learning rate 0.001, weight decay 0.0. Gate: 100 AdamW updates, width 16, learning rate 0.01, weight decay 0.001.
- Environment: Windows-11-10.0.26300-SP0; CPU `Intel64 Family 6 Model 142 Stepping 12, GenuineIntel`, 8 logical CPUs, ~15.8 GiB RAM, CPU-only; Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0.
- GRU parameters: 16,192. Index payload estimate: 1,502,758 bytes; measured post-build process RSS increase: 4,416,307 ± 1,011,050 bytes. Mean runtime per seed: index build 1.64 ± 0.17s; GRU fit 4.56 ± 0.29s; feature-gate fit 1.95 ± 0.19s; test batch inference (GRU plus index feature extraction) 1.42 ± 0.14s for ~14.3k bytes. The initial runner mislabeled end-of-run RSS as peak RSS; the preserved JSON has been corrected to `process_rss_end_bytes`, and no peak measurement is claimed.

## Results

Mean ± sample SD across five seeds; lower NLL is better.

| Route | Test NLL (nats/byte) | Byte accuracy | Mean retrieval weight |
|---|---:|---:|---:|
| gru_only | 3.14572 ± 0.01355 | 0.1622 ± 0.0070 | 0.000 ± 0.000 |
| fixed_0.20 | 2.28175 ± 0.00628 | 0.5103 ± 0.0078 | 0.200 ± 0.000 |
| fixed_0.50 | 1.81161 ± 0.00333 | 0.5629 ± 0.0007 | 0.500 ± 0.000 |
| fixed_0.70 | 1.63318 ± 0.00218 | 0.5632 ± 0.0003 | 0.700 ± 0.000 |
| fixed_0.93 | 1.54014 ± 0.00121 | 0.5632 ± 0.0002 | 0.930 ± 0.000 |
| calibrated_scalar_mix | 1.53870 ± 0.00127 | 0.5632 ± 0.0002 | 0.919 ± 0.000 |
| nll_calibrated_gate | 1.49253 ± 0.00127 | 0.5631 ± 0.0002 | 0.916 ± 0.001 |

![Five-seed NLL and paired gate effect](../../results/plots/NATURAL-TEXT-NLL-CALIBRATED-FUSION-FRANKENSTEIN-V24_20261213_002052.svg)

Paired feature-gate NLL differences (negative favors gate):

- vs fixed α=.93: **-0.04761 ± 0.00039 nats/byte**, 5/5 seeds improve; per seed `[-0.04816, -0.04757, -0.04765, -0.04706, -0.04761]`.
- vs calibration-fitted scalar: **-0.04617 ± 0.00042 nats/byte**, 5/5 seeds improve; per seed `[-0.04678, -0.04602, -0.04628, -0.04561, -0.04617]`.
- Accuracy stayed essentially flat: feature gate 0.5631 vs fixed mix 0.5632. The win is probabilistic calibration, not more top-1 bytes.

## Interpretation and decision

The NLL-trained feature gate beats the predeclared fixed mix and the calibration-optimized constant on the untouched temporal tail, exceeding the 0.005-nat criterion on all five seeds. V23's top-1 reliability-as-mixture-weight hypothesis failed; V24 supports the narrower hypothesis that context features can select a better same-corpus interpolation weight when optimized for the actual log-loss objective.

This is a meaningful result for a retrieval-fusion method, **not a breakthrough neuron or language-model architecture**. The n-gram sidecar is non-neural and stores text-derived continuations. The experiment used one corpus and one chronological split; the sampled test positions are temporally correlated. It does not compare the feature gate against a matched Transformer or establish broad language generalization. NLL fell while byte accuracy did not improve. The feature vector accidentally contains memory entropy twice; this redundant input is preserved in V24 and will be removed in V25.

**Decision:** retain the gate as a candidate fusion rule and run a reciprocal cross-corpus transfer experiment with frozen gate weights and calibration statistics. Then replicate on fresh seeds and a distinct held-out text. If transfer fails, diagnose which feature distributions shift before any architecture claims. Do not increase roadmap credit yet.

## Reproduction files

- Config: `experiment_configs/natural_text_nll_calibrated_fusion_v24.json`
- Runner: `scripts/run_natural_text_nll_calibrated_fusion_v24.py`
- Renderer: `scripts/render_natural_text_nll_fusion_v24.py --raw results/raw/NATURAL-TEXT-NLL-CALIBRATED-FUSION-FRANKENSTEIN-V24_20261213_002052.json`
- Raw results: `results/raw/NATURAL-TEXT-NLL-CALIBRATED-FUSION-FRANKENSTEIN-V24_20261213_002052.json`
- Plot: `results/plots/NATURAL-TEXT-NLL-CALIBRATED-FUSION-FRANKENSTEIN-V24_20261213_002052.svg`
