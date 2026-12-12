# NATURAL-TEXT-RETRIEVAL-RELIABILITY-V22 — temporal retrieval reliability calibration

For each corpus, index counts use the first 75% of bytes. Fit reliability prediction on positions 75–90%; evaluate on the final 10%. All prediction features are available without the current target: log support, normalized entropy, top-byte share, and selected n-gram order. The logistic predictor is trained only on the calibration segment; the final segment is untouched.

| Corpus | Calibration accuracy | Test accuracy | Constant prior Brier / ECE | Top-share Brier / ECE | Logistic Brier / ECE / AUC |
|---|---:|---:|---:|---:|---:|
| Tiny Shakespeare | 0.509 | 0.483 | 0.2504 / 0.0258 | 0.2095 / 0.0927 | 0.1851 / 0.0271 / 0.7961 |
| Frankenstein | 0.576 | 0.564 | 0.2461 / 0.0123 | 0.1751 / 0.0503 | 0.1712 / 0.0203 / 0.8221 |

## Tiny Shakespeare strata

| Slice | n | Accuracy | Mean support | Mean entropy | Mean top share | Predicted reliability |
|---|---:|---:|---:|---:|---:|---:|
| exact_order | 101529 | 0.507 | 4.527 | 0.230 | 0.567 | 0.521 |
| backoff | 10006 | 0.240 | 4.450 | 0.162 | 0.664 | 0.303 |
| support_low | 2325 | 0.440 | 0.693 | 0.000 | 1.000 | 0.760 |
| support_high | 109210 | 0.484 | 4.602 | 0.228 | 0.567 | 0.496 |
| entropy_low | 53637 | 0.666 | 3.892 | 0.086 | 0.820 | 0.701 |
| entropy_high | 57898 | 0.313 | 5.102 | 0.351 | 0.350 | 0.316 |

## Frankenstein strata

| Slice | n | Accuracy | Mean support | Mean entropy | Mean top share | Predicted reliability |
|---|---:|---:|---:|---:|---:|---:|
| exact_order | 41860 | 0.566 | 3.978 | 0.200 | 0.613 | 0.577 |
| backoff | 1025 | 0.478 | 3.382 | 0.162 | 0.656 | 0.465 |
| support_low | 1054 | 0.646 | 0.693 | 0.000 | 1.000 | 0.851 |
| support_high | 41831 | 0.562 | 4.046 | 0.204 | 0.604 | 0.567 |
| entropy_low | 24571 | 0.757 | 3.588 | 0.087 | 0.818 | 0.770 |
| entropy_high | 18314 | 0.304 | 4.468 | 0.349 | 0.340 | 0.311 |

## Cross-corpus calibration transfer

| Predictor trained on | Evaluated on | Brier | ECE | AUC |
|---|---|---:|---:|---:|
| Tiny Shakespeare | Frankenstein | 0.1725 | 0.0252 | 0.8198 |
| Frankenstein | Tiny Shakespeare | 0.1925 | 0.0590 | 0.7892 |

**Interpretation:** useful gate inputs should predict correctness on the untouched final time segment beyond a constant rate and the raw top-share confidence. Calibration alone is not proof that gating improves NLL; next integrate the frozen predictor into an LM mixture without using evaluation targets.

Raw: `results/raw/NATURAL-TEXT-RETRIEVAL-RELIABILITY-V22_20261212_235005.json`