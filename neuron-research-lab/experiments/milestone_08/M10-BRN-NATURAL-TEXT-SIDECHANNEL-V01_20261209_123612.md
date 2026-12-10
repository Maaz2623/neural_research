# M10 BRN natural-text side-channel V01

- Date: 2026-12-09; 3 paired seeds; CPU PyTorch; 180 steps/route, 8 parser epochs; 58,048 base decoder parameters (plus parser).
- Data: Tiny Shakespeare chronological 90/10 byte split plus generated relational facts and held-out ledger queries. Each route trained on the same mixture of QA byte targets and prose next-byte batches. Memory hints enter answer generation only; ordinary prose receives no retrieved hint. Six routes were paired per seed.
- Parser held-out field accuracy averaged 98.19%.

## Results (mean ± sample SD)

| Route | Exact free fact answer | Shakespeare validation PPL | Decoder training seconds/seed |
|---|---:|---:|---:|
| direct | 0.00% ± 0.00 pp | 13.88 ± 0.14 | 26.1 |
| last_write | 0.12% ± 0.20 pp | 13.74 ± 0.10 | 29.2 |
| brn_global | 0.17% ± 0.30 pp | 13.73 ± 0.10 | 27.5 |
| brn_confidence | 3.41% ± 0.89 pp | 13.45 ± 0.05 | 28.8 |
| edrn_v04_global | 0.12% ± 0.20 pp | 13.78 ± 0.12 | 34.0 |
| edrn_v04_stability_confidence | 5.50% ± 2.21 pp | 12.96 ± 0.06 | 35.1 |

## Interpretation

Confidence-routed BRN improves controlled free fact answer generation over no-memory direct decoding, while this intervention does not route BRN into ordinary prose positions. Therefore the Shakespeare PPL column is a side metric for the jointly trained decoder, not evidence that BRN improves natural-language modeling. Three seeds are screening evidence. This is a BRN language-facing prototype, but open-ended prose generation conditioned usefully by BRN remains unproven.

The runner completed all 18 paired route-seed records, but exited during report finalization due a config key mismatch; this report is reconstructed from the saved per-seed partial JSON, which is preserved. Raw source: `results/raw/M10-BRN-NATURAL-TEXT-SIDECHANNEL-V01_PARTIAL_20261209_123612.json`. Config: `experiment_configs/m10_brn_natural_text_sidechannel_v01.json`. Runner: `scripts/run_m10_edrn_free_byte_generation_v01.py`.
