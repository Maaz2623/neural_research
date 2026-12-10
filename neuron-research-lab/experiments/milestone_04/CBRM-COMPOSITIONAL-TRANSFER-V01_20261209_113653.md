# CBRM compositional transfer V01

- Date: 20261209_113653; seeds: [8101, 8107, 8113, 8119, 8129]; 10 repeated shared streams/seed.
- Held out four compositional spellings from training vocabulary; values are written to memory as UTF-8 strings. Test queries retrieve from the same relation slots. Twelve of 48 slots receive one isolated contradictory write.
- This tests exact storage/retrieval generalization to unseen strings, not neural inference of an unstored string. Categorical unknown is explicitly counted wrong.

## Results

| Method | Exact retrieval |
|---|---:|
| cbrm | 91.67% ± 0.00 pp |
| last_write | 68.83% ± 0.73 pp |
| edrn | 91.67% ± 0.00 pp |
| categorical_unknown | 91.67% ± 0.00 pp |

CBRM mean estimated state: 9496 bytes; mean runtime/seed: 0.0037 s. See raw per-seed data: `results\raw\CBRM-COMPOSITIONAL-TRANSFER-V01_20261209_113653.json`.

## Interpretation

If CBRM wins on held-out spellings, that is expected from storing strings directly and is not evidence of compositional inference. Its useful question is robustness and cost relative to categorical memory. Results do not establish language generation.
