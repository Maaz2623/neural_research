> **Configuration correction:** the config metadata says 13 candidates, but the runner passed the full 274-key training memory. All reported chance values use the actual 274-candidate pool (1/274). The 13 test identities and 26 test prompt rows are unchanged.

# M10-TOKEN-LEVEL-RETRIEVAL-V08

Question: Does token-level cross-attention improve retrieval over mean-pooled selectors? Three fresh seeds; 274 training-only speaker keys and paired last-utterance payloads; four train and two held-out query templates; 600 optimizer steps per seed. Retrieval is evaluated before copying.

## Results (mean ± sample SD)

| Train retrieval | Held-out retrieval | Shuffled-key control | Chance | Train seconds | Parameters |
|---:|---:|---:|---:|---:|---:|
| 0.6454 ± 0.4025 | 0.5000 ± 0.3419 | 0.0385 ± 0.0385 | 0.0036 | 297.0186 ± 27.7192 | 33,249 |

Held-out exact-key oracle: 1.0000. Cold-start speakers: 26; no memory payload exists for them, so they are reported as coverage exclusions.
- Evaluation uses supplied speaker labels in text questions and does not evaluate learned text extraction.
- Gate: held-out retrieval must exceed chance on all three seeds before reconnecting the pointer decoder.
- Initial above-chance screen passed, but fresh-seed V08R1 did not reproduce the high scores: 7.7%, 15.4%, and 3.8% held-out retrieval (mean 9.0% ± 5.9%). Treat V08 as a high-variance pilot; do not integrate the pointer yet. See `M10-TOKEN-LEVEL-RETRIEVAL-V08R1_20261214_211421.md`.

Raw: `results\raw\M10-TOKEN-LEVEL-RETRIEVAL-V08_20261214_205923.json`
Runner/config: `scripts/run_m10_token_level_retrieval_v08.py`, `experiment_configs/m10_token_level_retrieval_v08.json`
