> **Configuration correction:** the config metadata says 13 candidates, but the runner passed the full 274-key training memory. All reported chance values use the actual 274-candidate pool (1/274). The 13 test identities and 26 test prompt rows are unchanged.

# M10-TOKEN-LEVEL-RETRIEVAL-V08R1

Question: Does token-level cross-attention replicate V08 retrieval performance on new seeds? Fresh-seed replication with three new seeds; 274 training-only speaker keys and paired last-utterance payloads; four train and two held-out query templates; 600 optimizer steps per seed. Retrieval is evaluated before copying.

## Results (mean ± sample SD)

| Train retrieval | Held-out retrieval | Shuffled-key control | Chance | Train seconds | Parameters |
|---:|---:|---:|---:|---:|---:|
| 0.3075 ± 0.2358 | 0.0897 ± 0.0588 | 0.0385 ± 0.0385 | 0.0036 | 258.6675 ± 13.5645 | 33,249 |

Held-out exact-key oracle: 1.0000. Cold-start speakers: 26; no memory payload exists for them, so they are reported as coverage exclusions.
- Evaluation uses supplied speaker labels in text questions and does not evaluate learned text extraction.
- Gate: held-out retrieval must exceed chance on all three seeds before reconnecting the pointer decoder.
- Decision: each seed is nominally above uniform chance, but this does not reproduce V08 magnitude. Mean is 9.0% ± 5.9% vs V08 50.0% ± 34.2%; shuffled-key control mean is 3.8% ± 3.8%. Treat retrieval as unstable; no pointer integration yet.

Raw: `results\raw\M10-TOKEN-LEVEL-RETRIEVAL-V08R1_20261214_211421.json`
Runner/config: `scripts/run_m10_token_level_retrieval_v08.py`, `experiment_configs/m10_token_level_retrieval_v08r1.json`
