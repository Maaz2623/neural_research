# M10-CNN-SELECTED-COPY-GENERATION-V11

Three paired seeds; 274 training-only speaker keys and utterance payloads; 13 known test identities, 26 held-out prompts; identical 118,195-parameter address-plus-byte-GRU model; 180 QA/text iterations and 180 corpus next-byte updates per seed. Pointer route uses CNN key probabilities as a byte-copy mixture plus direct retrieval CE. No-memory route ignores address/copy and trains byte prediction.

| Route | Exact answer | Retrieval accuracy | Answer NLL | Held-out byte NLL | Train sec | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | 0.00000 ± 0.00000 | n/a | n/a | 2.40122 ± 0.01154 | 22.38171 ± 0.37292 | 361405098.66667 ± 14445434.88495 | 118,195 |
| CNN pointer | 0.30769 ± 0.07692 | 0.30769 ± 0.07692 | 2.33145 ± 0.01044 | 2.37917 ± 0.00967 | 40.09876 ± 0.53302 | 371190442.66667 ± 105334.38271 | 118,195 |

CNN pointer shuffled-memory exact answer: 0.00000 ± 0.00000. The evaluation uses explicit speaker names in held-out prompts and copies a stored line; it is a retrieval-conditioned exact answer test, not open-ended generation. Generation timing is omitted; do not infer throughput benefit.

Decision: compare exact-answer retrieval separately from ordinary text NLL. No language-quality credit unless held-out byte NLL improves without regression and copying generalizes beyond supplied labels.

Raw: `results\raw\M10-CNN-SELECTED-COPY-GENERATION-V11_20261214_223200.json`
Runner/config: `scripts/run_m10_cnn_selected_copy_generation_v11.py`, `experiment_configs/m10_cnn_selected_copy_generation_v11.json`
