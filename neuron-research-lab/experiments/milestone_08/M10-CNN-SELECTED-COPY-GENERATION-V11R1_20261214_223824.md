# M10-CNN-SELECTED-COPY-GENERATION-V11

Three fresh paired seeds; 274 training-only speaker keys and utterance payloads; 13 known test identities, 26 held-out prompts; identical 118,195-parameter address-plus-byte-GRU model; 180 QA/text iterations and 180 corpus next-byte updates per seed. Pointer route uses CNN key probabilities as a byte-copy mixture plus direct retrieval CE. No-memory route ignores address/copy and trains byte prediction.

| Route | Exact answer | Retrieval accuracy | Answer NLL | Held-out byte NLL | Train sec | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | 0.00000 ± 0.00000 | n/a | n/a | 2.40538 ± 0.01032 | 23.64966 ± 3.21050 | 365090133.33333 ± 16527665.20924 | 118,195 |
| CNN pointer | 0.17949 ± 0.11750 | 0.17949 ± 0.11750 | 2.32146 ± 0.01241 | 2.38440 ± 0.00062 | 47.81451 ± 7.20466 | 381281621.33333 ± 6535309.30256 | 118,195 |

CNN pointer shuffled-memory exact answer: 0.01282 ± 0.02221. The evaluation uses explicit speaker names in held-out prompts and copies a stored line; it is a retrieval-conditioned exact answer test, not open-ended generation. Generation timing is omitted; do not infer throughput benefit.

Decision: compare exact-answer retrieval separately from ordinary text NLL. No language-quality credit unless held-out byte NLL improves without regression and copying generalizes beyond supplied labels.

Raw: `results\raw\M10-CNN-SELECTED-COPY-GENERATION-V11R1_20261214_223824.json`
Runner/config: `scripts/run_m10_cnn_selected_copy_generation_v11.py`, `experiment_configs/m10_cnn_selected_copy_generation_v11r1.json`
