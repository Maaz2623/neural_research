# M10-CHARACTER-CNN-KEY-CLASSIFIER-V10

Three seeds; 274 closed-set speaker keys, 26 held-out prompts from 13 known identities, 600 optimizer updates, four train and two held-out templates. Chance is 1/274=0.0036; lexical exact-match oracle is 100% and not learned.

| Train retrieval | Held-out retrieval | Seconds | Peak RSS | Parameters |
|---:|---:|---:|---:|---:|
| 0.9635 ± 0.0071 | 0.8974 ± 0.0888 | 5.5096 ± 1.2827 | 320316757.3333 ± 4000780.1000 | 60,082 |

Compare to V09: mean-pool classifier 0% held-out at 1.74s/seed; cross-attention 21.8% ± 31.1% at 218.8s/seed and 33,249 parameters. This is a closed-set key classifier, not dynamic retrieval or language generation.

Decision: promising; fresh replicate before copy integration.

Raw: `results\raw\M10-CHARACTER-CNN-KEY-CLASSIFIER-V10_20261214_222410.json`
