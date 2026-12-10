# M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM

- **Question:** Does a learnable direct-copy logit path help the decoder convert an online memory hint into an answer?
- **Intervention:** Add alpha to the retrieved value's answer logit, where alpha is a trainable scalar. With no memory value, the added vector is zero. This leaves event encoding, Transformer, and answer task unchanged.
- **Primary criterion:** BRN+copy improves at least 5 percentage points over plain BRN, with a positive paired gain on all five fresh seeds.
- **Seeds:** `[31103, 31109, 31127, 31133, 31139]`; 128 training episodes/seed; eight epochs; 12 fresh test episodes ×24 queries/seed; 96 events/episode; 32 values.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU.

## Results (seed mean ± sample SD)

| Condition | Exact answer accuracy | Retrieval accuracy | Parameters | Train s/seed | Estimated memory B | Memory s/episode | Learned copy scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.0333 ± 0.0068 | — | 19264 | 22.41 | 0 | 0.000000 | — |
| last write | 0.2917 ± 0.2252 | 0.6021 | 19264 | 17.93 | 4253 | 0.000209 | — |
| brn | 0.2667 ± 0.2267 | 0.6153 | 19264 | 13.29 | 858 | 0.001003 | — |
| last write gated | 0.4903 ± 0.0856 | 0.6021 | 19265 | 13.84 | 4253 | 0.000209 | 0.356 |
| brn gated | 0.4903 ± 0.1017 | 0.6153 | 19265 | 12.90 | 858 | 0.001003 | 0.348 |

![Five-seed comparison of plain and copy-gated memory conditions.](../../results/plots/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM_20261209_114624.svg)

### Paired differences

- `brn_gated_minus_brn`: +0.2236 ± 0.1425; per seed `[0.3541666666666667, 0.1736111111111111, 0.10416666666666663, 0.39583333333333337, 0.09027777777777779]`
- `last_write_gated_minus_last_write`: +0.1986 ± 0.1475; per seed `[0.3298611111111111, 0.1909722222222222, 0.09027777777777779, 0.3611111111111111, 0.02083333333333326]`
- `brn_gated_minus_last_write_gated`: +0.0000 ± 0.0475; per seed `[0.02430555555555558, -0.0798611111111111, 0.04166666666666663, -0.00347222222222221, 0.01736111111111116]`
- `brn_gated_minus_direct`: +0.4569 ± 0.1039; per seed `[0.3541666666666667, 0.3784722222222222, 0.579861111111111, 0.4166666666666667, 0.5555555555555556]`

Primary criterion met: **True**. Accuracy is one-token synthetic answer accuracy, not natural-language performance. Memory sizes are implementation estimates. The gate is one added scalar parameter. Conditions with and without memory use the same generated streams and query targets within each seed.

Raw data: `results\raw\M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE-CONFIRM_20261209_114624.json`
