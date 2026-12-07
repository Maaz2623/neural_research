# M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE

- **Question:** Does a learnable direct-copy logit path help the decoder convert an online memory hint into an answer?
- **Intervention:** Add \(lpha\) to the retrieved value's answer logit, where \(lpha\) is a trainable scalar. With no memory value, the added vector is zero. This leaves event encoding, Transformer, and answer task unchanged.
- **Primary criterion:** BRN+copy improves at least 5 percentage points over plain BRN, with a positive paired gain on all five fresh seeds.
- **Seeds:** `[30103, 30109, 30127, 30133, 30139]`; 128 training episodes/seed; eight epochs; 12 fresh test episodes ×24 queries/seed; 96 events/episode; 32 values.
- **Environment:** Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, CPU.

## Results (seed mean ± sample SD)

| Condition | Exact answer accuracy | Retrieval accuracy | Parameters | Train s/seed | Estimated memory B | Memory s/episode | Learned copy scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.0312 ± 0.0115 | — | 19264 | 8.36 | 0 | 0.000000 | — |
| last write | 0.4181 ± 0.1792 | 0.6160 | 19264 | 8.82 | 4266 | 0.000072 | — |
| brn | 0.4049 ± 0.1595 | 0.6292 | 19264 | 9.02 | 858 | 0.000488 | — |
| last write gated | 0.5285 ± 0.1242 | 0.6160 | 19265 | 9.17 | 4266 | 0.000072 | 0.332 |
| brn gated | 0.5097 ± 0.1230 | 0.6292 | 19265 | 9.10 | 858 | 0.000488 | 0.333 |

![Five-seed comparison of plain and copy-gated memory conditions.](D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE_20261203_182146.svg)

### Paired differences

- `brn_gated_minus_brn`: +0.1049 ± 0.0755; per seed `[0.05555555555555558, 0.22916666666666663, 0.10416666666666669, 0.10069444444444442, 0.03472222222222221]`
- `last_write_gated_minus_last_write`: +0.1104 ± 0.0566; per seed `[0.07986111111111105, 0.1527777777777778, 0.09027777777777779, 0.1840277777777778, 0.04513888888888884]`
- `brn_gated_minus_last_write_gated`: -0.0187 ± 0.0729; per seed `[0.04166666666666674, 0.07291666666666663, -0.10069444444444442, -0.05555555555555558, -0.05208333333333326]`
- `brn_gated_minus_direct`: +0.4785 ± 0.1320; per seed `[0.5972222222222222, 0.47222222222222215, 0.4965277777777778, 0.26041666666666663, 0.5659722222222222]`

Primary criterion met: **True**. Accuracy is one-token synthetic answer accuracy, not natural-language performance. Memory sizes are implementation estimates. The gate is one added scalar parameter. Conditions with and without memory use the same generated streams and query targets within each seed.

Raw data: `results\raw\M08-BRN-LANGUAGE-BRIDGE-V03-COPY-GATE_20261203_182146.json`
