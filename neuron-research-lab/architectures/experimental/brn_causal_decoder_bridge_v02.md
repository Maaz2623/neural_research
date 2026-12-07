# BRN + causal decoder bridge, version 0.2

## Purpose

This is the first runnable integration of the sparse Bayesian Relational Neuron (BRN) with a causal language-style decoder. It tests a narrow question: does supplying an online relational-memory answer token help a small causal decoder answer a query over a controlled stream of symbolic facts?

## Computation

An observation is a tuple \(e_t=(c,s,r,v)\): context, subject, relation, and value. The decoder encodes the observation as one vector:

\[
z_t=E_{type}(OBS)+E_s(s_t)+E_r(r_t)+E_v(v_t)+E_p(t).
\]

The input sequence is \([BOS,z_1,\ldots,z_{96},MEM(m),QUERY,SUBJECT(s),RELATION(r),ANSWER]\). A one-layer, width-32 causal Transformer predicts a value class at the final answer position. It has 19,264 trainable parameters. The three conditions share this decoder and optimization procedure:

1. **Direct:** the memory field is empty; the decoder must infer the answer from the event history.
2. **Last-write:** the field contains the latest observed value for the queried relation.
3. **BRN:** the field contains the sparse BRN retrieval for the queried relation.

BRN state is reset per episode. The BRN and last-write systems receive structured event tuples directly. No natural-language parser is involved.

## What was measured

Configuration `experiment_configs/m08_brn_language_bridge_v02.json`: three seeds (29101, 29117, 29129); 128 training episodes per seed; 12 train queries per episode; 16 validation episodes; 12 fresh test episodes with 24 sampled queries each; 96 events/episode; 32 value classes; eight epochs; AdamW at 0.001; batch size 32. Observation noise shifts from 0.15 to 0.40 halfway through, with 0.25 relation revisions. Validation accuracy selects the checkpoint. The same generated episodes and sampled queries are used for the conditions within each seed.

## Results

Mean and sample standard deviation are calculated over the three seed-level test accuracies. The chance reference for a uniform 32-value prediction is 3.125%.

| Condition | Exact answer accuracy | Retrieval accuracy | Answer NLL | Parameters | Train s/seed | State estimate | Memory s/episode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct decoder | 4.05% ± 1.78 pp | — | 3.478 | 19,264 | 8.91 | 0 B | 0 |
| Decoder + last-write | 15.97% ± 13.77 pp | 56.94% | 3.185 | 19,264 | 8.60 | 4,237 B | 0.000067 |
| Decoder + sparse BRN | 15.39% ± 14.57 pp | 57.52% | 3.188 | 19,264 | 8.58 | 858 B | 0.000513 |

Paired BRN-minus-direct gains by seed were +7.64, 0.00, and +26.39 percentage points; mean +11.34 pp (sample SD 13.58 pp). The predeclared rule required at least +10 pp on average **and** a positive gain on every seed. It therefore **failed**. BRN-minus-last-write was -2.43, 0.00, and +0.69 pp (mean -0.58 pp). BRN did not beat last-write. Both memory hints were substantially more useful than direct decoding on the most learnable seed, but performance varied sharply by seed.

## Interpretation

The experiment supports feasibility of wiring an online fact memory into a small causal decoder through a retrieved-value slot. It does not show that BRN is the better memory for this interface: its retrieval accuracy is close to last-write, its decoder accuracy is fractionally lower, and its memory-processing time is higher. Its estimated memory state is smaller. The direct decoder learned little from the long event history at this training scale.

### Failed or unresolved hypotheses

- **“BRN reliably adds at least 10 points over the same decoder.”** Failed under the predeclared all-seed criterion; one paired seed was tied.
- **“BRN is a better decoder memory than last-write.”** Not supported; means are nearly tied, with last-write 0.58 pp higher.
- **“This establishes language-model benefit.”** Not tested. The inputs are synthetic symbolic tuples, not prose, and the output is a single categorical answer token. No corpus perplexity, free-form generation, text extraction, or language-quality measure is present.

## Resource incident and correction

Version 0.1 serialized every event into five tokens, creating 487-token examples. The CPU run consumed roughly eleven minutes without completing its first seed and was stopped before producing checkpoints or measurements. It is an incomplete resource incident, **not a result**, and is retained as `scripts/run_m08_brn_language_bridge_v01.py` with its original configuration. Version 0.2 represents each structured event as one compositional embedding token, reducing the sequence to 102 positions. The changed input representation is part of the V02 method; V01 and V02 are not an accuracy comparison.

## Artifacts and reproduction

- Runner: `scripts/run_m08_brn_language_bridge_v02.py`
- Configuration: `experiment_configs/m08_brn_language_bridge_v02.json`
- Dated result report: `experiments/milestone_08/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.md`
- Raw per-seed data: `results/raw/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.json`
- Graph: `results/plots/M08-BRN-LANGUAGE-BRIDGE-V02_20261203_175857.svg`
- Checkpoints: `checkpoints/M08-BRN-LANGUAGE-BRIDGE-V02/`

Reproduce with `.venv\\Scripts\\python.exe scripts\\run_m08_brn_language_bridge_v02.py` from the project root. This is a single small synthetic integration experiment; independent fresh-seed replication is required before a reader-facing achievement report or any broad claim.

