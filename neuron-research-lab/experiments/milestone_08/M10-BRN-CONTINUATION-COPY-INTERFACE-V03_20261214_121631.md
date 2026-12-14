# M10-BRN-CONTINUATION-COPY-INTERFACE-V03

- **Question:** Do parser-derived relational hints improve short narrative continuation when all three fact-key fields are visible in the prompt, separately from ordinary prose prediction?
- **Protocol:** paired seeds [73701, 73707, 73713]; same causal byte-GRU, generated fact/query stream, parser, optimizer budget, Shakespeare training bytes and held-out tail across four soft routes plus a hard-copy evaluation intervention. Memory values are injected only into narrative continuation target positions. The hard-copy evaluation reuses a separately trained BRN-confidence model and overrides output logits at hinted value positions; its likelihood is not calibrated or compared. The model also trains on and is evaluated on ordinary Tiny Shakespeare bytes.
- **Narrative set:** short English continuations in a generated second-domain fact task. The relation query is parsed before the narrative prompt is formed; subject/context schedule is deterministic. This is a controlled bridge benchmark, not open-domain prose.
- **Controls:** direct/no memory, last-write, BRN global, BRN confidence. This screen does not include EDRN or a byte n-gram continuation route; those are required for a broader follow-up.
- **Seeds:** [73701, 73707, 73713]; CPU PyTorch 2.15.0+cpu.

## Results (mean ± sample SD across seeds)

| Route | Exact value prefix | Exact full continuation (teacher-forced token argmax) | Continuation byte NLL | Shakespeare validation PPL | Total parameters | Train s/seed |
|---|---:|---:|---:|---:|---:|---:|
| direct | 0.00 ± 0.00% | 0.00 ± 0.00% | 2.025 ± 0.024 | 14.42 ± 0.52 | 97,475 | 16.5 |
| last_write | 0.00 ± 0.00% | 0.00 ± 0.00% | 2.011 ± 0.026 | 14.42 ± 0.52 | 97,476 | 17.0 |
| brn_global | 0.00 ± 0.00% | 0.00 ± 0.00% | 2.010 ± 0.025 | 14.42 ± 0.52 | 97,476 | 17.2 |
| brn_confidence | 0.00 ± 0.00% | 0.00 ± 0.00% | 1.961 ± 0.028 | 14.41 ± 0.52 | 97,477 | 17.4 |
| brn_copy | 44.91 ± 1.12% | 0.00 ± 0.00% | not calibrated (hard override) | 14.41 ± 0.52 | 97,477 | 17.1 |

All prompt variants expose context, subject and relation; this prevents different fact slots from aliasing to the same prose prefix. Exactness is teacher-forced per-position argmax, not free-running generation. The hard-copy route reaches 44.91% exact value prefixes, matching the measured BRN retrieval exactness across these seeds; soft BRN-confidence remains at 0%. This identifies a neural hint-to-byte routing bottleneck in the decoder and a separate retrieval ceiling near 45%. Hard-copy full-continuation exactness remains 0 because the suffix still comes from the neural decoder. Memory retrieval accuracy and parser accuracy are in raw results. Shakespeare PPL measures ordinary prose without memory hints.

## Paired effects and interface diagnostics

- **last_write minus direct continuation NLL gain:** +0.0146 ± 0.0027 nats/byte; positive on 3/3 seeds; per seed `[0.017, 0.0117, 0.0151]`
- **brn_global minus direct continuation NLL gain:** +0.0149 ± 0.0017 nats/byte; positive on 3/3 seeds; per seed `[0.0166, 0.0132, 0.0149]`
- **brn_confidence minus direct continuation NLL gain:** +0.0641 ± 0.0062 nats/byte; positive on 3/3 seeds; per seed `[0.0691, 0.0571, 0.0662]`

Parser field accuracy across seeds was 96.57% (minimum 94.67%). BRN-confidence retrieval accuracy averaged 44.91%. Confidence routing's Shakespeare-PPL shift vs direct was computed per paired seed; the raw records preserve it. Exact full continuation was 0 on all route-seed records.

![Narrative continuation exactness](../../results/plots/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.svg)

## Interpretation and limits

Any gain here is on a generated controlled narrative task with a learned parser for templated fact/query statements. It does not show open-domain document parsing, fluent generation, or a novel architecture. A three-seed result is screening evidence only. The historical direct/BRN QA result is not directly comparable because this version changes the target continuation format and prompt.

## Decision / next

**Finding:** deterministic copying emits a correct value prefix exactly when the memory retrieved the right value; soft confidence bias did not produce any exact value prefixes. This is a useful interface diagnosis, not a language-model breakthrough. Next improve retrieval under the same noisy stream with EDRN and a nearest-neighbor/count baseline; retain hard copy as a decoder upper bound. Then evaluate free-running generation and actual held-out prose. Roadmap remains 41.5% complete; 58.5% remains.

## Artifacts

- Raw: `results/raw/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.json`
- Plot: `results/plots/M10-BRN-CONTINUATION-COPY-INTERFACE-V03_20261214_121631.svg`
- Runner: `scripts/run_m10_brn_prose_continuation_v03.py`
- Config: `experiment_configs/m10_brn_prose_continuation_v03.json`
