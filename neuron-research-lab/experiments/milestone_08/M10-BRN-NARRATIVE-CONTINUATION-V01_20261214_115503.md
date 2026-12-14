# M10-BRN-NARRATIVE-CONTINUATION-V01

- **Question:** Do parser-derived relational hints improve short narrative continuation, separately from ordinary prose prediction?
- **Protocol:** paired seeds [73701, 73707, 73713]; same causal byte-GRU, generated fact/query stream, parser, optimizer budget, Shakespeare training bytes and held-out tail across four conditions. Memory values are injected only into narrative continuation target positions. The model also trains on and is evaluated on ordinary Tiny Shakespeare bytes.
- **Narrative set:** short English continuations in a generated second-domain fact task. The relation query is parsed before the narrative prompt is formed; subject/context schedule is deterministic. This is a controlled bridge benchmark, not open-domain prose.
- **Controls:** direct/no memory, last-write, BRN global, BRN confidence. This screen does not include EDRN or a byte n-gram continuation route; those are required for a broader follow-up.
- **Seeds:** [73701, 73707, 73713]; CPU PyTorch 2.15.0+cpu.

## Results (mean ± sample SD across seeds)

| Route | Exact full continuation (teacher-forced token argmax) | Continuation byte NLL | Shakespeare validation PPL | Total parameters | Train s/seed |
|---|---:|---:|---:|---:|---:|
| direct | 0.00 ± 0.00% | 2.025 ± 0.024 | 14.42 ± 0.52 | 97,475 | 15.7 |
| last_write | 0.00 ± 0.00% | 2.011 ± 0.026 | 14.42 ± 0.52 | 97,476 | 15.9 |
| brn_global | 0.00 ± 0.00% | 2.010 ± 0.025 | 14.42 ± 0.52 | 97,476 | 15.8 |
| brn_confidence | 0.00 ± 0.00% | 1.961 ± 0.028 | 14.41 ± 0.52 | 97,477 | 16.2 |

Continuation exactness is teacher-forced per-position argmax, not free-running generation. Memory retrieval accuracy and parser accuracy are reported in raw results. Shakespeare PPL measures ordinary prose without memory hints.

## Paired effects and interface diagnostics

- Last-write minus direct continuation NLL gain: **+0.0146 ± 0.0027 nats/byte**, positive on 3/3 seeds.
- BRN-global minus direct: **+0.0149 ± 0.0017**, positive on 3/3.
- BRN-confidence minus direct: **+0.0641 ± 0.0062**, positive on 3/3.

Parser field accuracy across seeds was 96.57% on average (minimum 94.67%). BRN-confidence retrieval accuracy averaged 44.91%. Exact full continuation was 0 on all route-seed records. The controlled byte-NLL shift is promising enough to isolate, but the low retrieval accuracy and zero exact continuations block a useful-generation claim.

![Narrative continuation exactness](../../results/plots/M10-BRN-NARRATIVE-CONTINUATION-V01_20261214_115503.svg)

## Interpretation and limits

**Protocol correction:** post-run audit found that the city and hobby prompt templates omitted the context key, even though target values varied by context. Thus some distinct slots aliased to the same prompt. Treat V01's continuation NLL and exactness comparison as invalid for the intended keyed task; preserve the raw result, but use V02 for any interpretation.

Any gain here is on a generated controlled narrative task with a learned parser for templated fact/query statements. It does not show open-domain document parsing, fluent generation, or a novel architecture. A three-seed result is screening evidence only. The historical direct/BRN QA result is not directly comparable because this version changes the target continuation format and prompt.

## Decision / next

If BRN improves continuation while preserving Shakespeare PPL, replicate with fresh seeds and include EDRN plus a nearest-neighbor/n-gram control. If not, inspect parser retrieval and the value-hint routing separately before concluding the interface is unhelpful. Roadmap remains 41.5% complete; 58.5% remains.

## Artifacts

- Raw: `results/raw/M10-BRN-NARRATIVE-CONTINUATION-V01_20261214_115503.json`
- Runner: `scripts/run_m10_brn_prose_continuation_v01.py`
- Config: `experiment_configs/m10_brn_prose_continuation_v01.json`
