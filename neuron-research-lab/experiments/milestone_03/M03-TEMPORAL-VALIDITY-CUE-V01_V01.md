# M03-TEMPORAL-VALIDITY-CUE-V01 — explicit freshness cue

- **Question:** Does an explicit claim-validity timestamp resolve the delayed revision versus stale confirmation ambiguity?
- **Design:** five paired seeds, eight facts, 3,072 unrelated events between a candidate and corroboration. Both worlds share the same content/order but differ in the claim timestamp: a true update has a newer validity time; stale misinformation carries an older time.
- **Assumption:** the timestamp is visible and truthful. This does not test inferred timestamp reliability.

## Results

| Model | Valid new revision accuracy | Stale false confirmation accuracy | Mean balanced accuracy | Estimated state bytes |
|---|---:|---:|---:|---:|
| last_write | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.500 | 1088 |
| edrn_v11_per_fact | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.500 | 1705 |
| temporal_validity_v12 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 | 296 |

![Timestamp cue result](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-TEMPORAL-VALIDITY-CUE-V01_V01.svg)

## Interpretation

The timestamp-aware memory can separate the paired worlds because the timestamp differs in the input. This closes the identifiability gap only under the stated trustworthy-time assumption. Last-write and V1.1 ignore the cue and choose the same answer in both worlds, so each is correct in only one. A false or manipulated timestamp would reintroduce the same ambiguity. The temporal register is a standard max-valid-time rule, not evidence that timestamps can be learned or trusted from arbitrary text.

This is a narrow synthetic-memory result and not a language-model breakthrough. The next step is to test whether a parser can extract dates/revision language from varied text and whether the timestamp rule improves a continual byte-LM's factual answer generation without oracle labels; include corrupted/stale timestamps and matched baselines.

Raw records: `results/raw/M03-TEMPORAL-VALIDITY-CUE-V01_V01.json`. Reproduce with `.venv\Scripts\python.exe scripts/run_m03_temporal_validity_cue_v01.py`.
