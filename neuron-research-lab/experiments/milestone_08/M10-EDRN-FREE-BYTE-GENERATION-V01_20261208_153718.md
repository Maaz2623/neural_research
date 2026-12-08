# M10-EDRN-FREE-BYTE-GENERATION-V01 — unconstrained byte generation with relational memory

- **Research question:** Does stability-confidence EDRN improve factual answers when the byte decoder generates autoregressively without answer candidates?
- **Hypothesis:** A pending-revision signal will help the decoder decide when to copy retrieved bytes; BRN-confidence remains the reference.
- **Predeclared criterion:** On five paired seeds with held-out parser field accuracy >=95%, EDRN stability-confidence improves normalized exact free-generation match over EDRN-global by >=5 percentage points on average and on at least 4/5 seeds. Report comparisons with direct and BRN-confidence; candidate ranking is secondary only.
- **Seeds:** [69401, 69407, 69413, 69419, 69429]; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (250 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as a position-wise byte hint. During free generation, the decoder receives the hint byte for the current output position and feeds its own previous output back as input. No answer candidate list is exposed to the generator.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar/confidence gate; EDRN V0.4 + global scalar; EDRN V0.4 + learned decoder gate conditioned on a state-derived stability hint (1.0 with no live pending revision, 0.5 with a live pending revision; 0 when no value is available). This two-level confidence is a hand-designed uncertainty proxy, not a calibrated probability.
- **Evaluation split:** generated held-out queries in `new entity names, contexts, three new relation labels, and 48 new categorical values; training-only diversified sentence and role-marker paraphrases` with template family `fieldnotes_v04`. Greedy answer generation is capped at 24 bytes and stops at newline. The prior 48-candidate ranking metric is secondary only and does not guide free generation.

## Results (mean ± sample SD across seeds)

| Condition | Free exact match | Character similarity | Newline stop rate | Candidate diagnostic | Shakespeare PPL | Train s/seed | Generation queries/s | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.000 ± 0.000 | 0.297 | 1.000 | 0.021 | 12.35 ± 0.24 | 31.3 | 2247.3 | 0 |
| last write | 0.004 ± 0.006 | 0.319 | 1.000 | 0.065 | 12.25 ± 0.26 | 34.8 | 1962.8 | 17859 |
| brn global | 0.005 ± 0.007 | 0.316 | 1.000 | 0.064 | 12.24 ± 0.25 | 35.9 | 1879.6 | 2370 |
| brn confidence | 0.188 ± 0.030 | 0.489 | 1.000 | 0.360 | 12.02 ± 0.27 | 34.9 | 1777.2 | 2370 |
| edrn v04 global | 0.004 ± 0.006 | 0.312 | 1.000 | 0.054 | 12.27 ± 0.25 | 36.8 | 1996.3 | 1426 |
| edrn v04 stability confidence | 0.258 ± 0.018 | 0.518 | 0.997 | 0.374 | 11.67 ± 0.22 | 34.5 | 1613.0 | 1426 |

![Unconstrained generation exact-match comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M10-EDRN-FREE-BYTE-GENERATION-V01_20261208_153718.svg)

## Paired effects

- **free EDRN stability-confidence minus EDRN global:** +25.42 ± 2.27 percentage points; positive on 5/5 seeds; per-seed `[22.69, 27.55, 23.38, 26.04, 27.43]`
- **free EDRN stability-confidence minus direct:** +25.83 ± 1.76 percentage points; positive on 5/5 seeds; per-seed `[23.5, 27.55, 24.65, 26.04, 27.43]`
- **free EDRN stability-confidence minus BRN confidence:** +7.01 ± 1.87 percentage points; positive on 5/5 seeds; per-seed `[6.48, 5.79, 10.19, 5.56, 7.06]`
- **candidate-ranking diagnostic: EDRN stability-confidence minus EDRN global:** +31.97 ± 3.17 percentage points; positive on 5/5 seeds; per-seed `[30.21, 37.04, 28.59, 32.06, 31.94]`

Free-generation criterion met: **True**. EDRN stability-confidence free exact match averaged 25.83% ± 1.76%; EDRN-global was 0.42%; BRN-confidence was 18.82%. Paired improvement over EDRN-global was +25.42 ± 2.27 pp, positive on 5/5 seeds. Parser field accuracy averaged 99.62%. Both EDRN conditions use identical retrieved values; this isolates state-confidence routing during generation.

EDRN state was 1426 B vs 2370 B for BRN. Free-generation throughput for EDRN stability-confidence was 1613.0 queries/s; this measures prompts/answers per second in this small task, not token or byte throughput for an LLM. Parser training averaged 38.8 s/seed and was common to all conditions.

Free exactness and character similarity measure controlled fact-answer generation; Shakespeare PPL measures ordinary prose prediction. They are separate capabilities. This is still a small synthetic domain and byte-GRU decoder, not a comparison against a Transformer language model.

## Reproduction

- Config: `experiment_configs\m10_edrn_free_byte_generation_v01.json`
- Runner: `scripts/run_m10_edrn_free_byte_generation_v01.py`
- Raw per-seed result: `results/raw/M10-EDRN-FREE-BYTE-GENERATION-V01_20261208_153718.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m10_edrn_free_byte_generation_v01.py --config experiment_configs\m10_edrn_free_byte_generation_v01.json`
