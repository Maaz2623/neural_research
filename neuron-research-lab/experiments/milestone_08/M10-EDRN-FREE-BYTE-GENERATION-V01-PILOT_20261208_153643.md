# M10-EDRN-FREE-BYTE-GENERATION-V01-PILOT — unconstrained byte generation with relational memory

- **Research question:** Does stability-confidence EDRN improve factual answers when the byte decoder generates autoregressively without answer candidates?
- **Hypothesis:** A pending-revision signal will help the decoder decide when to copy retrieved bytes; BRN-confidence remains the reference.
- **Predeclared criterion:** On five paired seeds with held-out parser field accuracy >=95%, EDRN stability-confidence improves normalized exact free-generation match over EDRN-global by >=5 percentage points on average and on at least 4/5 seeds. Report comparisons with direct and BRN-confidence; candidate ranking is secondary only.
- **Seeds:** [62003]; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (2 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as a position-wise byte hint. During free generation, the decoder receives the hint byte for the current output position and feeds its own previous output back as input. No answer candidate list is exposed to the generator.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar/confidence gate; EDRN V0.4 + global scalar; EDRN V0.4 + learned decoder gate conditioned on a state-derived stability hint (1.0 with no live pending revision, 0.5 with a live pending revision; 0 when no value is available). This two-level confidence is a hand-designed uncertainty proxy, not a calibrated probability.
- **Evaluation split:** generated held-out queries in `new entity names, contexts, three new relation labels, and 48 new categorical values; training-only diversified sentence and role-marker paraphrases` with template family `fieldnotes_v04`. Greedy answer generation is capped at 24 bytes and stops at newline. The prior 48-candidate ranking metric is secondary only and does not guide free generation.

## Results (mean ± sample SD across seeds)

| Condition | Free exact match | Character similarity | Newline stop rate | Candidate diagnostic | Shakespeare PPL | Train s/seed | Generation queries/s | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.000 ± 0.000 | 0.073 | 0.000 | 0.014 | 243.70 ± 0.00 | 0.2 | 209.7 | 0 |
| last write | 0.000 ± 0.000 | 0.073 | 0.000 | 0.014 | 243.70 ± 0.00 | 0.2 | 143.2 | 2564 |
| brn global | 0.000 ± 0.000 | 0.073 | 0.000 | 0.014 | 243.70 ± 0.00 | 0.3 | 123.4 | 2370 |
| brn confidence | 0.000 ± 0.000 | 0.061 | 0.090 | 0.007 | 243.70 ± 0.00 | 0.3 | 136.6 | 2370 |
| edrn v04 global | 0.000 ± 0.000 | 0.073 | 0.000 | 0.014 | 243.70 ± 0.00 | 0.3 | 157.7 | 1426 |
| edrn v04 stability confidence | 0.000 ± 0.000 | 0.062 | 0.090 | 0.028 | 243.70 ± 0.00 | 0.3 | 110.5 | 1426 |

![Unconstrained generation exact-match comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M10-EDRN-FREE-BYTE-GENERATION-V01-PILOT_20261208_153643.svg)

## Paired effects

- **free EDRN stability-confidence minus EDRN global:** +0.00 ± nan percentage points; positive on 0/1 seeds; per-seed `[0.0]`
- **free EDRN stability-confidence minus direct:** +0.00 ± nan percentage points; positive on 0/1 seeds; per-seed `[0.0]`
- **free EDRN stability-confidence minus BRN confidence:** +0.00 ± nan percentage points; positive on 0/1 seeds; per-seed `[0.0]`
- **candidate-ranking diagnostic: EDRN stability-confidence minus EDRN global:** +1.39 ± nan percentage points; positive on 1/1 seeds; per-seed `[1.39]`

Free-generation criterion met: **False**. EDRN stability-confidence free exact match averaged 0.00% ± 0.00%; EDRN-global was 0.00%; BRN-confidence was 0.00%. Paired improvement over EDRN-global was +0.00 ± 0.00 pp, positive on 0/1 seeds. Parser field accuracy averaged 36.11%. Both EDRN conditions use identical retrieved values; this isolates state-confidence routing during generation.

EDRN state was 1426 B vs 2370 B for BRN. Free-generation throughput for EDRN stability-confidence was 110.5 queries/s; this measures prompts/answers per second in this small task, not token or byte throughput for an LLM. Parser training averaged 0.1 s/seed and was common to all conditions.

Free exactness and character similarity measure controlled fact-answer generation; Shakespeare PPL measures ordinary prose prediction. They are separate capabilities. This is still a small synthetic domain and byte-GRU decoder, not a comparison against a Transformer language model.

## Reproduction

- Config: `experiment_configs\m10_edrn_free_byte_generation_v01.json`
- Runner: `scripts/run_m10_edrn_free_byte_generation_v01.py`
- Raw per-seed result: `results/raw/M10-EDRN-FREE-BYTE-GENERATION-V01-PILOT_20261208_153643.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m10_edrn_free_byte_generation_v01.py --config experiment_configs\m10_edrn_free_byte_generation_v01.json`
