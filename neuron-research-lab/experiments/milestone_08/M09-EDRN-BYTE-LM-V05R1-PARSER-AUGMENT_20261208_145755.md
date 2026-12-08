# M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT — byte decoder and relational memory integration

- **Research question:** Does a state-derived stability-confidence hint improve EDRN V0.4 memory routing in a causal byte decoder, compared with EDRN's binary/global route, BRN, last-write, and no-memory controls?
- **Hypothesis:** Event confirmation may offer a compact memory with useful retrieval, but single-stream revisions and noise may reduce its answer quality. BRN confidence routing is retained as the strongest prior reference.
- **Predeclared criterion:** First run a parser-only gate on the new fact domain: mean held-out field accuracy >=95%, with context, subject, and relation each >=90%. If the gate passes, run the matched six-condition decoder comparison over five seeds; require EDRN confidence to improve over EDRN-global on at least 4/5 seeds and >=5 pp mean, and compare honestly with BRN confidence.
- **Seeds:** [69301, 69307, 69313, 69319, 69329]; all conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (250 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as its answer bytes. At answer positions, a learned scalar or confidence-conditioned logit bias is applied to the retrieved candidate byte. No memory route is used for ordinary Shakespeare bytes.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar/confidence gate; EDRN V0.4 + global scalar; EDRN V0.4 + learned decoder gate conditioned on a state-derived stability hint (1.0 with no live pending revision, 0.5 with a live pending revision; 0 when no value is available). This two-level confidence is a hand-designed uncertainty proxy, not a calibrated probability.
- **Evaluation split:** chronological 90/10 Tiny Shakespeare bytes; generated held-out question templates and fresh episodes for controlled QA. Fact domain: `new entity names, contexts, three new relation labels, and 48 new categorical values; training-only diversified sentence and role-marker paraphrases`; text lexicon: `experiment_configs/m09_edrn_domain_c.json`; held-out template variant: `fieldnotes_v04`. Exact answer selection ranks all 48 candidate strings by length-normalized causal byte log-likelihood. Metrics are separated because the synthetic QA and prose streams test different capabilities.

## Results (mean ± sample SD across seeds)

| Condition | Exact answer selection | QA byte accuracy | QA byte NLL | Shakespeare byte perplexity | Total params | Train s/seed | Sampled training RSS MB | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.021 ± 0.003 | 0.499 | 1.681 | 12.20 ± 0.30 | 98,243 | 30.7 | 363.4 | 0 |
| last write | 0.049 ± 0.031 | 0.559 | 1.576 | 12.11 ± 0.26 | 98,244 | 35.4 | 363.9 | 17841 |
| brn global | 0.050 ± 0.030 | 0.563 | 1.572 | 12.11 ± 0.26 | 98,244 | 33.1 | 365.7 | 2370 |
| brn confidence | 0.343 ± 0.041 | 0.660 | 1.398 | 11.91 ± 0.22 | 98,245 | 36.1 | 367.4 | 2370 |
| edrn v04 global | 0.045 ± 0.023 | 0.550 | 1.591 | 12.13 ± 0.28 | 98,244 | 33.7 | 366.3 | 1426 |
| edrn v04 stability confidence | 0.357 ± 0.038 | 0.637 | 1.438 | 11.60 ± 0.16 | 98,245 | 34.2 | 366.7 | 1426 |

![Five-seed answer-byte comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.svg)

## Paired effects

- **confidence minus BRN global:** +29.31 ± 2.06 percentage points; positive on 5/5 seeds; per-seed `[29.4, 26.16, 31.13, 28.7, 31.13]`
- **confidence minus last-write:** +29.33 ± 2.08 percentage points; positive on 5/5 seeds; per-seed `[29.28, 26.16, 31.25, 28.82, 31.13]`
- **confidence minus no-memory:** +32.13 ± 4.20 percentage points; positive on 5/5 seeds; per-seed `[36.46, 26.16, 35.88, 31.02, 31.13]`
- **EDRN V0.4 minus confidence BRN:** -29.79 ± 2.38 percentage points; positive on 0/5 seeds; per-seed `[-31.48, -26.16, -31.6, -28.59, -31.13]`
- **EDRN V0.4 minus BRN global:** -0.49 ± 0.92 percentage points; positive on 1/5 seeds; per-seed `[-2.08, 0.0, -0.46, 0.12, 0.0]`
- **EDRN V0.4 minus last-write:** -0.46 ± 0.99 percentage points; positive on 1/5 seeds; per-seed `[-2.2, 0.0, -0.35, 0.23, 0.0]`
- **EDRN V0.4 minus no-memory:** +2.34 ± 2.33 percentage points; positive on 3/5 seeds; per-seed `[4.98, 0.0, 4.28, 2.43, 0.0]`
- **EDRN stability-confidence minus EDRN global:** +31.27 ± 3.06 percentage points; positive on 5/5 seeds; per-seed `[32.29, 27.55, 28.59, 34.61, 33.33]`
- **EDRN stability-confidence minus BRN confidence:** +1.48 ± 3.23 percentage points; positive on 4/5 seeds; per-seed `[0.81, 1.39, -3.01, 6.02, 2.2]`

BRN confidence replication criterion met: **True**. The prior EDRN-global non-inferiority gate against BRN confidence: **False**. New EDRN stability-confidence criterion met: **True** (mean paired gain +31.27 pp, positive on 5/5 seeds; mean prose-perplexity ratio vs EDRN-global 0.957; parser threshold 99.69%). BRN retrieved the correct relation value on 60.49% of test queries. EDRN global and stability-confidence routes use identical memory retrievals; the gain tests decoder routing from a pending-revision signal.

Confidence routing's estimated state was 2370 B vs 17841 B for last-write. Confidence decoder training averaged 36.1 s/seed vs 33.1 s for BRN-global; candidate-ranking inference averaged 3.43 s/test set vs 3.29 s. There is no total speed win. RSS is process RSS sampled periodically during decoder training, not a per-model isolated peak. Parser training averaged 45.0 s/seed and was common to all conditions.

Shakespeare byte perplexity measures ordinary prose prediction; answer-byte accuracy/NLL and constrained candidate selection measure controlled fact recall. They are separate capabilities. Confidence BRN's prose perplexity was 11.91 ± 0.22; its paired difference from BRN-global was -0.195 ± 0.063. This descriptive difference is not a preregistered prose-improvement claim. This is evidence for memory-assisted answer generation in a closed-vocabulary synthetic setting, not unrestricted generation, general language understanding, or overall LM superiority. The historical Tiny Shakespeare baseline used smaller decoders and a different target-byte budget, so it is context rather than a matched external comparison.

## Reproduction

- Config: `experiment_configs\m09_edrn_byte_lm_v05r1_parser_augment.json`
- Runner: `scripts/run_m09_edrn_byte_lm_v01.py`
- Raw per-seed result: `results/raw/M09-EDRN-BYTE-LM-V05R1-PARSER-AUGMENT_20261208_145755.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m09_edrn_byte_lm_v01.py --config experiment_configs\m09_edrn_byte_lm_v05r1_parser_augment.json`
