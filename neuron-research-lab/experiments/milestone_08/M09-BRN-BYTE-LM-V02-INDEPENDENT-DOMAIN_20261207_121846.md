# M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN — byte decoder and relational memory integration

- **Research question:** Does parser-derived confidence-aware BRN help a trainable causal byte decoder answer delayed fact questions, while preserving ordinary prose next-byte quality?
- **Hypothesis:** Confidence-conditioned retrieval can improve byte-sequence answer selection when the base decoder is uncertain, while leaving Shakespeare prose prediction approximately unchanged.
- **Predeclared criterion:** Across five fresh paired seeds, confidence BRN improves held-out exact answer selection by at least 3 percentage points over BRN global-copy, with positive paired improvement on at least 4/5 seeds; parser field accuracy is at least 95%.
- **Seeds:** [62003, 62011, 62017, 62023, 62029]; five paired seeds; all four conditions share parser, generated episodes, byte batches, decoder initialization, and optimizer schedule within each seed.
- **Training:** each update has one answer-span batch and one Tiny Shakespeare next-byte batch (250 paired updates; CPU PyTorch 2.15.0+cpu, 4 threads). Parser predictions, never gold tuples, drive memory writes/reads.
- **Memory route:** retrieved value is rendered as its answer bytes. At answer positions, a learned scalar or confidence-conditioned logit bias is applied to the retrieved candidate byte. No memory route is used for ordinary Shakespeare bytes.
- **Conditions:** direct/no memory; last-write + global scalar; BRN + global scalar; BRN + confidence gate.
- **Evaluation split:** chronological 90/10 Tiny Shakespeare bytes; generated held-out question templates and fresh episodes for controlled QA. Fact domain: `independent entities and facts: assigned instrument, shift weekday, delivery method`; text lexicon: `experiment_configs/m09_brn_domain_b.json`; held-out template variant: `ledger_v2`. Exact answer selection ranks all 48 candidate strings by length-normalized causal byte log-likelihood. Metrics are separated because the synthetic QA and prose streams test different capabilities.

## Results (mean ± sample SD across seeds)

| Condition | Exact answer selection | QA byte accuracy | QA byte NLL | Shakespeare byte perplexity | Total params | Train s/seed | Sampled training RSS MB | State B |
|---|---:|---:|---:|---:|---:|---:|---:|
| direct | 0.022 ± 0.003 | 0.518 | 1.686 | 12.33 ± 0.24 | 97,283 | 30.5 | 358.7 | 0 |
| last write | 0.039 ± 0.011 | 0.556 | 1.600 | 12.23 ± 0.23 | 97,284 | 33.0 | 359.4 | 17669 |
| brn global | 0.040 ± 0.015 | 0.557 | 1.592 | 12.22 ± 0.23 | 97,284 | 32.1 | 365.0 | 2370 |
| brn confidence | 0.246 ± 0.085 | 0.625 | 1.465 | 11.99 ± 0.22 | 97,285 | 31.2 | 367.1 | 2370 |

![Five-seed answer-byte comparison.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.svg)

## Paired effects

- **confidence minus BRN global:** +20.62 ± 7.47 percentage points; positive on 5/5 seeds; per-seed `[15.51, 11.92, 20.25, 30.9, 24.54]`
- **confidence minus last-write:** +20.74 ± 7.83 percentage points; positive on 5/5 seeds; per-seed `[15.62, 11.34, 20.25, 31.25, 25.23]`
- **confidence minus no-memory:** +22.43 ± 8.52 percentage points; positive on 5/5 seeds; per-seed `[16.78, 12.85, 20.25, 33.45, 28.82]`

Criterion met: **True**. Parser field exact match averaged 97.46%; BRN retrieved the correct relation value on 52.64% of test queries. Confidence BRN and BRN-global have identical read accuracy, so the gain comes from confidence-conditioned logit routing, not a more accurate underlying memory read. BRN-global exact selection was 3.98% versus 3.87% for last-write.

Confidence routing's estimated state was 2370 B vs 17669 B for last-write. Confidence decoder training averaged 31.2 s/seed vs 32.1 s for BRN-global; candidate-ranking inference averaged 4.31 s/test set vs 3.67 s. There is no total speed win. RSS is process RSS sampled periodically during decoder training, not a per-model isolated peak. Parser training averaged 37.3 s/seed and was common to all conditions.

Shakespeare byte perplexity measures ordinary prose prediction; answer-byte accuracy/NLL and constrained candidate selection measure controlled fact recall. They are separate capabilities. Confidence BRN's prose perplexity was 11.99 ± 0.22; its paired difference from BRN-global was -0.224 ± 0.045. This descriptive difference is not a preregistered prose-improvement claim. This is evidence for memory-assisted answer generation in a closed-vocabulary synthetic setting, not unrestricted generation, general language understanding, or overall LM superiority. The historical Tiny Shakespeare baseline used smaller decoders and a different target-byte budget, so it is context rather than a matched external comparison.

## Reproduction

- Config: `experiment_configs\m09_brn_byte_lm_v02_independent.json`
- Runner: `scripts/run_m09_brn_byte_lm_v01.py`
- Raw per-seed result: `results/raw/M09-BRN-BYTE-LM-V02-INDEPENDENT-DOMAIN_20261207_121846.json`
- Re-run: `.venv\Scripts\python.exe scripts\run_m09_brn_byte_lm_v01.py --config experiment_configs\m09_brn_byte_lm_v02_independent.json`
