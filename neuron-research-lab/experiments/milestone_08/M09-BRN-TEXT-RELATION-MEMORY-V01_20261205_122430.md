# M09-BRN-TEXT-RELATION-MEMORY-V01

- Research question: does the trained text parser preserve BRN's relation-recall behavior when statements use everyday names and relation phrases?
- Hypothesis: BRN's confidence-weighted online posterior should be more robust than last-write under noisy observations and changing relationships, provided the parser extracts keys and values correctly.
- Date/time: 20261205_122430; seeds [41001, 41003, 41009, 41017, 41023]; CPU environment `{"python": "3.11.18 (main, Oct 26 2026, 14:08:50) [MSC v.1944 64 bit (AMD64)]", "platform": "Windows-10-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 142 Stepping 12, GenuineIntel", "logical_cpus": 8, "torch": "2.15.0+cpu", "numpy": "2.4.6", "device": "CPU", "threads": 4, "framework": "PyTorch", "controlled_text": "English relation templates"}`.
- Corpus: controlled short English statements about 12 people, 4 contexts, 3 relation types, and 48 relation-compatible values. This is generated controlled text, not open-domain prose.
- Parser: bidirectional GRU with four classification heads; trained on 20000 utterances for 10 epochs. Held-out evaluation uses unseen sentence templates with familiar vocabulary. Test memory receives parser predictions only; gold tuples are used solely for scoring.
- Each episode: 720 fact observations, 144 independent relation slots, revision probability 0.25, and observation-noise rate shifting [0.15, 0.4]; queries follow all updates.
- Conditions: learned parser + last-write, sparse BRN V0.11, and score-online BRN V0.8; exact parsing is an oracle ceiling, not a learned condition.

## Results (mean ± sample SD across five seeds)

| Templates | Parser | Memory | Query accuracy | Parser field accuracy | State bytes | End-to-end seconds/episode |
|---|---|---|---:|---:|---:|---:|
| seen templates | neural | last_write | 0.613 ± 0.010 | 1.000 ± 0.000 | 17842 | 0.0935 |
| seen templates | neural | sparse_brn | 0.652 ± 0.009 | 1.000 ± 0.000 | 2370 | 0.1002 |
| seen templates | neural | score_online | 0.655 ± 0.009 | 1.000 ± 0.000 | 28001 | 0.1094 |
| seen templates | exact | last_write | 0.613 ± 0.010 | 1.000 ± 0.000 | 17842 | 0.0016 |
| seen templates | exact | sparse_brn | 0.652 ± 0.009 | 1.000 ± 0.000 | 2370 | 0.0081 |
| seen templates | exact | score_online | 0.655 ± 0.009 | 1.000 ± 0.000 | 28001 | 0.0179 |
| heldout templates | neural | last_write | 0.612 ± 0.010 | 0.997 ± 0.002 | 17842 | 0.0969 |
| heldout templates | neural | sparse_brn | 0.651 ± 0.009 | 0.997 ± 0.002 | 2370 | 0.1040 |
| heldout templates | neural | score_online | 0.654 ± 0.009 | 0.997 ± 0.002 | 28001 | 0.1137 |
| heldout templates | exact | last_write | 0.613 ± 0.010 | 1.000 ± 0.000 | 17842 | 0.0017 |
| heldout templates | exact | sparse_brn | 0.652 ± 0.009 | 1.000 ± 0.000 | 2370 | 0.0084 |
| heldout templates | exact | score_online | 0.655 ± 0.009 | 1.000 ± 0.000 | 28001 | 0.0187 |

![BRN text-interface comparison](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M09-BRN-TEXT-RELATION-MEMORY-V01_20261205_122430.svg)

## Interpretation

This is an interface experiment: facts and questions are text, the parser is learned, and the memory receives predicted fields. It tests memory retrieval under text-mediated input; it does not test free-form text generation or a byte-level LM. Compare neural-parser rows for the actual pipeline; exact-parser rows isolate memory behavior from parser errors. Report held-out template results separately from seen templates.

## Failure and decision record

All five seeds and all rows are retained, including failed conditions. If parser field accuracy is below the predeclared 95% target, treat memory performance as parser-limited and improve the parser before changing the BRN. If parsing passes but BRN trails last-write, investigate rate adaptation and revision/noise mismatch. No result here will be described as an LLM result.

## Reproduction

- Config: `experiment_configs/m09_brn_text_relation_memory_v01.json`
- Runner: `scripts/run_m09_brn_text_relation_memory_v01.py`
- Raw: `results/raw/M09-BRN-TEXT-RELATION-MEMORY-V01_20261205_122430.json`
## Paired seed effects (learned parser)

- Seen templates: sparse BRN V0.11 minus last-write = **+3.88 ± 1.11 percentage points**, positive on 5/5 paired seeds. Score-online BRN V0.8 minus sparse BRN = +0.30 ± 0.21 pp, positive on 4/5.
- Held-out templates: sparse BRN V0.11 minus last-write = **+3.93 ± 1.07 pp**, positive on 5/5 paired seeds. Score-online V0.8 minus sparse V0.11 = +0.29 ± 0.20 pp, positive on 4/5.
- On held-out wording, field parse accuracy was 99.70% ± 0.20%. Sparse BRN state was 2,370 B on average versus 17,842 B for last-write (about 7.5× smaller). Score-online BRN reached 65.43% mean answer accuracy versus 65.14% for sparse BRN, but used 28,001 B (about 11.8× the sparse state) and had higher measured episode time.

These paired numbers are calculated from the five per-seed scores in the raw JSON. The run is exploratory: a numeric improvement threshold was not encoded in the config before execution. The positive paired result is evidence for this controlled relation task, not a passed confirmatory criterion.

## Scope and next method step

This run validates a learned text-to-relation parser feeding BRN memory, with near-perfect field parsing on the held-out templates. It does **not** include a learned answer decoder or free-form generation. Next attach the confidence-aware copy gate to a trainable question-answer decoder, keeping its parameters and question inputs matched across no-memory, last-write, plain BRN, and confidence-aware BRN. Report decoder accuracy and parser/memory/decoder cost separately.
