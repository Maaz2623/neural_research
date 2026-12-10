# BRN-supervised relational byte generation V01

## Purpose

This language-facing prototype uses BRN as an external relational memory and a causal byte-GRU to render retrieved value IDs as answer strings. The tested change is decoder supervision, not a replacement neuron: the decoder learns the mapping between categorical relation values and byte sequences from clean or mixed training inputs, then receives actual BRN retrieval at evaluation.

## Computation

For a query key (k=(context,subject,relation)), BRN returns a categorical value (hat v_k) or missing. The value ID is mapped to a learned embedding (e(hat v_k)), with a zero representation for missing. At every byte step (t), the GRU receives the concatenation of the previous byte embedding and the same relational embedding, then predicts the next byte:

$$h_t = GRU([E(x_{t-1}); e(\hat v_k)], h_{t-1}), \qquad p(x_t|x_{<t},k)=softmax(W h_t+b).$$

Target answer bytes are ordinary teacher-forced output labels during training. They are never passed as a hint to the generation loop. BRN receives parser-predicted fact events.

## Training conditions

- `brn_global_retrieved`: train and evaluate with memory-retrieved categorical IDs.
- `brn_clean_value_warmstart`: train the decoder with the synthetic task's correct target value IDs; evaluate only with actual BRN-retrieved IDs. This is a supervised training diagnostic, not an inference oracle.
- `brn_half_clean_half_retrieved`: for each training item, use a clean ID with probability 0.5, otherwise the BRN retrieval; evaluate only with actual BRN IDs.

All conditions use the same decoder architecture, parameter count, optimizer updates, prose batches, data split, and paired seeds. Controls include direct/no memory, last-write, BRN-confidence, and EDRN-stability-confidence.

## M13 V01 measured result

Five fresh paired seeds: clean-value warmstart scored 53.47% ± 5.13% exact generation, versus standard BRN-global training at 19.21% ± 4.44% (+34.26 ± 7.07 percentage points, positive on all five seeds). Mixed training scored 39.05% ± 6.59% (+19.84 ± 4.18 pp, 5/5). BRN retrieval accuracy was 62.29% ± 3.84% for all BRN routes. Shakespeare byte perplexity was 11.24 ± 0.17 for warmstart vs 11.47 ± 0.21 for standard BRN; decoder size was 77,568 parameters and BRN state estimate was 2,370 B in both. Mean decoder training time was 35.7 s vs 33.0 s/seed. The predeclared screening gate passed.

This is controlled synthetic fact-answer generation with a byte-GRU, not open-domain language modeling. Clean target IDs are used only during training; fresh-seed and domain/template replication are required before generalizing the result.

## Reproduction

- Runner: `scripts/run_m13_brn_supervised_relational_byte_generation_v01.py`
- Config: `experiment_configs/m13_brn_supervised_relational_byte_generation_v01.json`
- Report: `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.md`
- Raw: `results/raw/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01_20261208_210708.json`


## Fresh-seed reproduction V01R1

Five new seeds reproduced the clean warmstart result: 52.36% ± 5.85% vs 19.14% ± 1.58% standard BRN-global (+33.22 ± 4.97 pp, 5/5). The mixed route scored 36.23% ± 4.88%. BRN retrieval was 63.59% ± 3.84%. Decoder training averaged 42.6 s/seed vs 35.3 s for standard BRN; the gain has a real compute cost. The second run uses the same value lexicon and templates, so it establishes seed reproducibility but not vocabulary/template transfer. Next research should replace fixed category-ID word mapping with a compositional value representation and retest all memory baselines.

Fresh reproduction report: `experiments/milestone_08/M13-BRN-SUPERVISED-RELATIONAL-BYTE-GENERATION-V01R1-FRESH-SEEDS_20261208_214000.md`.
