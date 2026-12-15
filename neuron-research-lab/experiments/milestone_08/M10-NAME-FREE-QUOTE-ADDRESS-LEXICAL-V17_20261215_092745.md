# M10-NAME-FREE-QUOTE-ADDRESS-LEXICAL-V17

Deterministic full-corpus lexical screen: 5841 non-final utterance queries from 228 speakers; candidate profiles for all 274 speakers; exact query utterances removed from every profile. Fixed identity split: 219 seen / 55 held out. Uniform chance 0.365%.

| Method | All-row accuracy | Identity macro | Seen-ID accuracy | Heldout-ID accuracy | Shuffled mean ± SD | Vocabulary |
|---|---:|---:|---:|---:|---:|---:|
| char_3_5 | 0.0661 | 0.0655 | 0.0659 | 0.0667 | 0.0041 ± 0.0018 | 50,000 |
| word_1_2 | 0.0541 | 0.0557 | 0.0545 | 0.0522 | 0.0039 ± 0.0011 | 25,661 |

Any exact copy output is determined by selected speaker ID followed by its stored latest utterance; therefore exact-copy accuracy equals speaker retrieval accuracy and is not independent evidence. The query contains an earlier source utterance but no speaker name. This is a deterministic lexical baseline, not a learned architecture. Runtime 4.43 sec; peak RSS 374.3 MiB.

Decision: content-overlap baseline retrieves above chance on heldout identities; proceed to learned content-addressing model, retaining this as a nontrivial lexical control.

Raw: `D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/raw/M10-NAME-FREE-QUOTE-ADDRESS-LEXICAL-V17_20261215_092745.json`
Runner/config: `scripts/run_m10_name_free_quote_address_lexical_v17.py`, `experiment_configs/m10_name_free_quote_address_lexical_v17.json`
