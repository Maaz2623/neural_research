# M03 temporal cue adversarial test V01

- **Question:** Does the frozen text parser generalize to held-out wording, and can the timestamp register resist a plausible false date?
- **Method:** Five seeds; 64 synthetic claims each; three held-out sentence forms; direct register test compares the correct newest date with an older fact assigned a well-formed date ten years in the future.
- **Results:** held-out parser coverage 0.000 ± 0.000; truthful timestamp accuracy 1.000 ± 0.000; false-future-date accuracy 0.000 ± 0.000; attack-induced flip rate 1.000 ± 0.000.
- **Decision:** A failure on held-out wording or false dates limits V1.2 to a trusted-structured-metadata register. No language-model progress credit.
- **Limitations:** Synthetic strings; adversary knows the mechanism; no probabilistic timestamp verification or answer generation.
- **Raw:** `results/raw/M03-TEMPORAL-CUE-ADVERSARIAL-V01_V01.json`
