# M03 textual validity extraction V03

- **Date:** 2026-12-12
- **Question:** Can explicit freshness cues in varied rendered text be parsed and used to resolve arrival-order conflicts?
- **Hypothesis:** Parsed validity dates let V1.2 choose the newest valid claim, while last-write follows arrival order.
- **Method:** Five seeds; 64 keys per seed; two dated values per key; four sentence templates and four date formats; randomized arrival order; 10% dates corrupted into an unparseable token; equal-time conflicts checked separately. Parser is a fixed regex/date-format parser, not a trained model.
- **Results:** parse coverage 0.906 ± 0.000; V1.2 accuracy 0.916 ± 0.038; last-write accuracy 0.491 ± 0.075. The equal-time conflicting-write probe kept the first value, as designed.
- **Interpretation:** This measures extraction-to-register behavior on controlled templated text. It does not establish general natural-language date understanding, robustness to plausible false dates, or language generation.
- **Limitations:** No byte-GRU/replay control or language-loss measure; corruption is detectable format damage rather than an incorrect but well-formed date.
- **Decision:** Treat as a parser-to-memory feasibility gate only. Next test must include plausible timestamp misinformation and free-form answer generation against a learned byte baseline.
- **Raw data:** `results/raw/M03-TEXTUAL-VALIDITY-EXTRACTION-V03_V01.json`
