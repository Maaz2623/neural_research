# M10-QUERY-KEY-LEXICAL-ORACLE-V01

- Candidate keys: 274. Held-out identities: 13. Query rows: 26 (two templates per identity).
- Case-insensitive whole-token matching, longest key wins: **26/26 (100.0%)** exact key recovery. Ambiguous longest matches: 0; unmatched prompts: 0.
- This is a deterministic lexical upper bound because the query explicitly contains the speaker label. It is not a learned architecture or language-model result. It diagnoses that the input contains enough information; V08R1's low learned retrieval cannot be blamed on absent key evidence.
- Raw: `results/processed/M10-QUERY-KEY-LEXICAL-ORACLE-V01.json`
