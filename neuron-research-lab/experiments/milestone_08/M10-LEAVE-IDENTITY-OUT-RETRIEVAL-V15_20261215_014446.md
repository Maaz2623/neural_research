# M10-LEAVE-IDENTITY-OUT-RETRIEVAL-V15

Five seeds; fixed identity split: 219 identities used for QA training; 55 held out entirely from QA training but retained as training-text memory keys. Candidate pool=274, chance=1/274=0.3650%. Each identity evaluated on 10 held-out query forms.

| Method | Seen identities, held-out prompts | Unseen identities, held-out prompts | Shuffled-key on unseen | Train sec | Params |
|---|---:|---:|---:|---:|---:|
| Dynamic token-level candidate matcher | 0.4168 ± 0.1973 | 0.1800 ± 0.1260 | 0.0149 ± 0.0090 | 192.0990 ± 4.5949 | 33,249 |
| Closed-set CNN classifier | 0.9392 ± 0.0146 | 0.0000 ± 0.0000 | n/a | 4.8510 ± 0.2553 | 52,987 |

Lexical exact-key oracle on all queries: 98.1752%; ambiguous 100, unmatched 0. This uses exact speaker-name matching and is a diagnostic ceiling, not a learned result.
Training-set dynamic retrieval: 0.8404 ± 0.2236.

This isolates identity generalization: the held-out key and its stored value exist in memory, but no QA training row names that identity. It does not test free-running byte generation or LM NLL. The dynamic matcher is above uniform chance for all five seeds on unseen identities, but results vary widely and held-out template accuracy on seen identities is also low/variable.

Decision: weak transferable address signal is supported (mean unseen-ID accuracy 0.1800 ± 0.1260 vs 0.3650% uniform chance; shuffled-key mean 0.0149 ± 0.0090), but this is not yet reliable generalized retrieval. Do not integrate the copy decoder or claim an LM improvement. Next diagnose template robustness and seed instability with a balanced, compositional key-matching objective.

Raw: `results/raw/M10-LEAVE-IDENTITY-OUT-RETRIEVAL-V15_20261215_014446.json`
Runner/config: `scripts/run_m10_leave_identity_out_retrieval_v15.py`, `experiment_configs/m10_leave_identity_out_retrieval_v15.json`
