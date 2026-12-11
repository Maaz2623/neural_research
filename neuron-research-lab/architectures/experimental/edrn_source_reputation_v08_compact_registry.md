# EDRN V0.8 — compact trusted-source registry

## Change from V0.7

V0.7 registers every source that appears in a contradiction, even if it never owns a stable fact. V0.8 keeps reliability only for source IDs currently attached to stable slots. It maintains a source-to-slot-count map as stable ownership changes, so transient candidate IDs do not allocate reputation records or bootstrap trust.

## Update and complexity

V0.8 inherits V0.7's stable/candidate update rule and trusted-source gate. Membership in the stable-source registry and reputation lookup are expected O(1) dictionary operations. Memory is O(number of relation slots + distinct sources currently attached to stable slots), rather than O(all candidate source IDs observed).

## Expected tradeoffs and limits

The model should retain V0.7's protection against untrusted corroboration while reducing state when many candidate IDs appear once. It still needs explicit, stable source identifiers. A trusted source can be compromised; source identity does not prove independence. New sources cannot immediately confirm each other, so changes that lack an established corroborator may be delayed indefinitely. Per-event timing in the small Python benchmark includes dictionary and loop overhead and is not a hardware-independent throughput claim.

## Evaluation

See `experiments/milestone_03/M03-SOURCE-PATTERN-TRANSFER-V05_V01.md` and raw JSON. The five-seed synthetic run retained the V0.7 gate's measured outputs, including 100% accuracy on the two-source collusion condition, at ~1.6 KB estimated state. It remained slower than simple packed/provenance baselines and depends on the benchmark's explicit source roles.
