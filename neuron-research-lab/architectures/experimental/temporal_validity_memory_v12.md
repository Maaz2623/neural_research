# Temporal validity memory V1.2

## Representation

Each relation slot stores the value and the highest explicit `valid_at` timestamp observed for that slot. A report replaces the stored value only when its timestamp is newer. Older reports are ignored; equal-time contradictions do not overwrite the current value. Queries return the value at the greatest valid time.

Update/query complexity is O(1) per fact slot. State uses one 16-bit value and one signed 64-bit time per slot, plus Python array/object overhead. The implementation does not infer timestamps or evaluate whether they are truthful.

## Evidence

In M03-TEMPORAL-VALIDITY-CUE-V01, five paired seeds used 3,072 unrelated events between a candidate claim and its confirmation. With an explicit timestamp that was newer for valid revisions and older for stale misinformation, V1.2 scored 1.000 in both worlds on all seeds, using an estimated 296 bytes over eight slots. Last-write and EDRN V1.1 ignored timestamps and were correct only in the valid-revision world, not the stale world.

This resolves the prior paired-world ambiguity because the input now contains a cue that differs between worlds. It depends on the timestamp being visible and truthful. It is a standard temporal-register rule, not a new learned neuron or a language-model result.

## Decision and next test

Keep V1.2 as a metadata-conditioned control. Next test timestamp extraction from varied text, malformed or stale timestamps, conflicting sources with equal timestamps, and end-to-end byte answer generation against a parser-free neural model and replay controls. Do not credit this as language-model progress until a text-derived signal improves held-out generation without oracle labels.
