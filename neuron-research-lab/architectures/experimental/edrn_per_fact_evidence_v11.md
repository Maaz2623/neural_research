# EDRN V1.1 — per-fact evidence age

## Hypothesis

The order-invariant V1.0 source gate times out pending candidates after a fixed number of global events. On a large stream, unrelated facts consume that window even though they provide no evidence about the pending fact. V1.1 counts observations to the same slot instead. A candidate expires only after a configured number of subsequent observations about that fact.

## Rule and design

V1.1 inherits V1.0's order-invariant trusted endorsement: matching reports from distinct sources can commit when either participant is trusted; a return to the stable value rejects the candidate. Candidate age uses a per-slot counter. The default expiration threshold is four same-slot observations. Source reputation continues to use the global event clock.

Added state is two 32-bit counters per fact slot, or about eight bytes per slot before Python/array headers. Query and update logic remain O(1) expected time.

## Target benchmark

Use controlled relational changes whose two corroborating reports are separated by many truthful observations on other keys. Compare against V1.0 with its default and extended global windows, V0.8, V0.5, V0.4, last-write, and BRN. Also include repeated same-fact noise and returns to stable values, since a per-fact horizon must not let stale contradictions persist after relevant new evidence.

## Results and decision

Across five fresh seeds at each 0/128/768/3,072 unrelated-event delay, V1.1 achieved 1.000 final revision and stable accuracy. The fixed global-window V1.0 with a 512-event window fell to 0.042 ± 0.033 revision accuracy at delay 768 and 0.079 ± 0.031 at 3,072; V1.0 with window 2,048 reached 1.000 at delay 768 but fell to 0.079 ± 0.031 at 3,072. V1.1's immediate accuracy on one-off false reports remained 1.000, while its immediate score on true revision reports was 0.500 because it waits for corroboration.

Fresh source-pattern transfer (five seeds) yielded 1.000 in the low-change schedule and 0.994 ± 0.014 in the other four, including two-source collusion. Fresh source-reliability reversal (five seeds at each of two shift times) yielded 1.000 accuracy immediately after the bad report and after correction. V0.8 achieved 1.000 final accuracy on the clean delayed-revision task but fell to 0 immediately after the trusted source became false. Thus V1.1 combines two useful behaviors across separate protocols, but adds about 22–26% estimated state over V0.8/V1.0 and update/query time varies by schedule. It does not improve final clean-task accuracy over V0.8, last-write, or BRN.

**Decision:** retain V1.1 as a candidate temporal-evidence mechanism, not a general replacement. It is a narrow advance over fixed global windows, not a language-model breakthrough. The next gate is a preregistered stale-candidate/adversarial-confirmation stress test, then integration into the continual byte-LM evaluation. Source IDs remain explicit metadata; natural-text parsing and language quality are untested.
