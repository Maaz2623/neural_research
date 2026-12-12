# Source-Gated Temporal Memory V0.1

## Hypothesis

Source corroboration can reject unsupported date attacks, while a committed validity-time watermark can reject corroborated but stale reports. The combination should complement EDRN V1.1 when it receives reliable, explicit timestamps.

## State and update rule

The unit inherits EDRN V1.1's stable value, provisional candidate, source provenance, per-fact evidence clock, and outcome-gated source reputation. It adds one signed 64-bit committed-validity timestamp per fact slot.

For an incoming report with value `v`, source `s`, and validity time `t`:

1. If `t < watermark[slot]`, ignore the report as stale.
2. Otherwise pass the report to EDRN V1.1's source/revision logic.
3. If the stable value changes, set the watermark to `max(watermark, t)`.
4. Equal-time reports remain eligible for corroboration; the inherited source gate resolves them.

This deliberately avoids advancing the watermark on a provisional candidate. Otherwise a rejected false candidate could block a later legitimate correction.

## Complexity

Update/query remain expected O(1). Added storage is 8 bytes per slot in the packed timestamp array, plus array/object headers. Full memory and runtime include the inherited EDRN state and are measured in the experiment report.

## Expected advantages

- Suppress old reports that arrive after a newer revision has committed, even if multiple established sources corroborate them.
- Keep EDRN's protection against unknown-source collusion and its ability to reject an established source that turns unreliable.
- Use dates only as ordering evidence; source reliability still gates value changes.

## Known weaknesses

- A well-formed false future date can still damage the system if its source evidence is trusted and the report is committed.
- It depends on explicit, correctly parsed dates and stable source identifiers.
- The timestamp test and source gate may be redundant on streams without delayed stale corroboration.
- No natural-language parser or language-generation benefit has been demonstrated.

## Evidence so far

M03-SOURCE-GATED-TEMPORAL-V01 showed no accuracy improvement over EDRN V1.1 without delayed stale corroboration, while adding state and runtime. M03-SOURCE-GATED-TEMPORAL-V02 reached 1.000 final accuracy versus 0.750 for EDRN V1.1, timestamp-only V1.2, and lower last-write under a four-group synthetic stream. A fresh larger-seed/scale replication (V03) repeated 1.000 versus 0.750 for both components. These are multiple seeds and two scales in one synthetic benchmark family, not independent natural-language benchmarks and not an LM breakthrough.
