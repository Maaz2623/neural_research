# Source-Gated Temporal Memory V0.2

## Change from V0.1

V0.2 adds an explicit missing-time policy. If a non-query event has `valid_at=None` or omits `valid_at`, the model delegates to EDRN V1.1 source-corroboration logic and leaves the committed-time watermark unchanged. Dated events still use the V0.1 stale filter.

## Hypothesis

When date extraction is absent, falling back to source-gated updates should preserve useful learning without inventing chronology. The expected cost is loss of stale-report protection for those undated events.

## Complexity and limitations

No new state beyond V0.1. Each event remains expected O(1). Missing-time fallback inherits EDRN V1.1's known vulnerability to stale reports that are corroborated by trusted sources. V0.2 does not solve source-ID churn without an established source anchor or trusted-source collusion.

## Result

In M03-SOURCE-GATED-ROBUSTNESS-V01, dated SGTM succeeded on stale trusted pairs and unknown-source false-date collusion; it failed on trusted-source collusion. Undated stale pairs triggered the documented EDRN fallback and were incorrectly committed. New source IDs alone could not revise facts. A paired-world follow-up showed that a true revision and collusive misinformation can be observationally identical after source rotation; all tested methods scored 0.5 balanced accuracy. This is a policy fallback, not a general robustness breakthrough.
