# EDRN V0.7 — trusted-source corroboration

## Hypothesis

The V0.6 reputation memory can be fooled because any second, distinct source corroborates a pending candidate. Require the confirming source to have at least three resolved outcomes and a decayed Beta success rate of at least 0.80. This should stop two unknown identities from creating mutual trust while allowing an established source to confirm a revision.

## State and update

Each relation slot stores the stable value and its source, one candidate value and its source, and the last evidence step. A global source table stores Beta success/failure counts with exponential decay (half-life 256 events). A stable observation from the source currently responsible for the stable value adds one success. A contradiction from an established source may commit immediately. Otherwise, a different source can confirm the candidate only if its reputation meets the resolved-count and score thresholds.

Unknown sources cannot establish each other: matching reports from two sources without sufficient prior evidence leave the candidate unresolved. A return to the stable value clears the candidate and records the pending source as unsuccessful when the return comes from another source.

## Complexity and limitations

Slot updates and lookups are O(1) for fixed relation slots, with O(number of tracked sources) reputation state. Source IDs must be supplied. The rule assumes that historical source reliability predicts future reliability and that a reliable source can validly confirm changes. It can delay real changes, fail when no established source confirms them, and can be defeated if a source gains trust before becoming adversarial. The first implementation stores reputation for transient IDs and is memory-heavy; see V0.8 for a compact registry.

## Evaluation

See `experiments/milestone_03/M03-SOURCE-PATTERN-TRANSFER-V04_V01.md` and its raw JSON. The gate retained all facts under one-source recurring false reports and also under two-source alternating collusion in this specific source-cue benchmark. Estimated state was several KB due transient-ID reputation records; the result motivated V0.8's stable-source-only registry.
