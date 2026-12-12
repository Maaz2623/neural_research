# EDRN V1.0 — order-invariant outcome-gated endorsement

V0.9 required the matching second report to come from a trusted source. In paired revision schedules the trusted source may arrive first and the fresh source second, leaving genuine revisions unresolved. V1.0 commits a candidate when either the proposing source or the matching corroborating source is trusted. On commit, the trusted participant remains the stable-source owner. A report returning to the stable value rejects the candidate and records negative evidence for its proposer.

For stable value `s`, pending value `c` from source `p`, and new report `(v,r)`, if `v=c`, `r≠p`, and `trusted(p) OR trusted(r)`, commit `c`; otherwise retain the stable value. If `v=s`, clear any candidate. This is designed to remove pair-order sensitivity while still blocking collusion between two unknown sources.

State and lookup/update complexity inherit V0.9: O(facts + active source IDs) storage, O(1) expected updates/queries. This is a hypothesis only; no measured evidence yet. Risks include trusting stale reputation and allowing a trusted but compromised source to endorse a false change.
