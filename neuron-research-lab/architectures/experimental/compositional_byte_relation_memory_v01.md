# CBRM v0.1 — Compositional Byte Relation Memory

## Representation
Each address is a tuple `(context, subject, relation)`. The payload is the UTF-8 byte sequence of the value, not a categorical ID or learned lookup. Retrieval returns the exact stored bytes, so unseen spellings can be retained and emitted without extending an embedding table.

For key `k`, memory is `M[k] = UTF8(value)`. A first observation writes immediately. A conflicting value is held pending and commits after the configured number of matching observations; a return to the stable value clears pending evidence. This explicit rule is an initial control, not a learned novelty mechanism.

## Complexity and limits
Lookup/update is expected O(1) in the number of keys plus O(L) payload copying/encoding for value byte length L. Storage grows with total key and payload bytes, so it is not a compressed neural memory. It can reproduce exact observed bytes but has no ability to infer an unseen value from related examples. Evaluation must separate exact retrieval of unseen strings from compositional inference.

## Versioning
v0.1 is a transparent algorithmic representation baseline. It must be compared with last-write and categorical BRN on identical relation streams, including held-out lexical combinations and noisy/conflicting updates.
