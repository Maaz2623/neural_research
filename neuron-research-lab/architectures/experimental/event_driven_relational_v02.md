# Event-driven relational neuron (EDRN v0.2)

## State and update

The active knowledge state is a sparse map `M[(context, subject, relation)] = object`. A second, transient map holds candidate revisions.

For an observation of slot `s` and value `v`:

1. If `s` is absent, store `v` (novel relationship event).
2. If `v == M[s]`, discard any pending candidate and perform no relationship write (redundant observation).
3. If `v != M[s]`, hold `(v, time)` as a pending candidate. Commit `M[s] = v` only if the same slot/value is observed on the immediately following input event; otherwise replace the pending candidate.
4. A query for `s` returns `M[s]` and clears its unconfirmed candidate.

This implements novelty detection, selective state transition, and relationship revision. It is a hand-specified event rule, not a learned threshold or fuzzy concept matcher. v0.2 stores exact integer concept IDs and does not generalize across unseen IDs.

## Complexity and expected behavior

For `S` occupied relation slots, lookup/update is expected O(1) with a hash map; memory is O(S) plus pending candidates. A changed relation needs two consecutive observations, so adaptation is delayed by one confirming event. A one-off corrupted observation is ignored when a subsequent query or unchanged observation clears its pending candidate. Single-event real changes will be missed or delayed; this is the primary planned stress test.

The memory has zero trainable weights, but it is not zero-cost: dictionary state consumes memory, updates and comparisons consume CPU time, and the gating rule was selected to match the first benchmark's event protocol. Performance must be measured against learned recurrent baselines and last-write memory.

## Version history

- v0.2: exact-slot event gate with immediate duplicate confirmation; implemented in `event_driven_relational_v02.py`.
- Pilot M03 V02 had immediate query leakage and is retained only as an invalid pilot.
- Corrected M03 V03 delayed queries across four relation events. EDRN achieved perfect accuracy on the designed duplicate-revision/single-noise protocol, but had fewer writes without lower estimated state size or lower processing time than last-write storage. This is not a general superiority result.
- M03 V04 removed the duplicate-revision cue and swept noise rates. EDRN accepted essentially none of the true revisions (revision-query accuracy 0.012–0.014); last-write beat it in aggregate at all four noise settings. This confirms the confirmation gate's revision-latency/retention weakness. See the V04 report and raw data.
