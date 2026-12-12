# M03-SGTM-BYTE-PAYLOAD-MEMORY-V10 — deterministic byte-payload readout

Five seeds; 8 test episodes per seed (four seen-value and four held-out-value episodes); 40 keys per episode. No answer decoder training was performed. The ID route maps the retrieved category through a shared value lexicon; the payload route copies UTF-8 bytes mirrored alongside each committed memory slot.

Shared static value lexicon size (Python object estimate): 1014 bytes. Payload-memory state includes categorical arbitration state plus per-slot byte payloads.

| Memory route | Value split | Parser subject accuracy | Retrieval accuracy | ID-to-lexicon copy exact | Stored-byte copy exact | State bytes |
|---|---|---:|---:|---:|---:|---:|
| direct | seen_values | 0.926 ± 0.262 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 ± 0 |
| direct | heldout_values | 0.930 ± 0.255 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 ± 0 |
| edrn_v11 | seen_values | 0.926 ± 0.262 | 0.270 ± 0.444 | 0.270 ± 0.444 | 0.000 ± 0.000 | 2433 ± 0 |
| edrn_v11 | heldout_values | 0.930 ± 0.255 | 0.278 ± 0.448 | 0.278 ± 0.448 | 0.000 ± 0.000 | 2433 ± 0 |
| sgtm_v02 | seen_values | 0.926 ± 0.262 | 0.395 ± 0.489 | 0.395 ± 0.489 | 0.000 ± 0.000 | 2833 ± 0 |
| sgtm_v02 | heldout_values | 0.930 ± 0.255 | 0.383 ± 0.486 | 0.383 ± 0.486 | 0.000 ± 0.000 | 2833 ± 0 |
| edrn_payload | seen_values | 0.926 ± 0.262 | 0.270 ± 0.444 | 0.270 ± 0.444 | 0.270 ± 0.444 | 4398 ± 7 |
| edrn_payload | heldout_values | 0.930 ± 0.255 | 0.278 ± 0.448 | 0.278 ± 0.448 | 0.278 ± 0.448 | 4419 ± 4 |
| sgtm_payload | seen_values | 0.926 ± 0.262 | 0.395 ± 0.489 | 0.395 ± 0.489 | 0.395 ± 0.489 | 4798 ± 8 |
| sgtm_payload | heldout_values | 0.930 ± 0.255 | 0.383 ± 0.486 | 0.383 ± 0.486 | 0.383 ± 0.486 | 4819 ± 5 |

Held-out readout operation mean (Python microbenchmark; excludes parsing/memory updates): ID-to-lexicon 0.43 µs/query; payload byte copy 1.08 µs/query.

**Interpretation:** deterministic copy should track the same retrieval decisions. This tests whether storing the observed spelling beside each committed value removes the decoder bottleneck; it does not show learned spelling composition.

**Next:** if byte-payload copy reaches the retrieval ceiling reliably, implement a byte-valued SGTM core that removes the duplicate category-plus-payload state, then compare its size/runtime against ID storage. No language-model roadmap credit from this readout diagnostic.

**Raw:** `results/raw/M03-SGTM-BYTE-PAYLOAD-MEMORY-V10_20261212_204956.json`