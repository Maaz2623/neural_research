# M03-SGTM-BYTE-PAYLOAD-MEMORY-V10R1 — deterministic byte-payload readout

Five paired seeds; 8 test episodes per seed (four seen-value and four held-out-value episodes); 40 keys per episode. No answer decoder training was performed. The ID route maps the retrieved category through a shared value lexicon; the payload route owns a separate UTF-8 byte copy in each committed memory slot.

Shared static value lexicon size (Python object estimate): 1820 bytes. Payload-memory state includes categorical arbitration state plus independently owned per-slot byte payloads. The byte schema table is reported separately from dynamic per-slot memory.

| Memory route | Value split | Parser subject accuracy | Retrieval accuracy | ID-to-lexicon copy exact | Stored-byte copy exact | State bytes |
|---|---|---:|---:|---:|---:|---:|
| direct | seen_values | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 ± 0 |
| direct | heldout_values | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 ± 0 |
| edrn_v11 | seen_values | 1.000 ± 0.000 | 0.244 ± 0.030 | 0.244 ± 0.030 | 0.000 ± 0.000 | 2433 ± 0 |
| edrn_v11 | heldout_values | 1.000 ± 0.000 | 0.251 ± 0.025 | 0.251 ± 0.025 | 0.000 ± 0.000 | 2433 ± 0 |
| sgtm_v02 | seen_values | 1.000 ± 0.000 | 0.404 ± 0.017 | 0.404 ± 0.017 | 0.000 ± 0.000 | 2833 ± 0 |
| sgtm_v02 | heldout_values | 1.000 ± 0.000 | 0.394 ± 0.024 | 0.394 ± 0.024 | 0.000 ± 0.000 | 2833 ± 0 |
| edrn_payload | seen_values | 1.000 ± 0.000 | 0.244 ± 0.030 | 0.244 ± 0.030 | 0.244 ± 0.030 | 4401 ± 3 |
| edrn_payload | heldout_values | 1.000 ± 0.000 | 0.251 ± 0.025 | 0.251 ± 0.025 | 0.251 ± 0.025 | 4420 ± 3 |
| sgtm_payload | seen_values | 1.000 ± 0.000 | 0.404 ± 0.017 | 0.404 ± 0.017 | 0.404 ± 0.017 | 4802 ± 3 |
| sgtm_payload | heldout_values | 1.000 ± 0.000 | 0.394 ± 0.024 | 0.394 ± 0.024 | 0.394 ± 0.024 | 4820 ± 2 |

Held-out readout operation mean (Python microbenchmark; excludes parsing/memory updates): ID-to-lexicon 0.43 µs/query; payload byte copy 0.43 µs/query.

**Interpretation:** deterministic copy should track the same retrieval decisions. This tests whether storing the observed spelling beside each committed value removes the decoder bottleneck; it does not show learned spelling composition.

**Next:** if byte-payload copy reaches the retrieval ceiling reliably, implement a byte-valued SGTM core that removes the duplicate category-plus-payload state, then compare its size/runtime against ID storage. No language-model roadmap credit from this readout diagnostic.

**Raw:** `results/raw/M03-SGTM-BYTE-PAYLOAD-MEMORY-V10R1_20261212_205600.json`