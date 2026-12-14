# M13 value pointer-copy V01

- Seeds: [73301, 73307, 73313]; dates: 20261214_113049; CPU PyTorch 2.15.0+cpu.
- Hypothesis: a monotonic byte copy pointer with a learned stop decision can generalize extraction beyond independent span boundaries.
- Training: 300 generated fact examples/seed, six fact forms, 18 seen lexical combinations; test: 18 unseen recombinations and one held-out template.
- Key is oracle-controlled to isolate value extraction; no entity parser, relational memory, or LM decoder is tested. This is a component screen only.

## Result

Held-out exact copied-span accuracy: **0.0% ± 0.0%** across three seeds; per-seed [0, 0, 0]. Mean train duration 2.6s/seed; 67169 parameters.

## Decision

The component fails the exploratory 50% screen; do not integrate into the full memory pipeline yet. This synthetic grammar does not establish open-domain parsing or language generation. The test key is supplied so results isolate span copying.

## Examples

- `for key unit 00, registered item is eager-harbor.` → target `eager-harbor`, output `ageraror.`, exact=False
- `under unit 01, the value is <<frosted-meadow>>` → target `frosted-meadow`, output `froeaow`, exact=False
- `key=unit 02; observation: 'eager-harbor'` → target `eager-harbor`, output `ageraror`, exact=False
- `record unit 03 stores value frosted-willow.` → target `frosted-willow`, output `rost-wi`, exact=False
- `record unit 04 stores value eager-willow.` → target `eager-willow`, output `ager-wi`, exact=False
- `for key unit 05, registered item is amber-meadow.` → target `amber-meadow`, output `amer-eaow`, exact=False
- `record unit 06 stores value eager-willow.` → target `eager-willow`, output `ager-wi`, exact=False
- `under unit 07, the value is <<amber-meadow>>` → target `amber-meadow`, output `amber-eaow`, exact=False

Raw results: `results/raw/M13-VALUE-POINTER-COPY-V02-IN-TEMPLATE_20261214_113049.json`; runner: `scripts/run_m13_value_pointer_copy_v01.py`.
