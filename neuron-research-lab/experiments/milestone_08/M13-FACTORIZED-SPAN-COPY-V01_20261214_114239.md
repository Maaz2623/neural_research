# M13-FACTORIZED-SPAN-COPY-V01

- Seeds: [73401, 73407, 73413]; timestamp: 20261214_114239; CPU PyTorch 2.15.0+cpu.
- Question: can start/end boundary pointers locate unseen values inside familiar fact templates, allowing deterministic exact source copying?
- Training: 1,200 facts/seed, 16 epochs, 18 seen lexical combinations and six templates. Test: 18 unseen combinations in the same six templates. Entity key is oracle-controlled; this isolates value extraction only.
- The model predicts only start/end indices. The returned bytes are copied verbatim from the input span; no neural character generator is used.

## Results (seed-level means ± SD)

| Split | Start boundary | End boundary | Exact copied span |
|---|---:|---:|---:|
| Training | 100.0 ± 0.0% | 100.0 ± 0.0% | 100.0 ± 0.0% |
| Unseen combinations | 100.0 ± 0.0% | 44.4 ± 30.4% | 44.4 ± 30.4% |

Per-seed test exact: [31.2, 79.2, 22.9]. The component is only useful if boundary accuracy transfers; exact copying itself cannot repair a wrong span.

## Limits and decision

This is a generated-template component screen with oracle key and no relational update, natural-language parser, or LM objective. Any gain is not an LLM milestone. Decide using the unseen-combination exact-span rate; preserve all examples for error analysis.

## Artifacts

Plot: `results/plots/M13-FACTORIZED-SPAN-COPY-V01_20261214_114239.svg`. Raw examples: `results/raw/M13-FACTORIZED-SPAN-COPY-V01_20261214_114239.json`. Runner: `scripts/run_m13_factorized_span_copy_v01.py`.
