# BRN-first roadmap: efficient, continuously updated language generation

**Updated:** 2026-12-15  
**Active research candidate:** sparse Bayesian Relational Neuron (BRN V0.11) with confidence-aware retrieval.  
**Final goal:** a practical language-generation system that learns new information cheaply, preserves and revises old knowledge, and can run on local hardware. We do not require it to beat Transformers at general language modeling. A Transformer remains a quality reference and may be retained as a frozen or small decoder if that is the cheapest working system.

## What we are building

The current BRN representation stores a sparse probability distribution over values for each relation key (top two values plus residual mass) and a shared online estimate of observation noise. A reader uses posterior confidence to decide whether and how strongly to expose a recalled value to a causal byte decoder. This is an external, updateable relational-memory primitive, not yet a standalone language model.

The intended system has two separable capabilities:

1. **Language generation:** a modest causal byte/subword decoder learns syntax and general prose.
2. **BRN knowledge memory:** new document-derived facts are written and revised online; uncertainty controls whether the decoder uses or abstains on a retrieved fact.

We will compare that hybrid against equally capable simpler memory, replay-based adaptation, fine-tuning, and small RNN/GRU/Transformer references. A result counts as useful when it reduces total update cost, memory, or local inference burden while preserving acceptable generation and enabling continual knowledge updates. BRN need not win every dimension.

## Progress score

The score measures evidence completed toward the new end goal; it is not a probability of success. This weighting replaces the previous broad language-model score, so its percentage is not directly comparable to the historical 42.0% figure. Earlier scores remain in the log.

| Evidence gate | Weight | Earned | Evidence / remaining work |
|---|---:|---:|---|
| BRN core memory capability and controlled replication | 15% | **15%** | Fresh-seed V20/V21/V22 and confidence-routed M08/M09 results. Extend to broader keys, values, and independently generated streams. |
| Open-vocabulary parsing and factual generation | 15% | **4%** | Parser-mediated closed-set generation works; learned byte-span extraction failed to generalize. Need reliable document parsing without target IDs or regex/oracle spans. |
| Continual learning, revision, and retention | 20% | **8%** | V02 adds a 12-stage, five-seed stream: BRN preserves never-revised facts better than last-write, but current V0.11 global noise adaptation hurt revision accuracy. Need natural-text streams and robust changes/revisions under distribution shift. |
| Lower adaptation/training cost | 15% | **2%** | V02 measured ~109× lower BRN update time than the online AdamW MLP on structured events. This is not a language-model or end-to-end training-cost win; compare tuned practical update baselines next. |
| Lightweight local inference | 15% | **3%** | V02 measured ~3.9 KB BRN state and ~305.6 MB shared process RSS; neural optimizer adds ~790 KB. Route-isolated peak memory and full parser/decoder serving costs remain unknown. |
| Useful natural-text language quality and grounded generation | 15% | **1%** | Controlled QA and teacher-forced continuation signals only; free-running continuation failed and no open-domain quality win exists. |
| Reproducibility, baselines, and independent confirmation | 5% | **3%** | Many five-seed and fresh-seed results, raw logs and correction trail; end-to-end natural-text replication and compute-matched evaluation remain. |
| **Total** | **100%** | **36%** | **64% remains.** BRN has a measured structured update-cost/retention tradeoff; its adaptive estimator and language integration are still unproven. |

## End-to-end roadmap

| Phase | Status | Deliverable and exit gate |
|---|---|---|
| **0. Audit and research controls** | **COMPLETE / maintained** | Canonical experiment IDs, fresh-seed confirmation, raw results, correction trail, state-size audit and separated metrics. Keep a versioned BRN experiment ledger and never overwrite old runs. |
| **1. Re-establish BRN as the active candidate** | **COMPLETE** | Sparse BRN V0.11 and confidence read/copy path selected as the main branch. EDRN, SGTM, GRU/Transformer remain controls or comparison tracks, not competing active architectures. See [BRN experiment audit](docs/BRN_EXPERIMENT_AUDIT.md). |
| **2. Reproduce BRN memory claims beyond the original generator** | **PARTIAL** | V20/V21/V22 support compact BRN on two shifted schedules and noisy update keys. Next: fresh task generator, larger vocabularies/key counts, noisy initial facts and queries, unknown update rate, varying conflict/revision cadence. Require ≥5 seeds, exact paired streams, full/sparse BRN, last-write, and a competent learned memory baseline. |
| **3. Build an honest BRN continual-learning benchmark** | **PARTIAL; V0.11/V0.12 failed** | V02 tested five seeds, 256 keys, 128 values and 12 stages. Fixed BRN V0.10 had 54.2% late accuracy; it retained never-revised facts better than last-write. V0.11's global noise estimate rose to ~0.68 and revision accuracy fell. V03 tested revision-aware V0.12 on five fresh seeds; its outputs matched V0.10 exactly at every stage, with 44% more state. Keep V0.10; extend to natural documents and held-out facts after calibrating the existing posterior confidence. |
| **4. Remove the oracle/parser bottleneck** | **NOT PASSED** | Train or select a parser that extracts key/value spans from natural documents. No regex test oracle, fixed value-ID lexicon, or gold tuple may enter deployed BRN updates. Include parser precision/recall, entity/key errors, aliases, unknown values, and exact-vs-semantic answer evaluation. Exit: reliable fact writing and query addressing on unseen entities and surface forms. |
| **5. Prove BRN helps generation, not only answer selection** | **NOT PASSED** | Couple BRN to a causal byte or subword generator. Train with its own predicted retrieval values and calibrated uncertainty, without clean-target IDs. Evaluate both ordinary held-out next-token loss and free-running grounded answers/continuations. Include stale/wrong/shuffled-memory and abstention controls. Exit: reproducible factual utility with no unacceptable ordinary language-quality regression. |
| **6. Test continual learning against practical update methods** | **PARTIAL mechanism evidence** | V02 measured BRN updates at ~0.054 s/stream vs ~5.83 s online AdamW, but it used direct symbolic events and a small one-hot MLP. Compare against properly tuned sequential fine-tuning, replay, and parameter-efficient adaptation for decoder updates. Count tokens, trainable parameters, CPU wall-clock and old/new quality. |
| **7. Demonstrate lightweight local inference** | **PARTIAL state measurement** | V02 measured BRN state at 3,938 B and neural weights at 394,752 B, plus shared process RSS. On the full CPU application, report cold start, isolated peak RSS, tokens/sec, query/update latency, parser/index costs, and quality under FP32 and quantized baselines. |
| **8. Optimize the full hybrid** | **NOT STARTED** | Only after phases 3–7 show useful behavior: sparse/quantized BRN state, batching, parser amortization, cache/index design, conditional reads, quantized decoder, CPU kernels. Compare latency and memory after each change; no speculative optimization accepted without measured gain. |
| **9. Language-model feasibility** | **NOT PASSED** | Small held-out corpus then a second corpus; byte/subword validation loss/perplexity, free samples, factual consistency, long-context retention and updates. Compare parameter-, data-, and wall-clock-matched small RNN/GRU/Transformer and retrieval/replay baselines. Transformer need only remain the quality anchor. |
| **10. Fresh replication and final decision** | **NOT STARTED** | Independent seeds and corpus, frozen protocol, documented software/hardware. Publish a Pareto table for language quality, factual/continual utility, training/update cost, inference latency and memory. Keep BRN only where it demonstrates a useful advantage; narrow or reject it if it does not. |

## Training and evaluation principles

- **Do not conflate training-time reduction with online memory writes.** Report pretraining, adaptation/update and inference costs separately. Count parser training and corpus preprocessing if the deployed use case requires them.
- **Select optimizers by matched convergence and measured cost.** AdamW remains the reference; Adafactor is a candidate when optimizer-state memory is material, but its evidence is primarily reduced auxiliary storage, not guaranteed CPU speed or faster convergence. For a small decoder, benchmark actual wall time and validation quality before switching. See [Adafactor](https://proceedings.mlr.press/v80/shazeer18a/shazeer18a.pdf) and [continual-learning survey](https://arxiv.org/abs/2404.16789).
- **Continual-learning controls:** sequential fine-tuning, replay, and parameter-efficient adaptation are established comparison families; none can be omitted from a claim that BRN lowers update cost. Keep their data, seeds, stream order, hardware, and quality target matched. A replay-based approach is a standard and straightforward continual-learning baseline ([InsCL, NAACL 2024](https://aclanthology.org/2024.naacl-long.37/)).
- **CPU is the only assumed training hardware.** The user permits longer runtimes but does not want experiments made artificially weak for CPU. Keep the same scientific budget, choose suitable batch sizes, and allow jobs to run longer rather than reducing training epochs or evaluation rigor.
- **Required measures per experiment:** exact config/seeds, architecture/version, trainable/total parameters, processed examples/tokens, end-to-end and component timings, CPU/RAM/software, peak process RSS, estimated persistent state, quality, mean ± SD, all seed results, and limitations.
- **No fabricated or implied results.** A task score, teacher-forced NLL, retrieval accuracy, answer exactness, prose perplexity, and free-running generation are distinct metrics.

## Current BRN decision and next experiment

The BRN mechanism is not a dead end: confidence-aware retrieval is reproducible, and V02 measured a structured update-cost/state tradeoff. The new candidate-register variant was redundant; the active reference is fixed sparse BRN V0.10. Next, evaluate whether V0.10's existing posterior confidence is calibrated on held-out keys/forms and improves factual answer routing without harming ordinary prose. The complete audit trail is in [docs/BRN_EXPERIMENT_AUDIT.md](docs/BRN_EXPERIMENT_AUDIT.md).

## Immediate next actions

1. Freeze V0.10 as the memory reference; use fresh validation keys and query forms to measure confidence calibration (Brier score, NLL, ECE).
2. Compare raw confidence routing, a calibration map fit on validation only, and global-copy; retain last-write/global-copy and direct-decoder controls.
3. Train on actual parser-predicted BRN reads only; never inject clean categorical retrieved IDs. Hold out lexical forms and report factual output apart from ordinary prose loss.
4. Use five paired seeds, record end-to-end parser/memory/decoder cost and process RSS, and keep all seeds/raw data.
5. If calibrated confidence does not improve held-out fact utility without prose regression, stop gate variants and focus on the parser/value representation limitation.

## Roadmap state

**Completed:** M03 Bayesian/sparse BRN exploration, V20–V22 controlled replications; confidence-routed copy/answer-selection experiments M08–M09; synthetic BRN generation studies M13; BRN audit/roadmap reset; M03-BRN-CONTINUAL-STREAM-V02.  
**In progress:** evaluate V0.10 posterior confidence on held-out retrievals; V0.11 and V0.12 remain documented negative variants.  
**Remaining to final goal:** 64% by the new weighted evidence score. Most remaining work lies in natural-text grounding, robust continual learning, language-system update cost, and full local process efficiency.
