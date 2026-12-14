# M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01 — learned associative byte language model

Five paired seeds on Tiny Shakespeare with a chronological 80/10/10 split; 2.63573 mean test NLL is shown for the primary candidate. The local training windows are causally masked. The persistent bank contains training-split associations only; scalar memory scale and n-gram mixture are selected on the middle 10%.

## Preregistered question and decision rule

End-to-end learned query/key addressing for a causal relational byte memory lowers untouched-tail next-byte NLL by at least 0.02 nats/byte against both 500-step GRU controls, on at least four of five paired seeds.

Require joint_global to improve test NLL by at least 0.02 nats/byte against both GRU20_500 and parameter-matched GRU21_500 on at least four of five paired seeds, with no more than 1 percentage point byte-accuracy loss. Report latency and memory separately; no efficiency claim if either exceeds the matched GRU by more than 2x.

## Main measurements

| Route | Test NLL (nats/byte) | Byte accuracy | Parameters | Train seconds/seed | Test inference seconds | Memory state bytes | Calibrated scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| gru20_250 | 3.18673 ± 0.04865 | 0.1712 ± 0.0205 | 13056 | 17.75 | 1.29 | 0 | — |
| gru20_500 | 2.82923 ± 0.05074 | 0.2408 ± 0.0175 | 13056 | 34.03 | 1.28 | 0 | — |
| gru21_500 | 2.77682 ± 0.04893 | 0.2536 ± 0.0183 | 13822 | 33.58 | 1.37 | 0 | — |
| frozen_none | 3.18673 ± 0.04865 | 0.1712 ± 0.0205 | 14081 | 24.25 | 1.92 | 0 | — |
| frozen_local | 3.08282 ± 0.07860 | 0.1912 ± 0.0216 | 14081 | 24.25 | 3.87 | 9216 | 2.0 |
| frozen_global | 3.13337 ± 0.07917 | 0.1819 ± 0.0228 | 14081 | 24.25 | 1.88 | 1003752 | 1.05 |
| joint_none | 2.68358 ± 0.03337 | 0.2777 ± 0.0070 | 14081 | 37.80 | 1.77 | 0 | — |
| joint_local | 2.62453 ± 0.03801 | 0.2846 ± 0.0105 | 14081 | 37.80 | 3.68 | 9216 | 2.0 |
| joint_global | 2.63573 ± 0.04808 | 0.2802 ± 0.0130 | 14081 | 37.80 | 1.73 | 1003752 | 1.9 |
| ngram_backoff_mix | 1.88853 ± 0.00674 | 0.4860 ± 0.0010 | 13056 | 34.03 | 1.52 | 2743759 | 0.85 |

![Held-out next-byte loss by route](../../results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01_20261213_122301_DIAGNOSTIC_CORRECTED.svg)

## Paired test effects

- joint_global minus gru20_500: -0.19350 ± 0.04378 nats/byte; 5/5 seeds lower NLL; paired values [-0.13225, -0.23383, -0.23175, -0.20322, -0.16644].
- joint_global minus gru21_500: -0.14108 ± 0.09226 nats/byte; 5/5 seeds lower NLL; paired values [-0.02683, -0.08411, -0.16183, -0.16154, -0.27109].
- joint_global minus joint_none: -0.04785 ± 0.02417 nats/byte; 5/5 seeds lower NLL; paired values [-0.02375, -0.05024, -0.07254, -0.02252, -0.07019].
- joint_local minus gru20_500: -0.20470 ± 0.03783 nats/byte; 5/5 seeds lower NLL; paired values [-0.16135, -0.23896, -0.23703, -0.21914, -0.16704].
- joint_local minus gru21_500: -0.15228 ± 0.08422 nats/byte; 5/5 seeds lower NLL; paired values [-0.05593, -0.08924, -0.16711, -0.17745, -0.27169].
- frozen_global minus gru20_500: +0.30413 ± 0.06928 nats/byte; 0/5 seeds lower NLL; paired values [0.41433, 0.25959, 0.30276, 0.23324, 0.31075].
- frozen_global minus gru21_500: +0.35655 ± 0.12142 nats/byte; 0/5 seeds lower NLL; paired values [0.51975, 0.4093, 0.37267, 0.27492, 0.2061].
- frozen_local minus gru20_500: +0.25359 ± 0.08047 nats/byte; 0/5 seeds lower NLL; paired values [0.3766, 0.18907, 0.2317, 0.18303, 0.28753].
- frozen_local minus gru21_500: +0.30600 ± 0.11602 nats/byte; 0/5 seeds lower NLL; paired values [0.48202, 0.33879, 0.30162, 0.22471, 0.18288].
- ngram_backoff_mix minus gru20_500: -0.94071 ± 0.04548 nats/byte; 5/5 seeds lower NLL; paired values [-0.94948, -0.98625, -0.95993, -0.94299, -0.8649].
- ngram_backoff_mix minus gru21_500: -0.88829 ± 0.05341 nats/byte; 5/5 seeds lower NLL; paired values [-0.84406, -0.83653, -0.89001, -0.9013, -0.96955].

**Primary gate: PASSED.**

## What happened

The jointly trained global-memory route averaged 2.63573 nats/byte and selected a mean calibrated multiplier of 1.900. The primary test is whether that route clears both matched GRUs on the untouched tail. The same jointly trained model without external retrieval is the key ablation; the frozen address path separates learning the retrieval projection from changing the recurrent representation. Local-window evaluation tests the causal memory used during training; global-memory evaluation tests persistent training-only associations.
Corrected global nearest-neighbor top-1 byte retrieval accuracy: joint 0.141 ± 0.007; frozen 0.082 ± 0.051.

## Generation samples

### gru20_500

```text

Nt thenor me wore c caslt othr ca thWiolrenam w s t hthhe as mhim as asecire pof ther ler aDanan t anthe euwact:as t the hen ant hau heoni the herel conhe :anu  ie t selt m te 

OMne han scy yiltithoke  oheis 
in more hon:dlop sr oo thafe
```

### joint_local

```text

Nt thennnse, wonnec doslt othr cos oWiolrenam wos t bthhe as whr, as asecire pof then werra at ont anthe eiwact as t the hen ast hau heoni dos herel conthe :hhe a ese selt ma me dey ak hit cy ciltith ke eohe so
in more hon: loh sr mo tha w
```

### joint_global

```text

Nt mren!

ARNK
TPec coslt othr cas pWiolrenam wos t bthhe as mhim ar otecire pof ther werer heanguse the eiwact as t iberhen Let hau Lionir th hloul cone weelhe  iese selt ml mreder ak hit cy ciltith ke eanlis 
:
Wrore hod: lou sr oo thame
```

### ngram_backoff_mix

```text

Nay, I will, were comes the sr cousin of hear thou arting a-day,
And thecary,
He they were parture all-ending
too much less our hear his is the love content:
My very well, my mind;
And his chang tree means wisd
in that honest prove out a w
```

## Experimental limits

- One small byte corpus and one chronological split; the five seeds vary model initialization and training windows, not the corpus.
- Test positions are sampled every 16 bytes. The same positions are used for every route.
- The memory stores next-byte labels under learned latent keys. It is not the symbolic BRN/EDRN parser path and does not test open-domain entity/relation discovery.
- N-gram retrieval is an established strong control. Its bank-building and lookup costs differ from neural training and are reported separately.
- A lower teacher-forced next-byte loss does not establish useful dialogue, broad language competence, continual-learning gains, or a novel architecture.

## Environment and reproduction

Python 3.11.18; PyTorch 2.15.0+cpu; NumPy 2.4.6; device CPU; 4 threads; Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.

Run `.venv\Scripts\python.exe scripts\run_m09_learned_associative_byte_lm_v01.py`. Exact configuration and raw per-seed records are linked below.

- Config: `experiment_configs/m09_learned_associative_byte_lm_v01.json`
- Architecture: `architectures/experimental/learned_associative_byte_lm_v01.md`
- Runner: `scripts/run_m09_learned_associative_byte_lm_v01.py`
- Raw results: `results/raw/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01_20261213_122301_DIAGNOSTIC_CORRECTED.json`
- Plot: `results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01_20261213_122301_DIAGNOSTIC_CORRECTED.svg`

## Post-run diagnostic correction

The original raw file is preserved. A top-1 label-indexing error affected only the auxiliary global-memory retrieval-accuracy diagnostic; the primary NLL and byte-accuracy computations were correct. The original report also omitted inference time for no-memory ablations and recorded zero RSS delta for the n-gram index because its baseline was sampled after construction. This corrected report reuses saved checkpoints, recomputes held-out evaluation, and measures index RSS in a fresh process. No training results were changed.

Joint global memory minus the same jointly trained model without external retrieval: byte accuracy +0.0025 ± 0.0081 across five seeds; per-seed [-0.009477317333221436, 0.003877103328704834, 0.00014358758926391602, 0.0051694512367248535, 0.012636393308639526].
