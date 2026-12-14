# M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V34-FRANKENSTEIN-LONG-BUDGET — learned associative byte language model

3 paired seeds on Frankenstein with a chronological 80/10/10 split; 2.14435 mean test NLL is shown for the primary candidate. The local training windows are causally masked. The persistent bank contains training-split associations only; scalar memory scale and n-gram mixture are selected on the middle 10%.

## Preregistered question and decision rule

A 2,000-update budget reproduces the V33 improvement in untouched-tail NLL over equal-step GRUs on Frankenstein and improves generated-text structure versus the paired 500-update model.

Screening rule: require joint_global to improve test NLL by at least 0.02 nats/byte over both 2,000-update GRU controls on at least two of three paired seeds, with no more than 1 percentage point mean byte-accuracy loss. Compare generation samples and descriptive diagnostics against the same-seed 500-update source; diagnostics are not validated fluency metrics.

## Main measurements

| Route | Test NLL (nats/byte) | Byte accuracy | Parameters | Train seconds/seed | Test inference seconds | Memory state bytes | Calibrated scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| gru20_250 | 2.99539 ± 0.04893 | 0.1827 ± 0.0146 | 13056 | 22.35 | 0.45 | 0 | — |
| gru20_2000 | 2.22427 ± 0.00374 | 0.3515 ± 0.0105 | 13056 | 132.29 | 0.45 | 0 | — |
| gru21_2000 | 2.22437 ± 0.01698 | 0.3404 ± 0.0039 | 13822 | 113.15 | 0.43 | 0 | — |
| frozen_none | 2.99539 ± 0.04893 | 0.1827 ± 0.0146 | 14081 | 64.21 | 0.39 | 0 | — |
| frozen_local | 2.85949 ± 0.06373 | 0.2091 ± 0.0263 | 14081 | 64.21 | 1.35 | 9216 | 1.0 |
| frozen_global | 2.82287 ± 0.09095 | 0.2195 ± 0.0340 | 14081 | 64.21 | 0.45 | 385920 | 0.8333333333333334 |
| joint_none | 2.15793 ± 0.00641 | 0.3706 ± 0.0070 | 14081 | 144.01 | 0.37 | 0 | — |
| joint_local | 2.14660 ± 0.00910 | 0.3725 ± 0.0084 | 14081 | 144.01 | 1.34 | 9216 | 0.75 |
| joint_global | 2.14435 ± 0.01046 | 0.3731 ± 0.0096 | 14081 | 144.01 | 0.49 | 385920 | 1.5 |
| ngram_backoff_mix | 1.48763 ± 0.00185 | 0.5605 ± 0.0009 | 13056 | 132.29 | 0.54 | 1503046 | 0.85 |

![Held-out next-byte loss by route](../../results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V34-FRANKENSTEIN-LONG-BUDGET_20261213_135153.svg)

## Paired test effects

- joint_global minus gru20_2000: -0.07992 ± 0.01319 nats/byte; 3/3 seeds lower NLL; paired values [-0.06714, -0.09348, -0.07914].
- joint_global minus gru21_2000: -0.08002 ± 0.01363 nats/byte; 3/3 seeds lower NLL; paired values [-0.08516, -0.09034, -0.06457].
- joint_global minus joint_none: -0.01359 ± 0.01442 nats/byte; 3/3 seeds lower NLL; paired values [-0.00164, -0.0296, -0.00952].
- joint_local minus gru20_2000: -0.07766 ± 0.01086 nats/byte; 3/3 seeds lower NLL; paired values [-0.0657, -0.08691, -0.08038].
- joint_local minus gru21_2000: -0.07777 ± 0.01035 nats/byte; 3/3 seeds lower NLL; paired values [-0.08371, -0.08377, -0.06582].
- frozen_global minus gru20_2000: +0.59861 ± 0.08850 nats/byte; 0/3 seeds lower NLL; paired values [0.50277, 0.67725, 0.6158].
- frozen_global minus gru21_2000: +0.59850 ± 0.10163 nats/byte; 0/3 seeds lower NLL; paired values [0.48476, 0.68039, 0.63037].
- frozen_local minus gru20_2000: +0.63523 ± 0.06153 nats/byte; 0/3 seeds lower NLL; paired values [0.56656, 0.68535, 0.65377].
- frozen_local minus gru21_2000: +0.63512 ± 0.07565 nats/byte; 0/3 seeds lower NLL; paired values [0.54854, 0.68849, 0.66834].
- ngram_backoff_mix minus gru20_2000: -0.73663 ± 0.00482 nats/byte; 3/3 seeds lower NLL; paired values [-0.73669, -0.74142, -0.73179].
- ngram_backoff_mix minus gru21_2000: -0.73674 ± 0.01879 nats/byte; 3/3 seeds lower NLL; paired values [-0.75471, -0.73829, -0.71722].

**Primary gate: PASSED.**

## Paired 500 vs 2,000-update loss change

These use the same seeds and chronological split as V31R2. Values are 2,000-update NLL minus 500-update NLL; negative means lower loss after longer training.

| Route | Mean change (nats/byte) | SD | Per-seed change |
|---|---:|---:|---|
| GRU20 | -0.47731 | 0.06680 | [-0.40018, -0.51512, -0.51662] |
| GRU21 | -0.50319 | 0.04708 | [-0.48541, -0.46758, -0.55657] |
| Joint-no-memory | -0.42144 | 0.03147 | [-0.39134, -0.41887, -0.45412] |
| Joint-global | -0.43111 | 0.03600 | [-0.39001, -0.44626, -0.45706] |
| Four-gram mixture | -0.04767 | 0.00458 | [-0.04274, -0.05178, -0.04850] |

## What happened

The jointly trained global-memory route averaged 2.14435 nats/byte and selected a mean calibrated multiplier of 1.500. The primary test is whether that route clears both matched GRUs on the untouched tail. The same jointly trained model without external retrieval is the key ablation; the frozen address path separates learning the retrieval projection from changing the recurrent representation. Local-window evaluation tests the causal memory used during training; global-memory evaluation tests persistent training-only associations.
Corrected global nearest-neighbor top-1 byte retrieval accuracy: joint 0.176 ± 0.006; frozen 0.175 ± 0.062.

## Generation samples

### gru20_2000

```text
��ind heind heir cural oftindueon veed al, thounderntis
than wreent me prame plofel thoung peat ey thon
attted thpsy, I
hive a and aste coucthinas fcofrat thes the my and the soulacey ins beat me zors the stes thaanf my fith kerithimes sturons parilceis and of ik ood and a, gat of horat
jeed ing
anglared abs hastee rebelind orste hechind?

and nof sentor con of thathe mat of the and in; pas the anat the and I peerstent sar shased. I gre of cof cean wreerrteintisurbert of here fus and mind
forleat tu
```

### joint_local

```text
�“Nastine w

cut lery in ano the dasatet I ans
to attt um reto wed pramed fore the band eonce the ard thas soups I dan my to and aste corcthinastectorang my fre sould thich shalang yousture to of the presteu thaanf anguince apiter thesturons parilcence welage it of ants the to for of com the sore to andifabs bestee me glind or the actine?

“Med to nhor corver thathe mat of the pratiou pas the anat of coud stpee stainds of faled. I gre of comice nibreterteintisurbore in thiendulraded wat
for coud u
```

### joint_global

```text
�“Nastine w

cut lery in ano the dasatet I ans
to attt um reto wed pramed fore the band eonce the ard thas soups I dan my to and aste corcthinastectorang my fre sould thich shalang yousture to of the presteu thaanf anguince apiter thesturons parilcence welage it of ants the to for of com the sore to andifabs bestee me glind or the actine?

“Med to nhor corver thathe mat of the pratiou pas the anat of coud stpee stainds of faled. I gre of comice nibreterteintisurbore in thiendulraded wat
for vaed u
```

### ngram_backoff_mix

```text
2
 Chaggar. It was allow me anothere I am to peasantly
twould not the present she was a mixed with to restroy thephers,
her. Justing which cloud.

While to secretly dear of sever by instruction of th pleased that full of his with my deter, shallies of a corrence of any
her to the care me, guilt, I laying babe fall my still be the schangered and ever, and accordings the mate
expresention permine and from and I peristine sight sledge. The old mak fog. We return
surprison, but not task in the subjectuu
```

## Generated-text diagnostics

These simple character-level measures describe the first 240 generated characters; they are not validated measures of fluency or coherence.

| Route | Replacement chars | Alphabetic chars | Whitespace | Distinct bigram ratio | Repeated 4-gram fraction |
|---|---:|---:|---:|---:|---:|
| gru20_2000 | 0.003 ± 0.005 | 0.782 ± 0.013 | 0.204 ± 0.015 | 0.492 ± 0.013 | 0.073 ± 0.028 |
| joint_local | 0.006 ± 0.002 | 0.772 ± 0.017 | 0.211 ± 0.013 | 0.478 ± 0.012 | 0.082 ± 0.002 |
| joint_global | 0.003 ± 0.002 | 0.778 ± 0.012 | 0.210 ± 0.013 | 0.480 ± 0.006 | 0.087 ± 0.009 |
| ngram_backoff_mix | 0.000 ± 0.000 | 0.781 ± 0.013 | 0.203 ± 0.009 | 0.527 ± 0.034 | 0.075 ± 0.022 |

## Paired generation diagnostics vs the source training budget

Changes are new-budget minus the paired 500-update source sample on the first 240 decoded characters. These are descriptive signals only, not validated fluency metrics.

| Route | Metric | Mean change | SD |
|---|---|---:|---:|
| gru20_2000 | replacement_fraction | -0.0042 | 0.0110 |
| gru20_2000 | alphabetic_fraction | +0.0337 | 0.0167 |
| gru20_2000 | whitespace_fraction | -0.0281 | 0.0271 |
| gru20_2000 | distinct_bigram_ratio | -0.0733 | 0.0446 |
| gru20_2000 | repeated_fourgram_fraction | +0.0703 | 0.0232 |
| joint_global | replacement_fraction | -0.0000 | 0.0042 |
| joint_global | alphabetic_fraction | +0.0129 | 0.0346 |
| joint_global | whitespace_fraction | -0.0128 | 0.0329 |
| joint_global | distinct_bigram_ratio | -0.0384 | 0.0235 |
| joint_global | repeated_fourgram_fraction | +0.0703 | 0.0135 |
| ngram_backoff_mix | replacement_fraction | +0.0000 | 0.0000 |
| ngram_backoff_mix | alphabetic_fraction | -0.0073 | 0.0102 |
| ngram_backoff_mix | whitespace_fraction | +0.0048 | 0.0082 |
| ngram_backoff_mix | distinct_bigram_ratio | -0.0133 | 0.0259 |
| ngram_backoff_mix | repeated_fourgram_fraction | +0.0008 | 0.0348 |
## Experimental limits

- One small byte corpus and one chronological split; seeds vary model initialization and training windows, not the corpus.
- Test positions are sampled every 16 bytes. The same positions are used for every route.
- The memory stores next-byte labels under learned latent keys. It is not the symbolic BRN/EDRN parser path and does not test open-domain entity/relation discovery.
- N-gram retrieval is an established strong control. Its bank-building and lookup costs differ from neural training and are reported separately.
- A lower teacher-forced next-byte loss does not establish useful dialogue, broad language competence, continual-learning gains, or a novel architecture.

## Environment and reproduction

Python 3.11.18; PyTorch 2.15.0+cpu; NumPy 2.4.6; device CPU; 4 threads; Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.

Run `.venv\Scripts\python.exe scripts\run_m09_learned_associative_byte_lm_v01.py --config experiment_configs/m09_learned_associative_byte_lm_v01v34_frankenstein_long_budget.json`. Exact configuration and raw per-seed records are linked below.

- Config: `experiment_configs/m09_learned_associative_byte_lm_v01v34_frankenstein_long_budget.json`
- Architecture: `architectures/experimental/learned_associative_byte_lm_v01.md`
- Runner: `scripts/run_m09_learned_associative_byte_lm_v01.py`
- Raw results: `results/raw/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V34-FRANKENSTEIN-LONG-BUDGET_20261213_135153.json`
- Plot: `results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V34-FRANKENSTEIN-LONG-BUDGET_20261213_135153.svg`
