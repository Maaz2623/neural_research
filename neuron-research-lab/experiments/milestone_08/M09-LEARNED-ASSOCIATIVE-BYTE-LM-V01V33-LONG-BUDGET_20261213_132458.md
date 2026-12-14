# M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V33-LONG-BUDGET — learned associative byte language model

3 paired seeds on Tiny Shakespeare with a chronological 80/10/10 split; 2.15257 mean test NLL is shown for the primary candidate. The local training windows are causally masked. The persistent bank contains training-split associations only; scalar memory scale and n-gram mixture are selected on the middle 10%.

## Preregistered question and decision rule

A fourfold optimizer-step budget (2,000 vs the V31 500-update run) improves the jointly trained associative byte model's untouched-tail NLL against equal-step GRUs and reduces a set of descriptive text pathologies in the first 240 generated characters on paired seeds.

Screening rule: require joint_global to improve test NLL by at least 0.02 nats/byte over both 2,000-update GRU controls on at least two of three paired seeds, with no more than 1 percentage point mean byte-accuracy loss. Generation diagnostics and samples are co-primary evidence for the practical question but remain exploratory; the character diagnostics are not validated fluency metrics.

## Main measurements

| Route | Test NLL (nats/byte) | Byte accuracy | Parameters | Train seconds/seed | Test inference seconds | Memory state bytes | Calibrated scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| gru20_250 | 3.19925 ± 0.05194 | 0.1656 ± 0.0224 | 13056 | 15.66 | 1.04 | 0 | — |
| gru20_2000 | 2.29913 ± 0.00847 | 0.3425 ± 0.0033 | 13056 | 105.32 | 1.03 | 0 | — |
| gru21_2000 | 2.28037 ± 0.04270 | 0.3493 ± 0.0116 | 13822 | 100.93 | 1.00 | 0 | — |
| frozen_none | 3.19925 ± 0.05194 | 0.1656 ± 0.0224 | 14081 | 54.74 | 1.15 | 0 | — |
| frozen_local | 3.01801 ± 0.03724 | 0.2070 ± 0.0113 | 14081 | 54.74 | 3.40 | 9216 | 1.0 |
| frozen_global | 2.96926 ± 0.06272 | 0.2203 ± 0.0168 | 14081 | 54.74 | 1.34 | 1003752 | 1.0 |
| joint_none | 2.21964 ± 0.02248 | 0.3632 ± 0.0053 | 14081 | 128.03 | 0.99 | 0 | — |
| joint_local | 2.15944 ± 0.01608 | 0.3793 ± 0.0019 | 14081 | 128.03 | 3.68 | 9216 | 1.5 |
| joint_global | 2.15257 ± 0.02679 | 0.3722 ± 0.0036 | 14081 | 128.03 | 1.44 | 1003752 | 1.8333333333333333 |
| ngram_backoff_mix | 1.81855 ± 0.00571 | 0.4873 ± 0.0002 | 13056 | 105.32 | 1.24 | 2743759 | 0.85 |

![Held-out next-byte loss by route](../../results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V33-LONG-BUDGET_20261213_132458.svg)

## Paired test effects

- joint_global minus gru20_2000: -0.14656 ± 0.02377 nats/byte; 3/3 seeds lower NLL; paired values [-0.15784, -0.11925, -0.1626].
- joint_global minus gru21_2000: -0.12780 ± 0.06680 nats/byte; 3/3 seeds lower NLL; paired values [-0.19629, -0.06283, -0.12428].
- joint_global minus joint_none: -0.06707 ± 0.01177 nats/byte; 3/3 seeds lower NLL; paired values [-0.06381, -0.05727, -0.08013].
- joint_local minus gru20_2000: -0.13969 ± 0.01001 nats/byte; 3/3 seeds lower NLL; paired values [-0.14763, -0.12845, -0.14301].
- joint_local minus gru21_2000: -0.12093 ± 0.05874 nats/byte; 3/3 seeds lower NLL; paired values [-0.18609, -0.07203, -0.10469].
- frozen_global minus gru20_2000: +0.67013 ± 0.05810 nats/byte; 0/3 seeds lower NLL; paired values [0.65054, 0.62435, 0.73549].
- frozen_global minus gru21_2000: +0.68889 ± 0.08117 nats/byte; 0/3 seeds lower NLL; paired values [0.61208, 0.68077, 0.77381].
- frozen_local minus gru20_2000: +0.71888 ± 0.03763 nats/byte; 0/3 seeds lower NLL; paired values [0.735, 0.67587, 0.74576].
- frozen_local minus gru21_2000: +0.73764 ± 0.04402 nats/byte; 0/3 seeds lower NLL; paired values [0.69654, 0.73229, 0.78408].
- ngram_backoff_mix minus gru20_2000: -0.48059 ± 0.01174 nats/byte; 3/3 seeds lower NLL; paired values [-0.47018, -0.47828, -0.49331].
- ngram_backoff_mix minus gru21_2000: -0.46183 ± 0.04379 nats/byte; 3/3 seeds lower NLL; paired values [-0.50863, -0.42186, -0.45499].

**Primary gate: PASSED.**

## Paired 500 vs 2,000-update loss change

These use the same seeds and unchanged chronological split as the 500-update V31 screen. Values are 2,000-update NLL minus 500-update NLL; negative means lower loss after longer training.

| Route | Mean change (nats/byte) | SD | Per-seed change |
|---|---:|---:|---|
| GRU20 | -0.55565 | 0.01795 | [-0.55072, -0.57554, -0.54067] |
| GRU21 | -0.46605 | 0.05301 | [-0.40684, -0.48224, -0.50908] |
| Joint-no-memory | -0.48471 | 0.04491 | [-0.53624, -0.45393, -0.46395] |
| Joint-global | -0.50293 | 0.06376 | [-0.57630, -0.46096, -0.47153] |
| Four-gram mixture | -0.07101 | 0.00326 | [-0.07142, -0.06757, -0.07405] |

## What happened

The jointly trained global-memory route averaged 2.15257 nats/byte and selected a mean calibrated multiplier of 1.833. The primary test is whether that route clears both matched GRUs on the untouched tail. The same jointly trained model without external retrieval is the key ablation; the frozen address path separates learning the retrieval projection from changing the recurrent representation. Local-window evaluation tests the causal memory used during training; global-memory evaluation tests persistent training-only associations.
Corrected global nearest-neighbor top-1 byte retrieval accuracy: joint 0.289 ± 0.014; frozen 0.157 ± 0.006.

## Generation samples

### gru20_2000

```text

No gron!

AREK:
Pect thly othr my the ollen mow sot benhs and him and arcire predt, be cor: ang gore the enenco:
Whe the heare thear fiong the ploul cont werlhe aned ase the the dey and
Jouch yiltred kea anlis 

BRALIS:
Farplou shilo thath the the wourh wars cord me
I thank soof wor thing you essttt the shavero your that your; wour cangis, I than, nand,
And, yo to where
I beaser thart it; sese ertlis:
I pily ang hill be that wis yor:
Waf od ofe tho the ago ower to lolde,
I ime yow glou in:
And delly o hime
```

### joint_local

```text

Nor:
In!

SRERERPOALAUSOAT:
Hrach the of hear wom the the as mor, as as cire predire the care angure the eart
I:
Whe the hear sthear fiong the herel coned hean.

WEL:
Felies the deyelk his chicilered kear heas hink tat hon:
Woursrelo that he pothen with wEow cotard.

ARICSE:
Fofwicile cot you ey.

ARY YARII:
Angy undardegy her wour congice I than, nord,
At uny tho whis our hastre hast it the of the lige pomy ang hishe.

ARES:
Nor bour af of of stho the and of and oull echige, my to lou it:
Nou delly of mat
```

### joint_global

```text

Norger
And mace wece the to so crotherollen, me soll that as mor, and ascire predis,
I corce thon thefue eart
tors thing hear power chistiure meld lechind hean.

PELLAFSTO:
O me deyelk his chuck tith king heas hink tat hon: lores vor that he pothen with with corark.

ARIOS:
To fence the a kou em.

HARD III, I ot ward, thaut chis prean
And, I than, nord,
At thy tho whis our hastre am weith thou erels,:
I' day and there to math the bous af of lase bo the agher eatty Hor eart ime yow glon it:
AS noml tho hime
```

### ngram_backoff_mix

```text

Nay, I will, were comes the some of Wiolent,
If to further shall the acccide,
So they were part not pray your tears to see house him fions are play from hence,
A trait up,
Alth a prince
Procured tree means wisd
in that home lordship. Take hear the rought for come my
be at kiss fort love a king may the sure, thoug and by guilty husband
the did consultitude buiy thou hast
I beastry. The is time that seem, and lenge should beat dost the waft thou shall debase your to Holboys: now, gentle
 is:
I will not good 
```

## Generated-text diagnostics

These simple character-level measures describe the first 240 generated characters; they are not validated measures of fluency or coherence.

| Route | Replacement chars | Alphabetic chars | Whitespace | Distinct bigram ratio | Repeated 4-gram fraction |
|---|---:|---:|---:|---:|---:|
| gru20_2000 | 0.000 ± 0.000 | 0.767 ± 0.023 | 0.211 ± 0.020 | 0.531 ± 0.040 | 0.082 ± 0.011 |
| joint_local | 0.000 ± 0.000 | 0.757 ± 0.013 | 0.207 ± 0.010 | 0.522 ± 0.027 | 0.098 ± 0.034 |
| joint_global | 0.000 ± 0.000 | 0.764 ± 0.017 | 0.207 ± 0.013 | 0.530 ± 0.017 | 0.062 ± 0.016 |
| ngram_backoff_mix | 0.000 ± 0.000 | 0.767 ± 0.011 | 0.197 ± 0.013 | 0.569 ± 0.008 | 0.049 ± 0.027 |

## Paired generation diagnostics vs the source training budget

Changes are new-budget minus the paired 500-update source sample on the first 240 decoded characters. These are descriptive signals only, not validated fluency metrics.

| Route | Metric | Mean change | SD |
|---|---|---:|---:|
| gru20_2000 | replacement_fraction | -0.0014 | 0.0024 |
| gru20_2000 | alphabetic_fraction | +0.0347 | 0.0168 |
| gru20_2000 | whitespace_fraction | -0.0236 | 0.0024 |
| gru20_2000 | distinct_bigram_ratio | -0.0349 | 0.0942 |
| gru20_2000 | repeated_fourgram_fraction | +0.0577 | 0.0136 |
| joint_global | replacement_fraction | +0.0000 | 0.0000 |
| joint_global | alphabetic_fraction | +0.0028 | 0.0255 |
| joint_global | whitespace_fraction | -0.0014 | 0.0237 |
| joint_global | distinct_bigram_ratio | -0.0614 | 0.0285 |
| joint_global | repeated_fourgram_fraction | +0.0506 | 0.0169 |
| ngram_backoff_mix | replacement_fraction | +0.0000 | 0.0000 |
| ngram_backoff_mix | alphabetic_fraction | +0.0042 | 0.0110 |
| ngram_backoff_mix | whitespace_fraction | -0.0014 | 0.0105 |
| ngram_backoff_mix | distinct_bigram_ratio | -0.0070 | 0.0779 |
| ngram_backoff_mix | repeated_fourgram_fraction | -0.0113 | 0.0610 |
## Experimental limits

- One small byte corpus and one chronological split; seeds vary model initialization and training windows, not the corpus.
- Test positions are sampled every 16 bytes. The same positions are used for every route.
- The memory stores next-byte labels under learned latent keys. It is not the symbolic BRN/EDRN parser path and does not test open-domain entity/relation discovery.
- N-gram retrieval is an established strong control. Its bank-building and lookup costs differ from neural training and are reported separately.
- A lower teacher-forced next-byte loss does not establish useful dialogue, broad language competence, continual-learning gains, or a novel architecture.

## Environment and reproduction

Python 3.11.18; PyTorch 2.15.0+cpu; NumPy 2.4.6; device CPU; 4 threads; Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.

Run `.venv\Scripts\python.exe scripts\run_m09_learned_associative_byte_lm_v01.py --config experiment_configs/m09_learned_associative_byte_lm_v01v33_long_budget.json`. Exact configuration and raw per-seed records are linked below.

- Config: `experiment_configs/m09_learned_associative_byte_lm_v01v33_long_budget.json`
- Architecture: `architectures/experimental/learned_associative_byte_lm_v01.md`
- Runner: `scripts/run_m09_learned_associative_byte_lm_v01.py`
- Raw results: `results/raw/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V33-LONG-BUDGET_20261213_132458.json`
- Plot: `results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01V33-LONG-BUDGET_20261213_132458.svg`
