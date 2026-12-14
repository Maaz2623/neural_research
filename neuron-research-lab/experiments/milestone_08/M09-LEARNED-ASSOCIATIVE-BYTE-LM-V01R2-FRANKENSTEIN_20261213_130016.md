# M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R2-FRANKENSTEIN — learned associative byte language model

Five paired seeds on Frankenstein with a chronological 80/10/10 split; 2.57907 mean test NLL is shown for the primary candidate. The local training windows are causally masked. The persistent bank contains training-split associations only; scalar memory scale and n-gram mixture are selected on the middle 10%.

## Preregistered question and decision rule

On a second natural-text corpus, end-to-end learned query/key addressing for causal relational byte memory lowers untouched-tail next-byte NLL by at least 0.02 nats/byte against both 500-step GRU controls on at least four of five fresh paired seeds, without more than 1 percentage point byte-accuracy loss.

Require joint_global to improve test NLL by at least 0.02 nats/byte against both GRU20_500 and parameter-matched GRU21_500 on at least four of five fresh paired seeds, with no more than 1 percentage point byte-accuracy loss. Report latency and memory separately; no efficiency claim if either exceeds the matched GRU by more than 2x.

## Main measurements

| Route | Test NLL (nats/byte) | Byte accuracy | Parameters | Train seconds/seed | Test inference seconds | Memory state bytes | Calibrated scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| gru20_250 | 3.00741 ± 0.05822 | 0.1809 ± 0.0179 | 13056 | 18.84 | 0.48 | 0 | — |
| gru20_500 | 2.70591 ± 0.06371 | 0.2603 ± 0.0137 | 13056 | 34.00 | 0.51 | 0 | — |
| gru21_500 | 2.71212 ± 0.03396 | 0.2510 ± 0.0213 | 13822 | 29.79 | 0.53 | 0 | — |
| frozen_none | 3.00741 ± 0.05822 | 0.1809 ± 0.0179 | 14081 | 25.10 | 0.50 | 0 | — |
| frozen_local | 2.97829 ± 0.06872 | 0.1880 ± 0.0212 | 14081 | 25.10 | 1.48 | 9216 | 2.0 |
| frozen_global | 2.97408 ± 0.06680 | 0.1921 ± 0.0236 | 14081 | 25.10 | 0.55 | 385920 | 2.0 |
| joint_none | 2.58425 ± 0.03769 | 0.2826 ± 0.0070 | 14081 | 37.83 | 0.55 | 0 | — |
| joint_local | 2.58048 ± 0.03833 | 0.2802 ± 0.0068 | 14081 | 37.83 | 1.56 | 9216 | 1.65 |
| joint_global | 2.57907 ± 0.03880 | 0.2775 ± 0.0068 | 14081 | 37.83 | 0.72 | 385920 | 2.0 |
| ngram_backoff_mix | 1.53541 ± 0.00444 | 0.5591 ± 0.0009 | 13056 | 34.00 | 0.61 | 1503046 | 0.93 |

![Held-out next-byte loss by route](../../results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R2-FRANKENSTEIN_20261213_130016.svg)

## Paired test effects

- joint_global minus gru20_500: -0.12683 ± 0.03206 nats/byte; 5/5 seeds lower NLL; paired values [-0.07731, -0.16234, -0.1387, -0.13923, -0.11658].
- joint_global minus gru21_500: -0.13305 ± 0.04369 nats/byte; 5/5 seeds lower NLL; paired values [-0.18056, -0.11167, -0.16409, -0.07037, -0.13856].
- joint_global minus joint_none: -0.00517 ± 0.00332 nats/byte; 5/5 seeds lower NLL; paired values [-0.00297, -0.00221, -0.00658, -0.00378, -0.01032].
- joint_local minus gru20_500: -0.12543 ± 0.03378 nats/byte; 5/5 seeds lower NLL; paired values [-0.07392, -0.164, -0.13846, -0.13666, -0.11411].
- joint_local minus gru21_500: -0.13164 ± 0.04342 nats/byte; 5/5 seeds lower NLL; paired values [-0.17717, -0.11332, -0.16385, -0.06779, -0.13608].
- frozen_global minus gru20_500: +0.26817 ± 0.03997 nats/byte; 0/5 seeds lower NLL; paired values [0.3098, 0.21071, 0.27561, 0.29752, 0.24723].
- frozen_global minus gru21_500: +0.26196 ± 0.06217 nats/byte; 0/5 seeds lower NLL; paired values [0.20655, 0.26138, 0.25022, 0.36638, 0.22526].
- frozen_local minus gru20_500: +0.27238 ± 0.04227 nats/byte; 0/5 seeds lower NLL; paired values [0.31111, 0.20843, 0.27966, 0.30727, 0.25543].
- frozen_local minus gru21_500: +0.26617 ± 0.06472 nats/byte; 0/5 seeds lower NLL; paired values [0.20787, 0.2591, 0.25427, 0.37614, 0.23345].
- ngram_backoff_mix minus gru20_500: -1.17050 ± 0.05941 nats/byte; 5/5 seeds lower NLL; paired values [-1.09414, -1.20476, -1.19991, -1.23238, -1.1213].
- ngram_backoff_mix minus gru21_500: -1.17671 ± 0.03388 nats/byte; 5/5 seeds lower NLL; paired values [-1.19738, -1.15409, -1.22529, -1.16352, -1.14328].

**Primary gate: PASSED.**

## What happened

The jointly trained global-memory route averaged 2.57907 nats/byte and selected a mean calibrated multiplier of 2.000. The primary test is whether that route clears both matched GRUs on the untouched tail. The same jointly trained model without external retrieval is the key ablation; the frozen address path separates learning the retrieval projection from changing the recurrent representation. Local-window evaluation tests the causal memory used during training; global-memory evaluation tests persistent training-only associations.
Corrected global nearest-neighbor top-1 byte retrieval accuracy: joint 0.133 ± 0.033; frozen 0.097 ± 0.030.

## Generation samples

### gru20_500

```text
 tie bheinr w
r cha ler tin aeo thy tasatet ce, santis
tthu wrlhat md pansg p saro teol atee wce, tednrasttte
tepsyn I
ve of a ind sthe f cthinaslectoram ames th sou Axrn of s
aa by iss banhed oz tor pensteu tana f m go. I fecitero
 s
```

### joint_local

```text
 tie bheinr w
riche ler tin aeo thy dasatet ched Intis
tthus rle
thd pandg p saro teol ateeslee to onad ttte
tupsy wor he of an
Trath corcthinaslectorat thes thes bed ran whand angy ins Atered oz tor presteud ana f me fin beepiter 
 s
```

### joint_global

```text
 tie asginr w
riche ler tin aeo thy dasatet ched Intis
tw uS rle
thd pandg p saro teol ateeslee to onad ttte
tupsy tor he of an
Trath corcthinaslectorat thes thes bed ran whand angy ins Ater sed oror presteud ana f me fin beeciter 
 s
```

### ngram_backoff_mix

```text
 “to be restic cramplete which had despait of a great
two morning my present she was a mixture was only that I wpon
the murder the stated conceal food Mont Blanches, and Agatha and yet with his deck a merites that firm of his with my de
```

## Experimental limits

- One small byte corpus and one chronological split; the five seeds vary model initialization and training windows, not the corpus.
- Test positions are sampled every 16 bytes. The same positions are used for every route.
- The memory stores next-byte labels under learned latent keys. It is not the symbolic BRN/EDRN parser path and does not test open-domain entity/relation discovery.
- N-gram retrieval is an established strong control. Its bank-building and lookup costs differ from neural training and are reported separately.
- A lower teacher-forced next-byte loss does not establish useful dialogue, broad language competence, continual-learning gains, or a novel architecture.

## Environment and reproduction

Python 3.11.18; PyTorch 2.15.0+cpu; NumPy 2.4.6; device CPU; 4 threads; Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.

Run `.venv\Scripts\python.exe scripts\run_m09_learned_associative_byte_lm_v01.py --config experiment_configs/m09_learned_associative_byte_lm_v01r2_frankenstein.json`. Exact configuration and raw per-seed records are linked below.

- Config: `experiment_configs/m09_learned_associative_byte_lm_v01r2_frankenstein.json`
- Architecture: `architectures/experimental/learned_associative_byte_lm_v01.md`
- Runner: `scripts/run_m09_learned_associative_byte_lm_v01.py`
- Raw results: `results/raw/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R2-FRANKENSTEIN_20261213_130016.json`
- Plot: `results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R2-FRANKENSTEIN_20261213_130016.svg`
