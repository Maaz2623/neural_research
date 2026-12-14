# M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R1-FRESH-SEEDS — learned associative byte language model

Five paired seeds on Tiny Shakespeare with a chronological 80/10/10 split; 2.66859 mean test NLL is shown for the primary candidate. The local training windows are causally masked. The persistent bank contains training-split associations only; scalar memory scale and n-gram mixture are selected on the middle 10%.

## Preregistered question and decision rule

Fresh-seed replication: end-to-end learned query/key addressing for causal relational byte memory lowers untouched-tail next-byte NLL by at least 0.02 nats/byte against both 500-step GRU controls on at least four of five fresh paired seeds, without more than 1 percentage point byte-accuracy loss.

Require joint_global to improve test NLL by at least 0.02 nats/byte against both GRU20_500 and parameter-matched GRU21_500 on at least four of five fresh paired seeds, with no more than 1 percentage point byte-accuracy loss. Report latency and memory separately; no efficiency claim if either exceeds the matched GRU by more than 2x.

## Main measurements

| Route | Test NLL (nats/byte) | Byte accuracy | Parameters | Train seconds/seed | Test inference seconds | Memory state bytes | Calibrated scale |
|---|---:|---:|---:|---:|---:|---:|---:|
| gru20_250 | 3.23865 ± 0.05504 | 0.1597 ± 0.0073 | 13056 | 18.68 | 1.86 | 0 | — |
| gru20_500 | 2.87626 ± 0.05325 | 0.2383 ± 0.0228 | 13056 | 34.52 | 1.27 | 0 | — |
| gru21_500 | 2.75068 ± 0.04037 | 0.2630 ± 0.0207 | 13822 | 33.47 | 2.89 | 0 | — |
| frozen_none | 3.23865 ± 0.05504 | 0.1597 ± 0.0073 | 14081 | 25.47 | 1.24 | 0 | — |
| frozen_local | 3.16581 ± 0.03616 | 0.1740 ± 0.0116 | 14081 | 25.47 | 4.66 | 9216 | 2.0 |
| frozen_global | 3.20881 ± 0.03685 | 0.1684 ± 0.0106 | 14081 | 25.47 | 1.73 | 1003752 | 1.25 |
| joint_none | 2.74279 ± 0.04596 | 0.2690 ± 0.0093 | 14081 | 41.55 | 1.36 | 0 | — |
| joint_local | 2.67172 ± 0.05754 | 0.2741 ± 0.0101 | 14081 | 41.55 | 3.89 | 9216 | 2.0 |
| joint_global | 2.66859 ± 0.06965 | 0.2786 ± 0.0143 | 14081 | 41.55 | 1.82 | 1003752 | 2.0 |
| ngram_backoff_mix | 1.89954 ± 0.00722 | 0.4863 ± 0.0005 | 13056 | 34.52 | 1.50 | 2743759 | 0.85 |

![Held-out next-byte loss by route](../../results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R1-FRESH-SEEDS_20261213_124533.svg)

## Paired test effects

- joint_global minus gru20_500: -0.20767 ± 0.07470 nats/byte; 5/5 seeds lower NLL; paired values [-0.28226, -0.19225, -0.09469, -0.26853, -0.2006].
- joint_global minus gru21_500: -0.08208 ± 0.04932 nats/byte; 5/5 seeds lower NLL; paired values [-0.1135, -0.15197, -0.03806, -0.04163, -0.06526].
- joint_global minus joint_none: -0.07420 ± 0.05261 nats/byte; 5/5 seeds lower NLL; paired values [-0.13553, -0.07572, -0.00289, -0.11149, -0.04538].
- joint_local minus gru20_500: -0.20453 ± 0.06276 nats/byte; 5/5 seeds lower NLL; paired values [-0.26644, -0.17927, -0.11244, -0.25742, -0.2071].
- joint_local minus gru21_500: -0.07895 ± 0.04150 nats/byte; 5/5 seeds lower NLL; paired values [-0.09768, -0.13899, -0.05582, -0.03051, -0.07176].
- frozen_global minus gru20_500: +0.33255 ± 0.03669 nats/byte; 0/5 seeds lower NLL; paired values [0.35536, 0.37945, 0.29457, 0.29771, 0.33565].
- frozen_global minus gru21_500: +0.45813 ± 0.07391 nats/byte; 0/5 seeds lower NLL; paired values [0.52412, 0.41973, 0.35119, 0.52461, 0.47099].
- frozen_local minus gru20_500: +0.28955 ± 0.02287 nats/byte; 0/5 seeds lower NLL; paired values [0.2899, 0.30935, 0.27927, 0.25681, 0.31241].
- frozen_local minus gru21_500: +0.41513 ± 0.06751 nats/byte; 0/5 seeds lower NLL; paired values [0.45866, 0.34963, 0.33589, 0.48372, 0.44775].
- ngram_backoff_mix minus gru20_500: -0.97672 ± 0.04805 nats/byte; 5/5 seeds lower NLL; paired values [-0.98827, -0.90854, -0.96945, -1.04301, -0.97432].
- ngram_backoff_mix minus gru21_500: -0.85114 ± 0.04023 nats/byte; 5/5 seeds lower NLL; paired values [-0.81951, -0.86826, -0.91283, -0.81611, -0.83898].

**Primary gate: PASSED.**

## What happened

The jointly trained global-memory route averaged 2.66859 nats/byte and selected a mean calibrated multiplier of 2.000. The primary test is whether that route clears both matched GRUs on the untouched tail. The same jointly trained model without external retrieval is the key ablation; the frozen address path separates learning the retrieval projection from changing the recurrent representation. Local-window evaluation tests the causal memory used during training; global-memory evaluation tests persistent training-only associations.
Corrected global nearest-neighbor top-1 byte retrieval accuracy: joint 0.147 ± 0.032; frozen 0.089 ± 0.031.

## Generation samples

### gru20_500

```text

Nl orvrId h th
MaLner�eee yinaorerte brse nor isacrre 
sismeueiy that, Ivhor.
sIe nh.
touMemi thlinonameicer nol eior uawhd t eeedn eeeeTas re aup
vpur we thop idesoeos ceeeeoua e thor t hy mt.
 plusit cs et to pt f siue g oin din mot, ou

```

### joint_local

```text
OEl oOCOIOF oOL
MOLnEl oOe yinalcer ther theor inalrre psinmeue yoOMae,OIl the soe nh.Odoy emin heinanane her honaeior uvw din weed aeee
Tas re anpe por we thor ides yos nheler aoO th.
Tor-al t.
XHl,Ol



Tloy lor-a uviue por, wone mot, on

```

### joint_global

```text


ENoACOId he tho hnere ee yinatrort tord mexr isantre pningeue youre ein,

wK soe nh.

E5NTming tind ame her homeelor tow d tor:
Weneee
Tay reveup

�EENse baor, des yos chelvr min ther to--let.
 Hlusit is eo so por touu th oin dan mot, ou

```

### ngram_backoff_mix

```text

I'll vow,
With of nor weepy day, my were is a fawn that thee his have, I had bore bhorrow my lordinance the honoue, well him of the early shall upon that is oping corrupt afire in the Tower majestly: as she confess thiumph overein my groun
```

## Experimental limits

- One small byte corpus and one chronological split; the five seeds vary model initialization and training windows, not the corpus.
- Test positions are sampled every 16 bytes. The same positions are used for every route.
- The memory stores next-byte labels under learned latent keys. It is not the symbolic BRN/EDRN parser path and does not test open-domain entity/relation discovery.
- N-gram retrieval is an established strong control. Its bank-building and lookup costs differ from neural training and are reported separately.
- A lower teacher-forced next-byte loss does not establish useful dialogue, broad language competence, continual-learning gains, or a novel architecture.

## Environment and reproduction

Python 3.11.18; PyTorch 2.15.0+cpu; NumPy 2.4.6; device CPU; 4 threads; Intel64 Family 6 Model 142 Stepping 12, GenuineIntel.

Run `.venv\Scripts\python.exe scripts\run_m09_learned_associative_byte_lm_v01.py --config experiment_configs\m09_learned_associative_byte_lm_v01r1_fresh_seeds.json`. Exact configuration and raw per-seed records are linked below.

- Config: `experiment_configs/m09_learned_associative_byte_lm_v01r1_fresh_seeds.json`
- Architecture: `architectures/experimental/learned_associative_byte_lm_v01.md`
- Runner: `scripts/run_m09_learned_associative_byte_lm_v01.py`
- Raw results: `results/raw/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R1-FRESH-SEEDS_20261213_124533.json`
- Plot: `results/plots/M09-LEARNED-ASSOCIATIVE-BYTE-LM-V01R1-FRESH-SEEDS_20261213_124533.svg`
