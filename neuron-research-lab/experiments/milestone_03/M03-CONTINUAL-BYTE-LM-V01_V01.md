> **Superseded preliminary run:** replay memory was replaced at each stage, so this measured previous-domain-only replay rather than cumulative multi-document replay. The corrected cumulative-reservoir experiment is V02; use V02 for conclusions. V01 is retained as historical evidence.

# M03-CONTINUAL-BYTE-LM-V01 — sequential multi-document byte language learning

- **Question:** Does episodic replay reduce forgetting when one byte-GRU learns three books sequentially?
- **Protocol:** Five seeds and three rotated domain orders; each book has a chronological 90/10 train/validation split. Same 24-unit byte-GRU, AdamW, 150 updates per stage, batch 16, context 96.
- **Routes:** sequential fine-tuning and reservoir replay. Replay uses half the minibatch for prior-domain byte windows and half for the current book; update count and tokens/update are identical. Reservoir capacity: 4096 windows.
- **Evaluation:** Complete held-out tail of each seen book after every stage; byte NLL, perplexity, accuracy, forgetting, wall time, RSS, and replay payload.
- **Environment:** Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, CPU, 2 threads.

## Final-stage results

| Route | Corpus | NLL mean ± SD | Perplexity | Byte accuracy |
|---|---|---:|---:|---:|
| sequential_finetune | shakespeare | 2.9495 ± 0.1707 | 19.32 | 0.2528 |
| sequential_finetune | frankenstein | 2.6331 ± 0.0629 | 13.94 | 0.2920 |
| sequential_finetune | alice | 2.6495 ± 0.1162 | 14.22 | 0.3296 |
| reservoir_replay_50pct | shakespeare | 2.8910 ± 0.1024 | 18.09 | 0.2561 |
| reservoir_replay_50pct | frankenstein | 2.5961 ± 0.0376 | 13.42 | 0.2924 |
| reservoir_replay_50pct | alice | 2.5896 ± 0.0377 | 13.33 | 0.3284 |

## Forgetting

Positive NLL change means worse than the first post-learning score for that book.

- sequential_finetune: {"alice": {"mean_nll_change_since_first_learning": -0.11958816247798805, "per_seed": [0.01895442964621985, -0.4133354356905019, 0.03561651861031789], "sd": 0.2545289800631793}, "frankenstein": {"mean_nll_change_since_first_learning": -0.20889234940859513, "per_seed": [-0.11180427481895228, -0.29554075639991106, -0.17487408528380177, -0.2533502811317154], "sd": 0.08178791811512384}, "shakespeare": {"mean_nll_change_since_first_learning": -0.08574635241365236, "per_seed": [-0.11255855021648609, 0.014365876590947124, -0.15904638361541812], "sd": 0.08976148094106816}}
- reservoir_replay_50pct: {"alice": {"mean_nll_change_since_first_learning": -0.2571215788441045, "per_seed": [-0.1550209207401445, -0.4464481774542013, -0.16989563833796772], "sd": 0.16413023795710305}, "frankenstein": {"mean_nll_change_since_first_learning": -0.29127986420560037, "per_seed": [-0.2197753034624137, -0.35541118195796795, -0.2670353123457403, -0.32289765905627954], "sd": 0.06003668703339175}, "shakespeare": {"mean_nll_change_since_first_learning": -0.26334779669383357, "per_seed": [-0.24698029604141114, -0.2678305327689241, -0.27523256127116547], "sd": 0.014649874221039744}}

## Artifacts and limits

Raw all-stage, per-seed records: `results/raw/M03-CONTINUAL-BYTE-LM-V01_V01.json`. This is a CPU-scale continual-learning milestone, not a competitive language benchmark. Replay stores raw byte windows, whose cost is separately reported; the simple replay method is not a parameter-matched baseline. Only three rotated orders are used.

## Reproduction

`.venv\Scripts\python.exe scripts/run_m03_continual_byte_lm_v01.py`; config `experiment_configs/m03_continual_byte_lm_v01.json`.
