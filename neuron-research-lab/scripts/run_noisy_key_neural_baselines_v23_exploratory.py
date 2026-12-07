"""Train RNN/GRU/LSTM and compare on V22's exact noisy-key test streams."""
import json, os, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from architectures.experimental.temporal_baselines import StreamRNN, count_parameters
from architectures.experimental.event_driven_relational_v02 import (
    AdaptiveSparseBayesianRelationalNeuronV11, LastWriteRelationalMemory,
    GradientBayesianRelationalNeuronV08,
)
from datasets.synthetic.relational_stream import (
    corrupt_relation_keys, encode_episode, make_episode_switching_noise,
)


def episodes(seed, n, c):
    output = []
    for i in range(n):
        episode_seed = seed + i
        events = make_episode_switching_noise(
            episode_seed, c['contexts'], c['subjects'], c['relations'], c['values'],
            c['updates_per_episode'], c['revision_probability'], tuple(c['noise_rates']),
            c['switch_fraction'])
        events = corrupt_relation_keys(events, episode_seed + 700000,
            c['key_noise_probability'], c['contexts'], c['subjects'], c['relations'])
        x, y, _ = encode_episode(events, c['contexts'], c['subjects'], c['relations'], c['values'])
        output.append((x, y, events))
    return output


def train_model(name, train_data, test_data, c, seed, stamp):
    torch.manual_seed(seed)
    xtr = np.stack([z[0] for z in train_data]); ytr = np.stack([z[1] for z in train_data])
    model = StreamRNN(xtr.shape[-1], c['hidden_sizes'][name], c['values'], name)
    params = count_parameters(model)
    loader = DataLoader(TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)),
        batch_size=c['batch_size'], shuffle=True,
        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'], weight_decay=c['weight_decay'])
    proc = psutil.Process(); rss_start = proc.memory_info().rss; peak = rss_start
    t0 = time.perf_counter(); losses = []
    for _ in range(c['epochs']):
        model.train(); loss_sum = 0.; batches = 0
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits.reshape(-1, c['values']),
                yb.reshape(-1), ignore_index=-100)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); loss_sum += float(loss.detach()); batches += 1
            peak = max(peak, proc.memory_info().rss)
        losses.append(loss_sum / max(1, batches))
    train_seconds = time.perf_counter() - t0
    model.eval(); correct = total = 0; infer_seconds = 0.
    with torch.inference_mode():
        for x, y, _ in test_data:
            t0 = time.perf_counter(); logits = model(torch.from_numpy(x[None, ...]))
            infer_seconds += time.perf_counter() - t0
            mask = y != -100
            pred = logits[0].argmax(-1).numpy()
            correct += int((pred[mask] == y[mask]).sum()); total += int(mask.sum())
    model_dir = ROOT / 'checkpoints' / c['experiment_id'] / stamp
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f'{name}_seed_{seed}.pt'
    torch.save({'state_dict': model.state_dict(), 'config': c, 'seed': seed,
                'architecture': name, 'final_epoch_loss': losses[-1]}, model_path)
    return {'accuracy': correct / total, 'parameters': params,
        'parameter_bytes_fp32': params * 4, 'train_seconds': train_seconds,
        'inference_seconds': infer_seconds, 'peak_rss_delta_bytes_sampled': peak-rss_start,
        'final_epoch_train_loss': losses[-1], 'checkpoint': str(model_path.relative_to(ROOT))}


def memory_eval(name, data, c):
    rows=[]; elapsed=0.
    for _, _, evs in data:
        if name == 'sparse_online':
            m = AdaptiveSparseBayesianRelationalNeuronV11(c['contexts'], c['subjects'], c['relations'],
                c['values'], c['revision_probability'], sum(c['noise_rates'])/2, .002)
        elif name == 'score_online':
            m = GradientBayesianRelationalNeuronV08(c['contexts'], c['subjects'], c['relations'],
                c['values'], c['revision_probability'], sum(c['noise_rates'])/2, .002)
        else: m = LastWriteRelationalMemory()
        correct = total = 0; start = time.perf_counter()
        for i, e in enumerate(evs):
            if e['kind'] == 'observe':
                m.observe(e) if name == 'last_write' else m.step(e, i)
            else:
                pred = m.query(e) if name == 'last_write' else m.step(e, i)
                correct += int(pred == e['value']); total += 1
        elapsed += time.perf_counter() - start
        rows.append({'accuracy': correct/total, 'state_bytes': m.state_bytes_estimate()})
    return {'accuracy': float(np.mean([r['accuracy'] for r in rows])),
        'state_bytes': float(np.mean([r['state_bytes'] for r in rows])),
        'processing_seconds_per_episode': elapsed/len(data)}


def summarize_runs(runs, keys):
    return {k:{'mean':float(np.mean([r[k] for r in runs])),
               'std':float(np.std([r[k] for r in runs], ddof=1))} for k in keys}


def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--config', default='experiment_configs/m03_noisy_keys_neural_v23.json')
    c=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
    torch.set_num_threads(min(c['torch_threads'], os.cpu_count() or 1))
    start=datetime.now(timezone.utc).isoformat(); stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    learned={n:[] for n in ('rnn','gru','lstm')}; memory={n:[] for n in ('sparse_online','score_online','last_write')}
    for seed in c['seeds']:
        # Preserved V23 split: training used the base range and evaluation used +500,000.
        train=episodes(seed*1000000, c['train_episodes_per_seed'], c)
        test=episodes(seed*1000000+500000, c['test_episodes_per_seed'], c)
        for name in learned:
            print(f"seed={seed} model={name} training", flush=True)
            learned[name].append({'seed':seed, **train_model(name, train, test, c, seed, stamp)})
        for name in memory:
            print(f"seed={seed} model={name} online-evaluation", flush=True)
            memory[name].append({'seed':seed, **memory_eval(name, test, c)})
    summary={}
    for name, runs in learned.items():
        summary[name]=summarize_runs(runs, ('accuracy','parameters','parameter_bytes_fp32','train_seconds',
            'inference_seconds','peak_rss_delta_bytes_sampled','final_epoch_train_loss'))
    for name, runs in memory.items():
        summary[name]=summarize_runs(runs, ('accuracy','state_bytes','processing_seconds_per_episode'))
    paired={}
    for baseline in ('gru','lstm','score_online','last_write'):
        delta=[learned['rnn'][i]['accuracy']-learned[baseline][i]['accuracy'] if baseline in learned else
               memory['sparse_online'][i]['accuracy']-memory[baseline][i]['accuracy'] for i in range(len(c['seeds']))]
        paired[f"sparse_online_minus_{baseline}" if baseline in memory else f"rnn_minus_{baseline}"]={
            'mean':float(np.mean(delta)), 'std':float(np.std(delta,ddof=1))}
    env={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
        'numpy':np.__version__,'device':'cpu','threads':torch.get_num_threads(),
        'cpu':platform.processor(),'logical_cpu_count':os.cpu_count()}
    result={'config':c,'started_utc':start,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'environment':env,'protocol':'Neural baselines train on generated independent noisy-key episodes; memory baselines update online on the identical held-out episodes. Test episode seeds and key-corruption RNG exactly match V22. Queries are delayed until all 720 updates; initial bindings and final queries are clean.',
        'neural_runs':learned,'memory_runs':memory,'summary':summary,'paired_differences':paired}
    raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json"; raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md"
    lines=[f"# {c['experiment_id']}",'',f"- Start UTC: {start}",f"- End UTC: {result['completed_utc']}",
        f"- Config: `{json.dumps(c)}`",f"- Hardware/software: `{json.dumps(env)}`",'- Research question: do trainable sequence baselines learn to retain and retrieve noisy relational bindings as effectively as the online BRN memory on the V22 distribution?',
        '- Neural training data are independent generated episodes with the same stream distribution and key corruption; held-out episodes exactly match V22. Memory methods receive those held-out episodes online. This compares trained sequence learning to per-episode online memory and their resource costs, rather than equal compute budgets.',
        '- Initial bindings and final query keys are clean. Each of the three update key fields is independently corrupted with probability 0.05. Noise shifts from 0.15 to 0.40; revision probability is 0.25. All queries occur after updates.',
        f"- Training: {c['train_episodes_per_seed']} episodes/seed, {c['epochs']} epochs, batch {c['batch_size']}, AdamW lr {c['learning_rate']}; hidden sizes {c['hidden_sizes']}; seeds {c['seeds']}.",'',
        '## Mean ± sample SD across five seeds','']
    for n,v in summary.items():
        if n in learned:
            lines.append(f"- **{n.upper()}**: final-query accuracy {v['accuracy']['mean']:.4f} ± {v['accuracy']['std']:.4f}; {v['parameters']['mean']:.0f} parameters ({v['parameter_bytes_fp32']['mean']:.0f} B FP32 weights); train {v['train_seconds']['mean']:.2f} ± {v['train_seconds']['std']:.2f} s/seed; inference {v['inference_seconds']['mean']:.3f} s/seed; final training loss {v['final_epoch_train_loss']['mean']:.4f} ± {v['final_epoch_train_loss']['std']:.4f}.")
        else:
            lines.append(f"- **{n}**: final-query accuracy {v['accuracy']['mean']:.4f} ± {v['accuracy']['std']:.4f}; state {v['state_bytes']['mean']:.0f} B; processing {v['processing_seconds_per_episode']['mean']:.6f} s/episode.")
    lines += ['', '## Paired differences', '']
    for n,v in paired.items(): lines.append(f"- **{n}**: {v['mean']:+.4f} ± {v['std']:.4f} accuracy across paired seeds.")
    lines += ['', '## Interpretation', '', '- Results are measured on this synthetic distribution only. Neural models receive a finite training set and update weights between episodes; relational rules start fresh and update state online during each test episode. Their state/parameter figures describe different resources and are reported separately.', '- Clean initial bindings and clean final query keys leave open the harder test of noisy initialization or ambiguous query keys.', '', f"- Raw results: `{raw.relative_to(ROOT)}`", '']
    report.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),
        'summary':summary,'paired_differences':paired},indent=2),flush=True)

if __name__=='__main__': main()
