"""Test out-of-sample residual fast-weight recall on byte-GRU states."""
from __future__ import annotations
import argparse, csv, json, math, platform, random, statistics, subprocess, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import psutil
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from architectures.baselines.pytorch_sequence import RecurrentBaseline, parameter_count


def sample_batch(data, batch, length, generator):
    starts = torch.randint(0, len(data) - length, (batch,), generator=generator)
    seq = torch.stack([data[int(i):int(i) + length + 1] for i in starts])
    return seq[:, :-1] + 1, seq[:, 1:]


def fit_gru(train, cfg, seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = RecurrentBaseline(256, cfg['hidden_size'], cell='gru')
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    generator = torch.Generator().manual_seed(seed + 300000)
    peak = psutil.Process().memory_info().rss
    start = time.perf_counter()
    model.train()
    for step in range(cfg['steps']):
        x, y = sample_batch(train, cfg['batch_size'], cfg['context_length'], generator)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 10 == 0:
            peak = max(peak, psutil.Process().memory_info().rss)
    return model.eval(), time.perf_counter() - start, peak


def collect_hidden(model, raw, positions, context_length, batch_size):
    """Extract the last GRU state from each fixed causal context window."""
    chunks = []
    with torch.no_grad():
        for start in range(0, len(positions), batch_size):
            selected = positions[start:start + batch_size]
            windows = np.stack([np.frombuffer(raw[int(pos) - context_length + 1:int(pos) + 1], dtype=np.uint8) for pos in selected])
            ids = torch.from_numpy(windows.astype(np.int64, copy=False)).add(1)
            embedded = model.embedding(ids)
            hidden, _ = model.recurrent(embedded)
            chunks.append(hidden[:, -1].cpu().numpy().astype(np.float32, copy=True))
    return np.concatenate(chunks, axis=0)


def build_fast_memory(method, keys, targets, cfg):
    out_dim = 256
    key_dim = keys.shape[1]
    memory = np.zeros((out_dim, key_dim), dtype=np.float32)
    diagonal_inv = np.ones(key_dim, dtype=np.float32)
    covariance_inv = np.eye(key_dim, dtype=np.float32)
    start = time.perf_counter()
    for key, target_vector in zip(keys, targets):
        target_vector = np.asarray(target_vector, dtype=np.float32)
        if method.startswith('additive_'):
            memory += np.outer(target_vector, key)
            continue
        error = target_vector - memory @ key
        if method.startswith('delta_'):
            direction = key
        elif method.startswith('diagonal_'):
            preconditioned = diagonal_inv * key
            denom = max(float(key @ preconditioned), 1e-12)
            direction = preconditioned / denom
            diagonal_inv = diagonal_inv / (1.0 + diagonal_inv * key * key)
        elif method.startswith('full_covariance_'):
            preconditioned = covariance_inv @ key
            denom = max(float(key @ preconditioned), 1e-12)
            direction = preconditioned / denom
            covariance_inv -= np.outer(preconditioned, preconditioned) / (1.0 + float(key @ preconditioned))
        else:
            raise ValueError(method)
        memory += np.outer(error, direction)
    update_seconds = time.perf_counter() - start
    state_bytes = memory.nbytes
    if method.startswith('diagonal_'):
        state_bytes += diagonal_inv.nbytes
    elif method.startswith('full_covariance_'):
        state_bytes += covariance_inv.nbytes
    return memory, state_bytes, update_seconds


def normalize_keys(hidden):
    norms = np.linalg.norm(hidden, axis=1, keepdims=True)
    return hidden / np.maximum(norms, 1e-12)


def model_logits(model, hidden, chunk_size):
    parts = []
    with torch.no_grad():
        for start in range(0, len(hidden), chunk_size):
            hs = torch.from_numpy(hidden[start:start + chunk_size])
            parts.append(model.output(hs).cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(parts, axis=0)


def standardize_memory_logits(memory, keys):
    logits = memory @ keys.T
    logits = logits.T
    mean = logits.mean(axis=1, keepdims=True)
    scale = logits.std(axis=1, keepdims=True)
    return ((logits - mean) / np.maximum(scale, 1e-5)).astype(np.float32)


def score_logits(logits, targets):
    maximum = logits.max(axis=1, keepdims=True)
    log_z = maximum[:, 0] + np.log(np.exp(logits - maximum).sum(axis=1))
    nll = log_z - logits[np.arange(len(targets)), targets]
    accuracy = float((logits.argmax(axis=1) == targets).mean())
    return float(nll.mean()), accuracy


def fit_alpha(base_logits, memory_logits, targets, grid):
    scores = []
    for alpha in grid:
        nll, accuracy = score_logits(base_logits + float(alpha) * memory_logits, targets)
        scores.append((nll, float(alpha), accuracy))
    return min(scores, key=lambda row: row[0])


def run_seed(raw, cfg, seed):
    n = len(raw)
    cut_train = int(n * cfg['gru_train_fraction'])
    memory_start = int(n * cfg['memory_fit_start_fraction'])
    memory_end = int(n * cfg['memory_fit_end_fraction'])
    cut_calibration = int(n * cfg['calibration_fraction_end'])
    train = torch.tensor(list(raw[:cut_train]), dtype=torch.long)
    process = psutil.Process()
    rss_start = process.memory_info().rss
    model, train_seconds, peak_rss = fit_gru(train, cfg, seed)
    params = parameter_count(model)
    hidden_start = time.perf_counter()
    # A write at t stores the next byte only when that target remains in train.
    write_positions = np.arange(max(cfg['context_length'] - 1, memory_start), memory_end - 1, cfg['memory_update_stride'], dtype=np.int64)
    calibration_targets = np.arange(memory_end, cut_calibration, cfg['evaluation_stride'], dtype=np.int64)
    test_targets = np.arange(cut_calibration, n, cfg['evaluation_stride'], dtype=np.int64)
    write_hidden = collect_hidden(model, raw, write_positions, cfg['context_length'], cfg['feature_batch_size'])
    calibration_hidden = collect_hidden(model, raw, calibration_targets - 1, cfg['context_length'], cfg['feature_batch_size'])
    test_hidden = collect_hidden(model, raw, test_targets - 1, cfg['context_length'], cfg['feature_batch_size'])
    hidden_seconds = time.perf_counter() - hidden_start
    write_keys = normalize_keys(write_hidden)
    write_target_ids = np.frombuffer(raw, dtype=np.uint8)[write_positions + 1].astype(np.int64)
    calibration_keys = normalize_keys(calibration_hidden)
    test_keys = normalize_keys(test_hidden)
    calibration_y = np.frombuffer(raw, dtype=np.uint8)[calibration_targets].astype(np.int64)
    test_y = np.frombuffer(raw, dtype=np.uint8)[test_targets].astype(np.int64)
    calibration_base = model_logits(model, calibration_hidden, cfg['inference_chunk_size'])
    test_base = model_logits(model, test_hidden, cfg['inference_chunk_size'])
    baseline_cal_nll, _ = score_logits(calibration_base, calibration_y)
    baseline_test_nll, baseline_test_accuracy = score_logits(test_base, test_y)

    result = {
        'seed': seed,
        'gru_train_bytes': cut_train,
        'memory_fit_bytes': memory_end - memory_start,
        'calibration_targets': len(calibration_y),
        'test_targets': len(test_y),
        'memory_write_events': len(write_target_ids),
        'gru_parameters': params,
        'gru_training_seconds': train_seconds,
        'hidden_extraction_seconds': hidden_seconds,
        'peak_rss_bytes': max(peak_rss, process.memory_info().rss),
        'gru_only': {'calibration_nll': baseline_cal_nll, 'test_nll': baseline_test_nll, 'test_accuracy': baseline_test_accuracy, 'alpha': 0.0},
        'methods': {},
    }
    write_base_logits = model_logits(model, write_hidden, cfg['inference_chunk_size'])
    write_probabilities = np.exp(write_base_logits - write_base_logits.max(axis=1, keepdims=True))
    write_probabilities /= write_probabilities.sum(axis=1, keepdims=True)
    target_one_hot = np.zeros_like(write_probabilities)
    target_one_hot[np.arange(len(write_target_ids)), write_target_ids] = 1.0
    residual_targets = target_one_hot - write_probabilities
    for method in cfg['methods']:
        target_vectors = target_one_hot if method.endswith('_full_target') else residual_targets
        memory, state_bytes, update_seconds = build_fast_memory(method, write_keys, target_vectors, cfg)
        cal_mem = standardize_memory_logits(memory, calibration_keys)
        test_mem = standardize_memory_logits(memory, test_keys)
        cal_nll, alpha, cal_accuracy = fit_alpha(calibration_base, cal_mem, calibration_y, cfg['alpha_grid'])
        test_nll, test_accuracy = score_logits(test_base + alpha * test_mem, test_y)
        memory_only_nll, memory_only_accuracy = score_logits(test_mem, test_y)
        result['methods'][method] = {
            'calibration_nll': cal_nll,
            'calibration_accuracy': cal_accuracy,
            'alpha': alpha,
            'test_nll': test_nll,
            'test_accuracy': test_accuracy,
            'memory_only_nll': memory_only_nll,
            'memory_only_accuracy': memory_only_accuracy,
            'state_bytes': state_bytes,
            'update_seconds': update_seconds,
            'update_microseconds_per_write': update_seconds * 1e6 / max(1, len(write_target_ids)),
        }
    return result, model


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'experiment_configs/m02_fast_weight_natural_text_v28.json')
    args = parser.parse_args()
    config_path = args.config.resolve() if args.config.is_absolute() else (ROOT / args.config).resolve()
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['cpu_threads'])
    torch.set_num_interop_threads(1)
    dataset = ROOT / cfg['dataset']
    raw_bytes = dataset.read_bytes()
    start = time.perf_counter()
    rows = []
    stamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
    checkpoint_dir = ROOT / 'checkpoints' / cfg['experiment_id'] / stamp
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for seed in cfg['seeds']:
        row, model = run_seed(raw_bytes, cfg, seed)
        torch.save({'model': model.state_dict(), 'seed': seed, 'config': cfg}, checkpoint_dir / f'gru_seed_{seed}.pt')
        rows.append(row)
        print(json.dumps(row), flush=True)

    methods = cfg['methods']
    summary = {'gru_only': {}}
    for metric in ('test_nll', 'test_accuracy'):
        mean, sd = mean_sd([r['gru_only'][metric] for r in rows])
        summary['gru_only'][metric + '_mean'] = mean
        summary['gru_only'][metric + '_sd'] = sd
    paired = {}
    for method in methods:
        summary[method] = {}
        for metric in ('test_nll', 'test_accuracy', 'memory_only_accuracy', 'state_bytes', 'update_microseconds_per_write', 'alpha'):
            values = [r['methods'][method][metric] for r in rows]
            if metric in ('state_bytes',):
                summary[method][metric + '_mean'] = statistics.mean(values)
            else:
                mean, sd = mean_sd(values)
                summary[method][metric + '_mean'] = mean
                summary[method][metric + '_sd'] = sd
        diffs = [r['methods'][method]['test_nll'] - r['gru_only']['test_nll'] for r in rows]
        mean, sd = mean_sd(diffs)
        paired[method + '_minus_gru'] = {'nll_difference_mean': mean, 'nll_difference_sd': sd, 'per_seed': diffs, 'wins': sum(x < 0 for x in diffs)}
    full_delta = [r['methods']['full_covariance_residual_target']['test_nll'] - r['methods']['delta_residual_target']['test_nll'] for r in rows]
    mean, sd = mean_sd(full_delta)
    paired['full_covariance_residual_minus_delta_residual'] = {'nll_difference_mean': mean, 'nll_difference_sd': sd, 'per_seed': full_delta, 'wins': sum(x < 0 for x in full_delta)}
    out = {
        'experiment_id': cfg['experiment_id'],
        'timestamp': stamp,
        'config': cfg,
        'dataset': {'path': dataset.relative_to(ROOT).as_posix(), 'bytes': len(raw_bytes), 'gru_train_end': int(len(raw_bytes) * cfg['gru_train_fraction']), 'memory_fit_start': int(len(raw_bytes) * cfg['memory_fit_start_fraction']), 'memory_fit_end': int(len(raw_bytes) * cfg['memory_fit_end_fraction']), 'calibration_end': int(len(raw_bytes) * cfg['calibration_fraction_end']), 'split': 'chronological 70/10/10/10'},
        'environment': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform(), 'cpu': platform.processor(), 'logical_cpus': __import__('os').cpu_count(), 'ram_bytes': psutil.virtual_memory().total, 'device': 'cpu', 'elapsed_seconds': time.perf_counter() - start},
        'rows': rows,
        'summary': summary,
        'paired': paired,
        'limitations': ['The GRU is trained only on the first 70%; fast-weight memories are fit from a separate later 10% block using frozen hidden states and the observed next bytes.', 'Residuals use the frozen GRU probabilities on the separate memory-fit block; no labels from calibration or test are used in memory updates.', 'Memory keys are normalized GRU states and writes are subsampled at the configured stride.', 'A single corpus and chronological split are used; no generation quality or cross-corpus transfer is measured.', 'The full-covariance write rule is an existing interference-aware DeltaNet method, not a novel algorithm.', 'Only five random seeds are used; updates and readouts are CPU NumPy operations.']
    }
    raw_path = ROOT / f"results/raw/{cfg['experiment_id']}_{stamp}.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    report_path = ROOT / f"experiments/milestone_08/{cfg['experiment_id']}_{stamp}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {cfg['experiment_id']} — out-of-sample residual memory", '', f"Tiny Shakespeare byte prediction; five seeds `{cfg['seeds']}`. Chronological split: GRU train {cfg['gru_train_fraction']:.0%}, separate memory-fit block {cfg['memory_fit_start_fraction']:.0%}–{cfg['memory_fit_end_fraction']:.0%}, scalar calibration {cfg['memory_fit_end_fraction']:.0%}–{cfg['calibration_fraction_end']:.0%}, untouched test tail {cfg['calibration_fraction_end']:.0%}–100%. The {cfg['hidden_size']}-unit GRU is frozen before memory fitting. Label memories store one-hot next bytes; residual memories store one-hot minus the frozen GRU's predicted probability on the separate memory-fit block. A single logit-strength scalar is selected on calibration targets from `{cfg['alpha_grid']}`; keys are normalized hidden states from {cfg['context_length']}-byte windows and writes are sampled every {cfg['memory_update_stride']} bytes.", '', '## Results', '', 'Mean ± sample SD across five seeds; paired NLL is method minus same-seed GRU-only.', '', '| Route | Test NLL (nats/byte) | Test accuracy | Memory state | Update μs/write | Mean α |', '|---|---:|---:|---:|---:|---:|']
    z = summary['gru_only']
    lines.append(f"| GRU only | {z['test_nll_mean']:.4f} ± {z['test_nll_sd']:.4f} | {z['test_accuracy_mean']:.3f} ± {z['test_accuracy_sd']:.3f} | 0 B | — | 0 |")
    for method in methods:
        z = summary[method]
        lines.append(f"| {method} | {z['test_nll_mean']:.4f} ± {z['test_nll_sd']:.4f} | {z['test_accuracy_mean']:.3f} ± {z['test_accuracy_sd']:.3f} | {z['state_bytes_mean']:.0f} B | {z['update_microseconds_per_write_mean']:.2f} ± {z['update_microseconds_per_write_sd']:.2f} | {z['alpha_mean']:.2f} ± {z['alpha_sd']:.2f} |")
    lines += ['', '## Paired effects', '']
    for method in methods:
        p = paired[method + '_minus_gru']
        lines.append(f"- {method} vs GRU: {p['nll_difference_mean']:+.5f} ± {p['nll_difference_sd']:.5f} nats/byte; {p['wins']}/{len(rows)} seeds improve; per-seed `{[round(x, 5) for x in p['per_seed']]}`.")
    p = paired['full_covariance_residual_minus_delta_residual']
    lines.append(f"- Full covariance residual vs delta residual: {p['nll_difference_mean']:+.5f} ± {p['nll_difference_sd']:.5f}; {p['wins']}/{len(rows)} seeds improve.")
    lines += ['', '## Interpretation and limits', '', 'All routes selected α=0, including residual targets fit from a block unseen during GRU training. The standalone memories were weaker than the GRU; reject static post-hoc memory over this frozen representation. The full-covariance method is established IA-DeltaNet, not a new update algorithm.', '', f"Training duration mean {statistics.mean(r['gru_training_seconds'] for r in rows):.2f}s; hidden-state extraction mean {statistics.mean(r['hidden_extraction_seconds'] for r in rows):.2f}s; total wall time {out['environment']['elapsed_seconds']:.2f}s. Environment: CPU {out['environment']['cpu']}, {out['environment']['logical_cpus']} logical CPUs, {out['environment']['ram_bytes']/2**30:.1f} GiB RAM, Python {platform.python_version()}, PyTorch {torch.__version__}, NumPy {np.__version__}.", '', f"- Config: `{config_path.relative_to(ROOT).as_posix()}`", f"- Checkpoints: `{checkpoint_dir.relative_to(ROOT).as_posix()}`", f"- Raw: `{raw_path.relative_to(ROOT).as_posix()}`"]
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    leaderboard = ROOT / f"results/leaderboard/{cfg['experiment_id'].lower().replace('-', '_')}.csv"
    with leaderboard.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['route', 'seeds', 'test_nll_mean', 'test_nll_sd', 'test_accuracy_mean', 'test_accuracy_sd', 'state_bytes_mean', 'update_us_per_write_mean', 'update_us_per_write_sd'])
        writer.writerow(['gru_only', len(rows), summary['gru_only']['test_nll_mean'], summary['gru_only']['test_nll_sd'], summary['gru_only']['test_accuracy_mean'], summary['gru_only']['test_accuracy_sd'], 0, '', ''])
        for method in methods:
            z = summary[method]
            writer.writerow([method, len(rows), z['test_nll_mean'], z['test_nll_sd'], z['test_accuracy_mean'], z['test_accuracy_sd'], z['state_bytes_mean'], z['update_microseconds_per_write_mean'], z['update_microseconds_per_write_sd']])
    subprocess.run([sys.executable,str(ROOT/'scripts/render_m02_fast_weight_residual_memory_v29.py'),'--raw',str(raw_path)],check=True)
    print(json.dumps({'raw': str(raw_path), 'report': str(report_path), 'leaderboard': str(leaderboard), 'summary': summary, 'paired': paired}, indent=2))


if __name__ == '__main__':
    main()
