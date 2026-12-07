"""Run M08 surprise-triggered memory expert comparison (V01)."""
from __future__ import annotations
import importlib.util, json, math, os, platform, statistics, sys, time
from collections import deque
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

collapsed = load('collapsed_bank_for_experts', Path('scripts/run_m08_collapsed_likelihood_bank_v01.py'))
pruned = collapsed.previous
expert_arch = load('surprise_expert_architecture', Path('architectures/experimental/surprise_memory_experts_v01.py'))
base = pruned.base
MEMORY = pruned.joint.CompressedExclusiveEventPosteriorMemoryV01

def calibration(cfg):
    rates, diagnostics = {}, {}
    for sampling in cfg['key_sampling']:
        for profile in cfg['profiles']:
            condition = sampling['name'] + '__' + profile['name']
            episodes = [base.generate_static(cfg, seed, ep, profile['initial_revision'], profile['initial_noise'], sampling)
                        for seed in cfg['calibration_seeds']
                        for ep in range(cfg['calibration_episodes_per_seed'])]
            initial = base.estimate_rates(cfg, episodes, .004)
            losses, block_means = [], []
            for events in episodes:
                model = expert_arch.SurpriseMemoryExpertsV01(cfg, initial, MEMORY, 1, 0.0, 0.0)
                episode_losses = []
                for key, value in events:
                    p = model._event_details(model.experts[0], key, value)[0]
                    loss = -math.log(p); losses.append(loss); episode_losses.append(loss)
                    model.observe(key, value)
                size=cfg['trigger_window']
                block_means.extend(float(np.mean(episode_losses[i:i+size]))
                                   for i in range(0, len(episode_losses)-size+1, size))
            baseline = float(np.mean(losses))
            jumps = [right-left for left,right in zip(block_means,block_means[1:])]
            threshold = max(0.0, float(np.quantile(jumps, cfg['calibrated_trigger_quantile'])))
            rates[condition] = initial
            diagnostics[condition] = {
                'initial_rates': initial, 'baseline_predictive_nll': baseline,
                'stationary_window_jump_quantile': threshold,
                'calibration_event_count': len(losses), 'calibration_adjacent_block_count': len(jumps),
                'threshold_quantile': cfg['calibrated_trigger_quantile']}
    return rates, diagnostics

def evaluate(cfg, profile, initial, baseline_nll, threshold, method, events, snapshots):
    if not method.startswith('surprise_experts_'):
        return collapsed.evaluate(cfg, profile, initial, method, events, snapshots)
    cap = int(method.rsplit('_', 1)[1])
    model = expert_arch.SurpriseMemoryExpertsV01(cfg, initial, MEMORY, cap, baseline_nll, threshold)
    scores, traces, branch_trace, seen = {}, {}, {}, set()
    for index, (key, value) in enumerate(events):
        info = model.observe(key, value); seen.add(key)
        step = index + 1
        if step % 128 == 0:
            rates = model.rates_estimate()
            traces[step] = {**rates, 'expert_count': len(model.experts), 'active': model.active_id}
        if info['branch_created']:
            branch_trace[str(step)] = {'active_experts': len(model.experts), 'surprisal': info['surprisal'], 'jump': info['surprise_jump']}
        if step in snapshots:
            hits, seen_hits = [], []
            for subject, target in snapshots[step]:
                prediction = model.query(subject)
                hit = int(prediction == target); hits.append(hit)
                if subject in seen: seen_hits.append(hit)
            scores[step] = {'accuracy': statistics.mean(hits),
                            'seen_accuracy': statistics.mean(seen_hits) if seen_hits else None,
                            'coverage': len(seen)/cfg['subjects']}
    diagnostic = {'branch_count': len(model.branches),
                  'pre_first_shift_branches': sum(b['update'] <= cfg['phase_updates'] for b in model.branches),
                  'branches': model.branches, 'expert_switches': model.switches,
                  'max_experts_observed': max((v['active_experts'] for v in branch_trace.values()), default=1),
                  'branch_trace': branch_trace}
    return scores, traces, model.state_bytes_estimate(), diagnostic

def stat(xs):
    return {'mean': statistics.mean(xs), 'sd': statistics.stdev(xs) if len(xs)>1 else 0.0, 'per_seed': xs}

def validate_one_expert(cfg, initial, events):
    a = collapsed.arch.CollapsedEventLikelihoodBank(cfg, initial, cfg['expert_rate_evidence_decay'], MEMORY)
    b = expert_arch.SurpriseMemoryExpertsV01(cfg, initial, MEMORY, 1, 0.0, 0.0)
    errors = []
    for key, value in events:
        b.observe(key, value); a.observe(key, value)
        errors.append(abs(a.rates_estimate()['revision_probability']-b.rates_estimate()['revision_probability']))
        errors.append(abs(a.rates_estimate()['noise_probability']-b.rates_estimate()['noise_probability']))
        if a.query(key) != b.query(key):
            errors.append(1.0)
    return {'events': len(events), 'max_prediction_or_rate_error': max(errors, default=0.0),
            'passed': max(errors, default=0.0) < 1e-7}

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='experiment_configs/m08_surprise_memory_experts_v01.json')
    args = parser.parse_args()
    cfg = json.loads((ROOT/args.config).read_text(encoding='utf-8'))
    initial_by_cond, calibration_meta = calibration(cfg)
    first_sampling, first_profile = cfg['key_sampling'][0], cfg['profiles'][0]
    first_events, _ = pruned.previous.generate(cfg, cfg['calibration_seeds'][0], 0, first_profile, first_sampling)
    validation = validate_one_expert(cfg, initial_by_cond[first_sampling['name']+'__'+first_profile['name']], first_events[:256])
    methods = cfg['methods']
    out = {'config': cfg, 'environment': {'python':sys.version, 'numpy':np.__version__,
           'platform':platform.platform(), 'cpu':platform.processor(), 'logical_cpus':os.cpu_count(), 'execution':'CPU only'},
           'validation': validation, 'calibration':calibration_meta, 'summary':{}, 'rate_traces':{}, 'diagnostics':{}}
    for sampling in cfg['key_sampling']:
        for profile in cfg['profiles']:
            cond = sampling['name']+'__'+profile['name']; initial=initial_by_cond[cond]
            baseline_nll=calibration_meta[cond]['baseline_predictive_nll']
            threshold=calibration_meta[cond]['stationary_window_jump_quantile']
            acc={m:{cp:{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
            seen_acc={m:{cp:{seed:[] for seed in cfg['evaluation_seeds']} for cp in cfg['checkpoint_updates']} for m in methods}
            times={m:[] for m in methods}; states={m:[] for m in methods}; diagnostics={m:[] for m in methods}; rate_data={}
            for seed in cfg['evaluation_seeds']:
                for ep in range(cfg['evaluation_episodes_per_seed_condition']):
                    events, snapshots = pruned.previous.generate(cfg, seed, ep, profile, sampling)
                    for method in methods:
                        start=time.perf_counter()
                        scores, traces, state, diag=evaluate(cfg,profile,initial,baseline_nll,threshold,method,events,snapshots)
                        times[method].append(time.perf_counter()-start);states[method].append(state);diagnostics[method].append(diag)
                        for cp,result in scores.items():
                            acc[method][cp][seed].append(result['accuracy'])
                            seen_acc[method][cp][seed].append(result['seen_accuracy'])
                        if method.startswith('surprise_experts_'):
                            for cp,rates in traces.items():
                                slot=rate_data.setdefault(method,{}).setdefault(str(cp),{'r':[],'n':[],'experts':[]})
                                slot['r'].append(rates['revision_probability']);slot['n'].append(rates['noise_probability']);slot['experts'].append(rates['expert_count'])
            out['summary'][cond]={}
            for method in methods:
                out['summary'][cond][method]={}
                for cp in cfg['checkpoint_updates']:
                    out['summary'][cond][method][str(cp)]={
                        'accuracy':stat([statistics.mean(acc[method][cp][seed]) for seed in cfg['evaluation_seeds']]),
                        'seen_accuracy':stat([statistics.mean(seen_acc[method][cp][seed]) for seed in cfg['evaluation_seeds']])}
                out['summary'][cond][method]['median_seconds_per_episode']=statistics.median(times[method])
                out['summary'][cond][method]['state_bytes_mean']=statistics.mean(states[method])
                if method.startswith('surprise_experts_'):
                    out['diagnostics'].setdefault(cond,{})[method]=diagnostics[method]
            out['rate_traces'][cond]={m:{cp:{'revision':statistics.mean(v['r']),'noise':statistics.mean(v['n']),'mean_expert_count':statistics.mean(v['experts'])} for cp,v in data.items()} for m,data in rate_data.items()}
    primary=cfg['predeclared_criteria']['primary_method'];cp=str(cfg['phase_updates']+cfg['predeclared_criteria']['checkpoint_updates_after_shift']);crit=cfg['predeclared_criteria']
    gain=sum(out['summary'][c][primary][cp]['accuracy']['mean'] >= out['summary'][c]['collapsed_bank_995'][cp]['accuracy']['mean']+.01 for c in out['summary'])
    within=sum(out['summary'][c][primary][cp]['accuracy']['mean'] >= out['summary'][c]['full_exact_bank_995'][cp]['accuracy']['mean']-.03 for c in out['summary'])
    state_ratio=max(out['summary'][c][primary]['state_bytes_mean']/out['summary'][c]['top2_frozen']['state_bytes_mean'] for c in out['summary'])
    time_ratio=max(out['summary'][c][primary]['median_seconds_per_episode']/out['summary'][c]['top2_window_512_128']['median_seconds_per_episode'] for c in out['summary'])
    pre_branches=[diag['pre_first_shift_branches'] for c in out['diagnostics'] for diag in out['diagnostics'][c][primary]]
    mean_pre=statistics.mean(pre_branches) if pre_branches else 0.0
    out['predeclared_criteria_check']={'primary':primary,'checkpoint':int(cp),'conditions_gain_1pp_over_collapsed':gain,
      'conditions_within_3pp_full_bank':within,'max_state_multiple_frozen_top2':state_ratio,
      'max_runtime_multiple_window':time_ratio,'mean_pre_shift_branches_per_episode':mean_pre,
      'passed':gain>=crit['min_conditions_gain_1pp_over_collapsed'] and within>=crit['min_conditions_within_3pp_full_bank']
       and state_ratio<=crit['max_state_multiple_of_frozen_top2'] and time_ratio<=crit['max_episode_time_multiple_of_window']
       and mean_pre<=crit['max_mean_pre_shift_branches_per_episode'],'criteria':crit}
    out['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    raw=ROOT/'results/raw'/f"{cfg['experiment_id']}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    compact={'raw':raw.relative_to(ROOT).as_posix(),'validation':validation,'criteria':out['predeclared_criteria_check'],
      'accuracy':{c:{m:{cp:round(out['summary'][c][m][cp]['accuracy']['mean'],4) for cp in ['1536','2560','3072']} for m in methods} for c in out['summary']},
      'runtime_state':{m:{'ms':round(statistics.mean(out['summary'][c][m]['median_seconds_per_episode'] for c in out['summary'])*1000,2),
        'bytes':round(statistics.mean(out['summary'][c][m]['state_bytes_mean'] for c in out['summary']))} for m in methods}}
    print(json.dumps(compact,indent=2))

if __name__=='__main__': main()
