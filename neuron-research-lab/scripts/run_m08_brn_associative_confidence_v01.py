"""Transfer confidence-aware memory routing to multi-context key-value recall."""
from __future__ import annotations
import argparse,importlib.util,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('conf_route',ROOT/'scripts/run_m08_brn_confidence_copy_v01.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)

def generate_association_episode(cfg,seed,episode,noise_rates):
    rng=random.Random(seed*780011+episode*31)
    truth=[rng.randrange(cfg['values']) for _ in range(cfg['subjects'])];events=[]
    n=cfg['updates_per_episode'];switch=int(n*cfg['switch_fraction']);p_rev=cfg['revision_probability']
    for t in range(n):
        key=rng.randrange(cfg['subjects']);noise=noise_rates[0] if t<switch else noise_rates[1];u=rng.random()
        if u<p_rev:
            old=truth[key];new=rng.randrange(cfg['values']-1);new+=int(new>=old);truth[key]=new;observed=new
        elif u<p_rev+noise:
            observed=rng.randrange(cfg['values']-1);observed+=int(observed>=truth[key])
        else:observed=truth[key]
        events.append({'context':0,'subject':key,'relation':0,'value':observed})
    queries=[{'context':0,'subject':key,'relation':0,'target':int(value)} for key,value in enumerate(truth)]
    return events,queries

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m08_brn_associative_confidence_v01.json');cfg=json.loads((ROOT/ap.parse_args().config).read_text(encoding='utf-8'))
    r.b.m.generate_episode=generate_association_episode
    # Reuse the reviewed training/evaluation pipeline and replace only the task generator.
    import os
    os.chdir(ROOT)
    original=sys.argv[:]
    try:
        # The existing runner's criterion uses this standardized view; seed count
        # controls discovery vs confirmation thresholds from this config.
        crit=cfg['criterion'];cfg['criterion']={'min_mean_gain':crit['discovery_min_mean_gain'] if len(cfg['seeds'])>=10 else crit['confirmation_min_mean_gain'],'min_wins_vs_global':crit['discovery_min_wins_global'] if len(cfg['seeds'])>=10 else crit['confirmation_min_wins'],'min_wins_vs_last_write':crit['discovery_min_wins_last_write'] if len(cfg['seeds'])>=10 else crit['confirmation_min_wins']}
        temp=ROOT/'experiment_configs'/'_active_associative_confidence_config.json';temp.write_text(json.dumps(cfg,indent=2),encoding='utf-8');sys.argv=['run_m08_brn_confidence_copy_v01.py','--config','experiment_configs/_active_associative_confidence_config.json'];r.main()
    finally:
        sys.argv=original
        temp=ROOT/'experiment_configs'/'_active_associative_confidence_config.json'
        if temp.exists():temp.unlink()
if __name__=='__main__':main()
