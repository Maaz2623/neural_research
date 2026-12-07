"""Stress EDRN v0.2 against unannounced one-event revisions and varied noise."""
import json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.event_driven_relational_v02 import EventDrivenRelationalNeuronV02, LastWriteRelationalMemory
from datasets.synthetic.relational_stream import make_episode_single_revision

GROUPS=('initial','redundant','revision','noise','final')

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='experiment_configs/m03_event_driven_single_revision_v04.json');args=ap.parse_args()
    c=json.loads((ROOT/args.config).read_text(encoding='utf-8'));started=datetime.now(timezone.utc).isoformat();rows=[]
    for noise in c['noise_rates']:
        revision=c['revision_probability'];redundant=1-revision-noise
        if redundant<0: raise ValueError('revision and noise probabilities exceed 1')
        probs=(redundant,revision,1-redundant-revision)
        for seed in c['seeds']:
            episodes=[make_episode_single_revision(seed*1000000+i,c['contexts'],c['subjects'],c['relations'],c['values'],c['updates_per_episode'],probs,c['query_block_size']) for i in range(c['episodes_per_seed'])]
            for arch in ('edrn_v02','last_write'):
                correct={g:0 for g in GROUPS};total={g:0 for g in GROUPS};writes=[];sizes=[];t=time.perf_counter()
                for events in episodes:
                    m=EventDrivenRelationalNeuronV02() if arch=='edrn_v02' else LastWriteRelationalMemory()
                    for i,e in enumerate(events):
                        if e['kind']=='observe':
                            m.step(e,i) if arch=='edrn_v02' else m.observe(e)
                        else:
                            pred=m.step(e,i) if arch=='edrn_v02' else m.query(e)
                            g=e['group'];total[g]+=1;correct[g]+=int(pred==e['value'])
                    writes.append(m.writes);sizes.append(m.state_bytes_estimate())
                elapsed=time.perf_counter()-t
                rows.append({'noise_rate':noise,'seed':seed,'architecture':arch,'accuracy':sum(correct.values())/sum(total.values()),
                             'accuracy_by_query_type':{g:correct[g]/max(1,total[g]) for g in GROUPS},'query_counts':total,
                             'episodes':len(episodes),'queries_per_second':sum(total.values())/max(elapsed,1e-12),
                             'processing_seconds':elapsed,'mean_state_bytes_estimate':float(np.mean(sizes)),
                             'mean_relation_writes':float(np.mean(writes)),'mean_observations':float(np.mean([sum(e['kind']=='observe' for e in ep) for ep in episodes]))})
    summary=[]
    for noise in c['noise_rates']:
        for arch in ('edrn_v02','last_write'):
            rr=[r for r in rows if r['noise_rate']==noise and r['architecture']==arch]
            summary.append({'noise_rate':noise,'architecture':arch,
                'accuracy_by_query_type':{g:{'mean':float(np.mean([r['accuracy_by_query_type'][g] for r in rr])),'std':float(np.std([r['accuracy_by_query_type'][g] for r in rr],ddof=1))} for g in GROUPS},
                **{k:{'mean':float(np.mean([r[k] for r in rr])),'std':float(np.std([r[k] for r in rr],ddof=1))} for k in ('accuracy','processing_seconds','queries_per_second','mean_state_bytes_estimate','mean_relation_writes','mean_observations')}})
    env={'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'device':'cpu','logical_cpus':__import__('os').cpu_count()}
    result={'config':c,'started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'environment':env,'protocol':'single observation per true revision; single observation per noise event; queries delayed until after four distinct slots; slot/value format is identical for both event types','runs':rows,'summary':summary}
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=ROOT/'experiments/milestone_03'/f"{c['experiment_id']}_{stamp}.md";lines=[f"# {c['experiment_id']}",'',f"- Started UTC: {started}",f"- Configuration: `{json.dumps(c)}`",f"- Environment: `{json.dumps(env)}`",'- Research question: does EDRN v0.2 retain an advantage when the repeated-revision cue is removed and the rate of contradictory noise varies?','- Hypothesis: the immediate-duplicate confirmation rule will reject genuine single-event revisions; last-write will accept revisions but be corrupted by one-off noise.','- Protocol: each true revision and each noise event is one observation, indistinguishable in its slot/value encoding. Four distinct slots are updated before queries. Noise rate varies while revision rate remains fixed at the configured value; redundant events take the remaining probability. Five seeds; 256 independent episodes per seed and condition.','- Metrics: query accuracy by event class, state-size estimate, committed writes, and CPU stream-processing time. State size is a Python object estimate, not process peak memory.','', '## Mean ± sample SD over five seeds','']
    for s in summary:
        by='; '.join(f"{g} {v['mean']:.3f}±{v['std']:.3f}" for g,v in s['accuracy_by_query_type'].items())
        lines.append(f"- Noise {s['noise_rate']:.2f}, **{s['architecture']}**: total {s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f}; {by}; state {s['mean_state_bytes_estimate']['mean']:.0f} B; writes {s['mean_relation_writes']['mean']:.1f}; stream time {s['processing_seconds']['mean']:.4f}±{s['processing_seconds']['std']:.4f}s.")
    lines += ['', '- Interpretation: report empirical outcomes only; the protocol makes revision and noise locally unidentifiable, so any distinction requires additional temporal evidence, metadata, or a task prior.','- Decision: determine whether v0.2 is a useful noise filter or a generally better continual memory. Do not generalize beyond this symbolic stream.','- Next: if the measured trade-off matches the hypothesis, test an explicit bounded-evidence/confidence rule against v0.2 and last-write under matched event statistics.',f"- Raw result: `{raw.relative_to(ROOT)}`",'']
    report.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
