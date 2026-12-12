"""Paired-world test: can new-source agreement reveal truth without an anchor?"""
import json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12
from architectures.experimental.edrn_per_fact_evidence_v11 import PerFactEvidenceMemoryV11
from architectures.experimental.source_gated_temporal_memory_v02 import SourceGatedTemporalMemoryV02

SEEDS=[15013,15017,15031,15053,15061]

def one(seed):
    rng=random.Random(seed);old=rng.randrange(24);candidate=rng.choice([v for v in range(24) if v!=old])
    out={n:[] for n in ('last_write','temporal_v12','edrn_v11','sgtm_v02')}
    for world in ('candidate_is_true','old_is_true'):
        models={'temporal_v12':TemporalValidityMemoryV12(1,1,1),
          'edrn_v11':PerFactEvidenceMemoryV11(1,1,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4),
          'sgtm_v02':SourceGatedTemporalMemoryV02(1,1,1,reputation_threshold=.8,min_resolved=3,half_life_events=256,local_evidence_window=4)}
        lw=None
        for t in range(6):
            for src in (1,2):
                e={'kind':'observe','context':0,'subject':0,'relation':0,'value':old,'source_id':src,'valid_at':1000}
                lw=old;models['temporal_v12'].step(dict(e,kind='write'),t*2+src)
                models['edrn_v11'].step(e,t*2+src);models['sgtm_v02'].step(e,t*2+src)
        # Identical unanchored evidence in both worlds: two newly rotated source IDs agree.
        target=candidate if world=='candidate_is_true' else old
        for idx,src in enumerate((5,6),20):
            e={'kind':'observe','context':0,'subject':0,'relation':0,'value':candidate,'source_id':src,'valid_at':1200}
            lw=candidate;models['temporal_v12'].step(dict(e,kind='write'),idx)
            models['edrn_v11'].step(e,idx);models['sgtm_v02'].step(e,idx)
        preds={'last_write':lw}
        for n,m in models.items():preds[n]=m.step({'kind':'query','context':0,'subject':0,'relation':0},30)
        for n,p in preds.items():out[n].append({'world':world,'prediction':p,'correct':p==target})
    summary={n:{'paired_predictions_equal':out[n][0]['prediction']==out[n][1]['prediction'],
                'balanced_accuracy':sum(x['correct'] for x in out[n])/2} for n in out}
    return {'seed':seed,'old_value':old,'candidate_value':candidate,'worlds':out,'summary':summary}

def main():
    runs=[one(s) for s in SEEDS]
    names=('last_write','temporal_v12','edrn_v11','sgtm_v02')
    summary={n:{'balanced_accuracy_mean':sum(r['summary'][n]['balanced_accuracy'] for r in runs)/len(runs),
      'identical_predictions_in_all_pairs':all(r['summary'][n]['paired_predictions_equal'] for r in runs)} for n in names}
    data={'experiment_id':'M03-SOURCE-CHURN-IDENTIFIABILITY-V01','question':'Can a memory determine whether an unanchored agreement from new source IDs is a true update or collusive misinformation?','design':'For each seed, two worlds have identical old facts, six trusted-source warmups, and identical future-dated agreement from two new source IDs; hidden truth differs.','seeds':SEEDS,'runs':runs,'summary':summary,'conclusion':'With identical observations and opposite labels, no deterministic or stochastic observation-only method can exceed 0.5 balanced accuracy in expectation without an additional signal.'}
    raw=ROOT/'results/raw/M03-SOURCE-CHURN-IDENTIFIABILITY-V01_V01.json';raw.write_text(json.dumps(data,indent=2),encoding='utf-8')
    report=ROOT/'experiments/milestone_03/M03-SOURCE-CHURN-IDENTIFIABILITY-V01_V01.md'
    report.write_text('# M03 source-churn identifiability V01\n\n'+data['design']+'\n\n| Model | Balanced accuracy | Identical prediction in each paired world |\n|---|---:|---|\n'+''.join(f"| {n} | {summary[n]['balanced_accuracy_mean']:.3f} | {summary[n]['identical_predictions_in_all_pairs']} |\n" for n in names)+'\n**Conclusion:** source-ID rotation alone cannot identify whether new-source agreement is a genuine update or coordinated misinformation. A trusted anchor, external provenance, or an explicit decision/latency tradeoff is required. Do not tune thresholds to this indistinguishable pair.\n\n**Raw:** `results/raw/M03-SOURCE-CHURN-IDENTIFIABILITY-V01_V01.json`\n',encoding='utf-8')
    print(json.dumps({'summary':summary,'raw':str(raw),'report':str(report)},indent=2))
if __name__=='__main__':main()
