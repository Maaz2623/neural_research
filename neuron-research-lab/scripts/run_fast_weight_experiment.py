import json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from architectures.experimental.fast_weight_memory_v1 import HebbianFastWeightV1, DeltaFastWeightV1
from datasets.synthetic.associative_recall import generate

def main():
    cfg = json.loads((ROOT/"experiment_configs/m01_fast_weight_associative.json").read_text())
    rows=[]
    for n in cfg["binding_counts"]:
        for seed in cfg["seeds"]:
            k,v,y,q=generate(seed+1000*n,n,cfg["key_dim"],cfg["value_dim"],cfg["noise_std"])
            for cls in (HebbianFastWeightV1,DeltaFastWeightV1):
                model=cls(cfg["key_dim"],cfg["value_dim"])
                t=time.perf_counter(); model.fit(k,v); train=time.perf_counter()-t
                t=time.perf_counter(); pred=np.asarray([np.argmax(model.read(x)) for x in q]); infer=time.perf_counter()-t
                rows.append({"architecture":cls.version,"binding_count":n,"seed":seed,"accuracy":float(np.mean(pred==y)),"state_scalars":model.parameter_count,"train_seconds":train,"inference_seconds":infer,"peak_rss_bytes":None})
    grouped={}
    for row in rows: grouped.setdefault((row["architecture"],row["binding_count"]),[]).append(row["accuracy"])
    summary=[{"architecture":a,"binding_count":n,"accuracy_mean":float(np.mean(v)),"accuracy_std":float(np.std(v,ddof=1))} for (a,n),v in grouped.items()]
    result={"config":cfg,"started_utc":datetime.now(timezone.utc).isoformat(),"environment":{"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"cpu_logical_count":__import__('os').cpu_count()},"runs":rows,"summary":summary}
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S"); raw=ROOT/"results/raw"/f"{cfg['experiment_id']}_{stamp}.json"; raw.write_text(json.dumps(result,indent=2))
    lines=[f"# {cfg['experiment_id']}","",f"- Date (UTC): {result['started_utc']}","- Question: does normalized delta correction reduce interference versus additive Hebbian fast weights?","- Hypothesis: delta updates improve recall as the number of overlapping random bindings grows.",f"- Config: `{json.dumps(cfg)}`",f"- Environment: `{json.dumps(result['environment'])}`",f"- Raw results: `{json.dumps(rows)}`","","## Aggregates (mean ± sample SD)",""]
    lines += [f"- {x['architecture']} at {x['binding_count']} bindings: {x['accuracy_mean']:.4f} ± {x['accuracy_std']:.4f}" for x in summary]
    lines += ["",f"- Parameters: no trainable weights; episode state is {cfg['value_dim']}×{cfg['key_dim']} = {cfg['value_dim']*cfg['key_dim']} scalars per model.","- Limitations: clean query only; only three seeds; no neural baseline; timing is small and noisy; memory RSS unavailable.","- Decision: compare update rules; do not infer general superiority from this probe.","- Next: repeat with held-out noisy key queries and a continuously updated conflicting binding stream.",f"- Raw record: `{raw.relative_to(ROOT)}`"]
    report=ROOT/"experiments/milestone_02"/f"{cfg['experiment_id']}_{stamp}.md"; report.write_text("\n".join(lines)+"\n")
    print(json.dumps({"raw":str(raw.relative_to(ROOT)),"report":str(report.relative_to(ROOT)),"summary":summary},indent=2))
if __name__=="__main__": main()
