import json, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from architectures.experimental.fast_weight_memory_v1 import DeltaFastWeightV2
from datasets.synthetic.associative_recall import generate

def main():
 c=json.loads((ROOT/"experiment_configs/m01_delta_step_sweep.json").read_text()); runs=[]
 for n in c["binding_counts"]:
  for seed in c["seeds"]:
   k,v,y,q=generate(seed+1000*n,n,c["key_dim"],c["value_dim"])
   for eta in c["etas"]:
    m=DeltaFastWeightV2(c["key_dim"],c["value_dim"],eta); t=time.perf_counter(); m.fit(k,v); train=time.perf_counter()-t
    t=time.perf_counter(); pred=np.array([np.argmax(m.read(z)) for z in q]); infer=time.perf_counter()-t
    runs.append({"binding_count":n,"seed":seed,"eta":eta,"accuracy":float(np.mean(pred==y)),"train_seconds":train,"inference_seconds":infer,"state_scalars":m.parameter_count,"peak_rss_bytes":None})
 grouped={}
 for r in runs: grouped.setdefault((r["binding_count"],r["eta"]),[]).append(r["accuracy"])
 summary=[{"binding_count":n,"eta":e,"accuracy_mean":float(np.mean(v)),"accuracy_std":float(np.std(v,ddof=1))} for (n,e),v in grouped.items()]
 result={"config":c,"runs":runs,"summary":summary}; stamp=__import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S'); raw=ROOT/"results/raw"/f"{c['experiment_id']}_{stamp}.json"; raw.write_text(json.dumps(result,indent=2))
 report=[f"# {c['experiment_id']}","","- Question: can damping the delta correction mitigate interference observed in v1?","- Hypothesis: smaller eta may preserve earlier associations, trading off adaptation speed.",f"- Config: `{json.dumps(c)}`","- Environment: NumPy CPU; see M01 initialization record.","- Metrics: exact recall mean ± sample SD over three fixed seeds; per-seed runtimes and state sizes in raw JSON.","","## Results",""]
 report += [f"- N={x['binding_count']}, eta={x['eta']}: {x['accuracy_mean']:.4f} ± {x['accuracy_std']:.4f}" for x in summary]
 report += ["","- Limitations: only clean-key one-shot episodes, 3 seeds; no neural baseline or RSS measurement.","- Decision: retain only if matched-budget results justify complexity; sweep is diagnostic.","- Next: use best eta on noisy-key retrieval and reversed presentation order.",f"- Raw record: `{raw.relative_to(ROOT)}`"]
 out=ROOT/"experiments/milestone_02"/f"{c['experiment_id']}_{stamp}.md"; out.write_text("\n".join(report)+"\n"); print(json.dumps({"raw":str(raw.relative_to(ROOT)),"report":str(out.relative_to(ROOT)),"summary":summary},indent=2))
if __name__=='__main__': main()
