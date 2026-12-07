"""Fresh-seed stress test of fast-weight recall under order reversal and query noise."""
import json,sys,time,platform
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.fast_weight_memory_v1 import HebbianFastWeightV1,DeltaFastWeightV1,DeltaFastWeightV2
from datasets.synthetic.associative_recall import generate

def main():
 c=json.loads((ROOT/'experiment_configs/m01_fast_weight_robustness.json').read_text()); rows=[]
 for n in c['binding_counts']:
  for seed in c['seeds']:
   k,v,y,_=generate(seed+1000*n,n,c['key_dim'],c['value_dim'])
   for order in c['orders']:
    kk,vv=(k,v) if order=='forward' else (k[::-1],v[::-1])
    models=[('FWM-HEBBIAN-V1',HebbianFastWeightV1(c['key_dim'],c['value_dim'])),('FWM-DELTA-V1',DeltaFastWeightV1(c['key_dim'],c['value_dim'])),('FWM-DELTA-V2-ETA01',DeltaFastWeightV2(c['key_dim'],c['value_dim'],eta=.1))]
    for name,m in models:
     t=time.perf_counter();m.fit(kk,vv);train=time.perf_counter()-t
     for noise in c['query_noise_std']:
      rng=np.random.default_rng(seed+int(noise*10000)+13*n);q=k+rng.normal(scale=noise,size=k.shape);q/=np.linalg.norm(q,axis=1,keepdims=True)
      t=time.perf_counter();pred=np.asarray([np.argmax(m.read(z)) for z in q]);infer=time.perf_counter()-t
      rows.append({'model':name,'binding_count':n,'seed':seed,'order':order,'noise_std':noise,'accuracy':float(np.mean(pred==y)),'state_scalars':m.parameter_count,'train_seconds':train,'inference_seconds':infer})
    # Exact stored-key nearest-neighbor reference; state cost grows with number of bindings.
    for noise in c['query_noise_std']:
     rng=np.random.default_rng(seed+int(noise*10000)+13*n);q=k+rng.normal(scale=noise,size=k.shape);q/=np.linalg.norm(q,axis=1,keepdims=True)
     t=time.perf_counter();idx=np.argmax(q@k.T,axis=1);infer=time.perf_counter()-t
     rows.append({'model':'EXACT-KEY-LOOKUP','binding_count':n,'seed':seed,'order':'order_invariant','noise_std':noise,'accuracy':float(np.mean(y[idx]==y)),'state_scalars':int(k.size+y.size),'train_seconds':0.0,'inference_seconds':infer})
 keys=('model','binding_count','order','noise_std'); groups={}
 for r in rows:groups.setdefault(tuple(r[x] for x in keys),[]).append(r['accuracy'])
 summary=[{'model':g[0],'binding_count':g[1],'order':g[2],'noise_std':g[3],'accuracy_mean':float(np.mean(a)),'accuracy_std':float(np.std(a,ddof=1))} for g,a in groups.items()]
 result={'config':c,'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__},'runs':rows,'summary':summary}
 stamp=__import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S');raw=ROOT/'results/raw'/f"{c['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(result,indent=2))
 out=[f"# {c['experiment_id']}","",f"- Config: `{json.dumps(c)}`","- Research question: do fresh-seed recall results persist under reversed update order and noisy queries?","- Hypothesis: Hebbian memory is order-invariant; delta updates are order-sensitive; damping may help under interference.","- Dataset: fresh random keys/values per seed and capacity; same episodes for each memory rule. Exact lookup stores every key and label.","- Comparison costs: fast-weight state fixed at value_dim×key_dim scalars; exact lookup stores N×key_dim + N scalars; time is measured per episode/query batch.","","## Mean ± sample SD across fresh seeds",""]
 out += [f"- {a['model']} | N={a['binding_count']} | order={a['order']} | noise={a['noise_std']}: {a['accuracy_mean']:.4f} ± {a['accuracy_std']:.4f}" for a in summary]
 out += ["","- Limitations: 3 seeds; synthetic random associations only; label collisions make exact key lookup's key recovery imperfect at high N; no neural network baseline on this benchmark.","- Decision: assess robustness and update-order sensitivity; not a language or continual-learning claim.","- Raw runs: per-seed metrics and timing in raw JSON.",f"- Raw record: `{raw.relative_to(ROOT)}`"]
 report=ROOT/'experiments/milestone_01'/f"{c['experiment_id']}_{stamp}.md";report.write_text('\n'.join(out)+'\n');print(json.dumps({'raw':str(raw.relative_to(ROOT)),'report':str(report.relative_to(ROOT)),'summary':summary},indent=2))
if __name__=='__main__':main()
