"""Out-of-time calibration of compact n-gram retrieval correctness signals."""
from __future__ import annotations
import json,math,platform,statistics,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np,psutil
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss,roc_auc_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from architectures.experimental.compact_open_address_byte_ngram_v01 import CompactOpenAddressByteNgramV01

def collect(index,stream,positions):
    dist,stats=index.features(positions,stream,exclude_current=False,backoff=True)
    target=np.asarray([stream[p] for p in positions],dtype=np.int64)
    probs=dist.numpy();top=probs.argmax(axis=1);correct=(top==target).astype(np.int8)
    order=np.asarray(index.last_selected_orders,dtype=np.float32)
    # Features exclude target and capture support, ambiguity, confidence and fallback depth.
    x=np.column_stack([stats.numpy()[:,:3],order/4.0])
    return x,correct,top,target,stats.numpy()

def calibration_summary(y,p):
    bins=[]
    for lo in np.linspace(0,0.9,10):
        hi=lo+0.1;mask=(p>=lo)&(p<(hi if hi<1 else 1.01))
        if mask.any():bins.append({'lo':float(lo),'hi':float(hi),'n':int(mask.sum()),'confidence':float(p[mask].mean()),'accuracy':float(y[mask].mean())})
    return {'brier':float(brier_score_loss(y,p)),'ece':float(sum((b['n']/len(y))*abs(b['confidence']-b['accuracy']) for b in bins)),'bins':bins}

def run(cfg,corpus):
    raw=(ROOT/corpus['path']).read_bytes();n=len(raw);a=int(n*.75);b=int(n*.90);stream=list(raw)
    index=CompactOpenAddressByteNgramV01(cfg['order'],1);rss0=psutil.Process().memory_info().rss;build_s=index.build(stream[:a]);rss=max(0,psutil.Process().memory_info().rss-rss0)
    train_positions=list(range(a+index.order,b));test_positions=list(range(b+index.order,n-1))
    xtr,ytr,_,_,_=collect(index,stream,train_positions);xte,yte,top,target,stats=collect(index,stream,test_positions)
    # Standardize only using calibration segment; no evaluation labels participate in fitting.
    mu=xtr.mean(axis=0);sd=xtr.std(axis=0);sd[sd<1e-8]=1
    clf=LogisticRegression(C=0.1,max_iter=1000,random_state=0).fit((xtr-mu)/sd,ytr)
    pred=clf.predict_proba((xte-mu)/sd)[:,1]
    constant=np.full(len(yte),float(ytr.mean()))
    topconf=xte[:,2]
    result={'corpus':corpus['name'],'bytes':n,'index_train_bytes':a,'calibration_positions':len(ytr),'evaluation_positions':len(yte),'index_build_seconds':build_s,'estimated_index_bytes':index.estimated_payload_bytes,'index_rss_delta_bytes':rss,'retrieval_coverage':float((stats[:,3]>0).mean()),'calibration_accuracy':float(ytr.mean()),'evaluation_accuracy':float(yte.mean()),'calibration_logistic':calibration_summary(yte,pred),'evaluation_base_rate':float(yte.mean()),'constant_predictor':calibration_summary(yte,constant),'top_share_predictor':calibration_summary(yte,topconf),'logistic_auc':float(roc_auc_score(yte,pred)),'weights':{'feature_order':['log_support','normalized_entropy','top_share','selected_order_div_4'],'mean':mu.tolist(),'scale':sd.tolist(),'coef':clf.coef_[0].tolist(),'intercept':float(clf.intercept_[0])}}
    slices={}
    for label,mask in [('exact_order',xte[:,3]==1.0),('backoff', (xte[:,3]>0)&(xte[:,3]<1)),('support_low',xte[:,0]<math.log1p(2)),('support_high',xte[:,0]>=math.log1p(2)),('entropy_low',xte[:,1]<.2),('entropy_high',xte[:,1]>=.2)]:
        if mask.any():slices[label]={'n':int(mask.sum()),'accuracy':float(yte[mask].mean()),'mean_support':float(xte[mask,0].mean()),'mean_entropy':float(xte[mask,1].mean()),'mean_top_share':float(xte[mask,2].mean()),'mean_predicted_reliability':float(pred[mask].mean())}
    result['slices']=slices
    return result,(xtr,ytr,xte,yte)

def main():
    cfg=json.loads((ROOT/'experiment_configs/natural_text_retrieval_reliability_v22.json').read_text(encoding='utf-8'));start=time.perf_counter();pairs=[run(cfg,c) for c in cfg['corpora']];rows=[p[0] for p in pairs]
    transfers=[]
    for source_idx,target_idx in ((0,1),(1,0)):
        src=rows[source_idx];dst=rows[target_idx];xtr,ytr,xte,yte=pairs[target_idx][1]
        mu=np.asarray(src['weights']['mean']);sd=np.asarray(src['weights']['scale']);clf=LogisticRegression(C=.1,max_iter=1000).fit((pairs[source_idx][1][0]-mu)/sd,pairs[source_idx][1][1])
        pred=clf.predict_proba((xte-mu)/sd)[:,1]
        transfers.append({'train_corpus':src['corpus'],'test_corpus':dst['corpus'],'test_accuracy':float(yte.mean()),'calibration':calibration_summary(yte,pred),'auc':float(roc_auc_score(yte,pred))})
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'peak_process_rss_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-start},'results':rows,'cross_corpus_transfer':transfers,'limitations':['Memory correctness is evaluated against next-byte top-1 labels, not the GRU prediction distribution or net mixture benefit.','Within-corpus calibration labels come from a later temporal section of that corpus; transfer check trains predictor on the other corpus calibration segment.','A logistic model estimates memory correctness using index support/entropy/top-share/order features; it is not yet integrated into the LM gate.','Only two public-domain corpora and one chronological split per corpus are used.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']} — temporal retrieval reliability calibration",'',"For each corpus, index counts use the first 75% of bytes. Fit reliability prediction on positions 75–90%; evaluate on the final 10%. All prediction features are available without the current target: log support, normalized entropy, top-byte share, and selected n-gram order. The logistic predictor is trained only on the calibration segment; the final segment is untouched.",'','| Corpus | Calibration accuracy | Test accuracy | Constant prior Brier / ECE | Top-share Brier / ECE | Logistic Brier / ECE / AUC |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['corpus']} | {r['calibration_accuracy']:.3f} | {r['evaluation_accuracy']:.3f} | {r['constant_predictor']['brier']:.4f} / {r['constant_predictor']['ece']:.4f} | {r['top_share_predictor']['brier']:.4f} / {r['top_share_predictor']['ece']:.4f} | {r['calibration_logistic']['brier']:.4f} / {r['calibration_logistic']['ece']:.4f} / {r['logistic_auc']:.4f} |")
    for r in rows:
        lines += ['',f"## {r['corpus']} strata",'','| Slice | n | Accuracy | Mean support | Mean entropy | Mean top share | Predicted reliability |','|---|---:|---:|---:|---:|---:|---:|']
        for k,v in r['slices'].items():lines.append(f"| {k} | {v['n']} | {v['accuracy']:.3f} | {v['mean_support']:.3f} | {v['mean_entropy']:.3f} | {v['mean_top_share']:.3f} | {v['mean_predicted_reliability']:.3f} |")
    lines += ['', '## Cross-corpus calibration transfer', '', '| Predictor trained on | Evaluated on | Brier | ECE | AUC |','|---|---|---:|---:|---:|']
    for r in transfers:lines.append(f"| {r['train_corpus']} | {r['test_corpus']} | {r['calibration']['brier']:.4f} | {r['calibration']['ece']:.4f} | {r['auc']:.4f} |")
    lines += ['', '**Interpretation:** useful gate inputs should predict correctness on the untouched final time segment beyond a constant rate and the raw top-share confidence. Calibration alone is not proof that gating improves NLL; next integrate the frozen predictor into an LM mixture without using evaluation targets.','',f"Raw: `{raw.relative_to(ROOT).as_posix()}`"]
    report=ROOT/f"experiments/milestone_08/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'raw':str(raw),'report':str(report),'results':rows},indent=2))
if __name__=='__main__':main()
