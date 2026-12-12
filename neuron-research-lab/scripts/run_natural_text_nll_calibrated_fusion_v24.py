"""Fit memory/GRU fusion against held-out byte log loss, then test later text."""
from __future__ import annotations
import json,math,platform,random,statistics,sys,time,subprocess
from datetime import datetime
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import run_natural_text_gated_retrieval_lm_v01 as lm
from architectures.experimental.compact_open_address_byte_ngram_v01 import CompactOpenAddressByteNgramV01

class NLLGate(nn.Module):
    def __init__(self,nfeat=8,width=16):
        super().__init__();self.net=nn.Sequential(nn.Linear(nfeat,width),nn.Tanh(),nn.Linear(width,1))
    def forward(self,x):return self.net(x).sigmoid().squeeze(-1)

def batch_outputs(model,index,stream,positions,ctx,backoff):
    # Each position predicts its following byte; contexts are clipped at the same length.
    xs=[];targets=[]
    for pos in positions:
        lo=max(0,pos-ctx+1);seq=stream[lo:pos+1]
        if len(seq)<ctx:seq=[0]*(ctx-len(seq))+seq
        xs.append(seq);targets.append(stream[pos+1])
    x=torch.tensor(xs,dtype=torch.long);y=torch.tensor(targets,dtype=torch.long)
    with torch.no_grad():
        h,_=model.backbone.recurrent(model.backbone.embedding(x));logits=model.backbone.output(h[:,-1]);p_lm=logits.softmax(-1)
        d,s=index.features([p+1 for p in positions],stream,exclude_current=False,backoff=backoff)
        order=np.asarray(index.last_selected_orders,dtype=np.float32)/4.0
        hmem=torch.from_numpy(order).float()[:,None]
        # Model-facing query features, all causal and target-independent.
        pl=p_lm.clamp_min(1e-9);pm=d.clamp_min(1e-9)
        ent_lm=-(pl*pl.log()).sum(-1)/math.log(256);ent_mem=-(pm*pm.log()).sum(-1)/math.log(256)
        kl_lm_mem=(pl*(pl.log()-pm.log())).sum(-1).clamp(0,20)/20
        agree=(p_lm.argmax(-1)==d.argmax(-1)).float()
        feats=torch.cat([s[:,:3],hmem,ent_lm[:,None],ent_mem[:,None],kl_lm_mem[:,None],agree[:,None]],dim=1)
    return feats,d,p_lm,y

def fit_model(seed,cfg,train,index):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed);torch.set_num_threads(cfg['cpu_threads'])
    model=lm.RetrievalGRU(cfg['hidden_size'],'gru_no_retrieval',cfg['gate_hidden'],cfg['fixed_mix']);opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);g=torch.Generator().manual_seed(seed+77)
    t0=time.perf_counter()
    for _ in range(cfg['steps']):
        starts=torch.randint(0,len(train)-cfg['context_length']-1,(cfg['batch_size'],),generator=g);x,y=lm.windows(train,starts,cfg['context_length']);p,_=model(x)
        loss=F.nll_loss(p.clamp_min(1e-9).log().reshape(-1,256),y.reshape(-1));opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.training_seconds=time.perf_counter()-t0
    return model

def score_route(p_lm,d,y,alpha):
    mix=(1-alpha[:,None])*p_lm+alpha[:,None]*d if isinstance(alpha,torch.Tensor) else (1-alpha)*p_lm+alpha*d
    return float(-mix[torch.arange(len(y)),y].clamp_min(1e-9).log().mean()),float((mix.argmax(-1)==y).float().mean())

def run_seed(cfg,seed):
    raw=(ROOT/cfg['dataset']).read_bytes();n=len(raw);cut1=int(n*cfg['train_fraction']);cut2=int(n*cfg['calibration_fraction_end']);stream=list(raw);train=stream[:cut1]
    index=CompactOpenAddressByteNgramV01(cfg['order'],1);rss0=psutil.Process().memory_info().rss;build_s=index.build(train);rss=max(0,psutil.Process().memory_info().rss-rss0)
    model=fit_model(seed,cfg,train,index);model.eval()
    # Sample every configured stride to cap CPU/memory while preserving temporal ordering.
    cal_positions=list(range(cut1+cfg['context_length'],cut2-1,cfg['position_stride']))
    test_positions=list(range(cut2+cfg['context_length'],n-1,cfg['position_stride']))
    t0=time.perf_counter();fc,dc,pc,yc=batch_outputs(model,index,stream,cal_positions,cfg['context_length'],True);cal_inference_s=time.perf_counter()-t0
    t0=time.perf_counter();ft,dt,pt,yt=batch_outputs(model,index,stream,test_positions,cfg['context_length'],True);test_inference_s=time.perf_counter()-t0
    # Standardize features using calibration rows only; fit fusion solely against byte NLL.
    mu=fc.mean(0);sd=fc.std(0).clamp_min(1e-5);fc=(fc-mu)/sd;ft=(ft-mu)/sd
    torch.manual_seed(seed+901);gate=NLLGate(fc.shape[1],cfg['gate_width']);nn.init.constant_(gate.net[-1].bias,math.log(cfg['gate_init_alpha']/(1-cfg['gate_init_alpha'])));optimizer=torch.optim.AdamW(gate.parameters(),lr=cfg['gate_lr'],weight_decay=cfg['gate_weight_decay'])
    t0=time.perf_counter()
    for _ in range(cfg['gate_steps']):
        alpha=gate(fc);mix=(1-alpha[:,None])*pc+alpha[:,None]*dc;loss=-mix[torch.arange(len(yc)),yc].clamp_min(1e-9).log().mean();optimizer.zero_grad();loss.backward();optimizer.step()
    gate_fit_s=time.perf_counter()-t0
    # Matched calibration-only scalar baseline: same target NLL, no context features.
    scalar_logit=nn.Parameter(torch.tensor(math.log(cfg['gate_init_alpha']/(1-cfg['gate_init_alpha'])),dtype=torch.float32));scalar_opt=torch.optim.Adam([scalar_logit],lr=cfg['gate_lr'])
    for _ in range(cfg['gate_steps']):
        a=scalar_logit.sigmoid();mix=(1-a)*pc+a*dc;loss=-mix[torch.arange(len(yc)),yc].clamp_min(1e-9).log().mean();scalar_opt.zero_grad();loss.backward();scalar_opt.step()
    with torch.no_grad():ag=gate(ft);scalar_test_alpha=scalar_logit.sigmoid();scalar_alphas=torch.full((len(yt),),float(scalar_test_alpha))
    results={}
    for mix in cfg['fixed_mixes']:
        nll,acc=score_route(pt,dt,yt,float(mix));results[f'fixed_{mix:.2f}']={'nll':nll,'accuracy':acc,'mean_alpha':float(mix)}
    nll,acc=score_route(pt,dt,yt,ag);results['nll_calibrated_gate']={'nll':nll,'accuracy':acc,'mean_alpha':float(ag.mean()),'alpha_sd':float(ag.std()),'gate_parameters':sum(p.numel() for p in gate.parameters())}
    nll,acc=score_route(pt,dt,yt,scalar_alphas);results['calibrated_scalar_mix']={'nll':nll,'accuracy':acc,'mean_alpha':float(scalar_test_alpha),'alpha_sd':0.,'gate_parameters':1}
    nll0,acc0=score_route(pt,dt,yt,torch.zeros_like(ag));results['gru_only']={'nll':nll0,'accuracy':acc0,'mean_alpha':0.}
    return {'seed':seed,'calibration_positions':len(yc),'test_positions':len(yt),'index_build_seconds':build_s,'gru_training_seconds':model.training_seconds,'calibration_inference_seconds':cal_inference_s,'test_inference_seconds':test_inference_s,'gate_fit_seconds':gate_fit_s,'index_estimated_bytes':index.estimated_payload_bytes,'index_rss_delta_bytes':rss,'process_rss_end_bytes':psutil.Process().memory_info().rss,'lm_parameters':sum(p.numel() for p in model.parameters()),'results':results}

def main():
    cfg=json.loads((ROOT/'experiment_configs/natural_text_nll_calibrated_fusion_v24.json').read_text(encoding='utf-8'));t0=time.perf_counter();runs=[]
    for seed in cfg['seeds']:
        row=run_seed(cfg,seed);runs.append(row);print(json.dumps(row),flush=True)
    routes=list(runs[0]['results']);summary={}
    for route in routes:
        vals=[r['results'][route]['nll'] for r in runs];acc=[r['results'][route]['accuracy'] for r in runs]
        summary[route]={'nll_mean':statistics.mean(vals),'nll_sd':statistics.stdev(vals),'accuracy_mean':statistics.mean(acc),'accuracy_sd':statistics.stdev(acc),'alpha_mean':statistics.mean(r['results'][route]['mean_alpha'] for r in runs),'alpha_sd':statistics.stdev(r['results'][route]['mean_alpha'] for r in runs)}
    paired={}
    for route in routes:
        if route=='gru_only':continue
        ref='fixed_0.93';diff=[r['results'][route]['nll']-r['results'][ref]['nll'] for r in runs]
        paired[route+'_minus_'+ref]={'mean':statistics.mean(diff),'sd':statistics.stdev(diff),'per_seed':diff,'wins':sum(x<0 for x in diff)}
        if route!='calibrated_scalar_mix':
            scalar_diff=[r['results'][route]['nll']-r['results']['calibrated_scalar_mix']['nll'] for r in runs]
            paired[route+'_minus_calibrated_scalar_mix']={'mean':statistics.mean(scalar_diff),'sd':statistics.stdev(scalar_diff),'per_seed':scalar_diff,'wins':sum(x<0 for x in scalar_diff)}
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'device':'cpu','process_rss_end_bytes':psutil.Process().memory_info().rss,'elapsed_seconds':time.perf_counter()-t0},'runs':runs,'summary':summary,'paired':paired,'limitations':['GRU and memory are fit on the first 80%; gate is fit on a separate 10% calibration section; final 10% is untouched.','Only every third byte is sampled for fusion calibration/evaluation to keep this CPU experiment bounded.','Gate optimization is on the same corpus calibration section; cross-corpus transfer of this NLL-trained gate is a subsequent test.','The V24 feature vector contains a duplicated memory-entropy column; this is preserved for exact reproduction and should be removed in follow-up.','This is a small byte-GRU and n-gram memory experiment, not a competitive-scale LLM.']}
    raw=ROOT/f"results/raw/{cfg['experiment_id']}_{stamp}.json";raw.write_text(json.dumps(out,indent=2),encoding='utf-8')
    lines=[f"# {cfg['experiment_id']} — NLL-calibrated fusion",'',f"Five paired seeds on `{cfg['dataset']}`. GRU and compact backoff index use the first {cfg['train_fraction']:.0%}; fusion calibration uses the next {cfg['calibration_fraction_end']-cfg['train_fraction']:.0%}; final {1-cfg['calibration_fraction_end']:.0%} is untouched. Fusion fitting uses every {cfg['position_stride']}rd byte in the calibration segment and optimizes next-byte log loss directly. GRU: {runs[0]['lm_parameters']} parameters. Gate: {runs[0]['results']['nll_calibrated_gate']['gate_parameters']} parameters.",'','| Route | Test NLL mean ± SD | Accuracy | Mean alpha |','|---|---:|---:|---:|']
    for route,z in summary.items():lines.append(f"| {route} | {z['nll_mean']:.5f} ± {z['nll_sd']:.5f} | {z['accuracy_mean']:.3f} ± {z['accuracy_sd']:.3f} | {z['alpha_mean']:.3f} ± {z['alpha_sd']:.3f} |")
    lines += ['', '**Paired effects vs fixed 0.93 and calibration-optimized scalar:**']
    for k,v in paired.items():lines.append(f"- {k}: {v['mean']:+.5f} ± {v['sd']:.5f} nats/byte; {v['wins']}/{len(runs)} seeds improve; per-seed {[round(x,5) for x in v['per_seed']]}")
    lines += ['', '**Interpretation:** the feature gate must beat both the predeclared fixed 0.93 mix and the calibration-optimized constant mix on untouched test bytes across seeds to show that its context features add value; any gain must justify extra fit/inference cost. Calibration targets are used only in the middle split.','',f"Mean GRU fit: {statistics.mean(r['gru_training_seconds'] for r in runs):.2f} s; mean gate fit: {statistics.mean(r['gate_fit_seconds'] for r in runs):.2f} s; mean index build: {statistics.mean(r['index_build_seconds'] for r in runs):.2f} s. Timed scoring includes batched model and index inference; this runner reports test inference duration per seed in raw JSON.",'',f"Raw: `{raw.relative_to(ROOT).as_posix()}`"]
    report=ROOT/f"experiments/milestone_08/{cfg['experiment_id']}_{stamp}.md";report.write_text('\n'.join(lines),encoding='utf-8');subprocess.run([sys.executable,str(ROOT/'scripts/render_natural_text_nll_fusion_v24.py'),'--raw',str(raw)],check=True);print(json.dumps({'raw':str(raw),'report':str(report),'summary':summary,'paired':paired},indent=2))
if __name__=='__main__':main()
