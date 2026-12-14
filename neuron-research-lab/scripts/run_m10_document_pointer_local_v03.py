"""Test whether a local copy-gate update preserves byte-LM quality."""
from __future__ import annotations
import csv, importlib.util, json, platform, random, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, psutil, torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/file);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
v1=load("docmem_v1","run_m10_document_speaker_memory_v01.py")
v2=load("pointer_v2","run_m10_document_pointer_generation_v02.py")
EXP="M10-DOCUMENT-POINTER-LOCAL-V03"

class LocalPointer(v2.PointerByteGRU):
    def forward(self,x,hint=None,gate_only_update=False):
        h,_=self.rnn(self.emb(x));logits=self.head(h)
        if hint is None:return logits
        valid=hint>=0
        # For relational QA updates, detach the vocabulary and GRU path. The
        # copy gate learns from hidden features; ordinary text updates train
        # the language model trunk normally.
        gate_h=h.detach() if gate_only_update else h
        log_vocab=F.log_softmax(logits.detach() if gate_only_update else logits,dim=-1)
        gate=self.copy_gate(gate_h)
        generated=log_vocab+F.logsigmoid(-gate)
        copy=torch.full_like(generated,float("-inf"));copy.scatter_(2,hint.clamp_min(0).unsqueeze(-1),F.logsigmoid(gate))
        return torch.where(valid.unsqueeze(-1),torch.logaddexp(generated,copy),log_vocab)

def train(route,cfg,seed,train_rows,train_bytes,valid_bytes,eval_rows):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=LocalPointer(cfg["hidden_size"]);params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    rng=torch.Generator().manual_seed(seed+5000);corpus=torch.tensor(list(train_bytes),dtype=torch.long)
    peak=psutil.Process().memory_info().rss;t0=time.perf_counter()
    for step in range(cfg["steps"]):
        ids=torch.randint(0,len(train_rows),(cfg["batch_size"],),generator=rng)
        x,y,h,mask,_=v1.pack(train_rows,ids,use_hint=(route=="pointer_local"))
        opt.zero_grad(set_to_none=True)
        logits=model(x,h,gate_only_update=(route=="pointer_local"))
        yy=y.clone();yy[~mask]=-100;loss=F.cross_entropy(logits.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        xb,yb=v1.text_batch(corpus,cfg,rng)
        opt.zero_grad(set_to_none=True);lt=F.cross_entropy(model(xb).reshape(-1,256),yb.reshape(-1))
        lt.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%30==0:peak=max(peak,psutil.Process().memory_info().rss)
    elapsed=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss)
    text_nll,text_acc=v1.eval_text(model,valid_bytes,cfg,seed)
    qa=v2.evaluate_qa(model,eval_rows,cfg,use_pointer=(route=="pointer_local"))
    gate_mean=None
    if route=="pointer_local":
        probs=[];model.eval()
        with torch.no_grad():
            for i in range(0,len(eval_rows),cfg["batch_size"]):
                ids=list(range(i,min(i+cfg["batch_size"],len(eval_rows))))
                x,_,_,mask,_=v1.pack(eval_rows,ids,use_hint=True);h,_=model.rnn(model.emb(x));probs.extend(torch.sigmoid(model.copy_gate(h).squeeze(-1))[mask].tolist())
        gate_mean=float(np.mean(probs))
    return {"route":route,"seed":seed,"parameters":params,"training_seconds":elapsed,"peak_rss_bytes":peak,"heldout_byte_nll":text_nll,"heldout_byte_accuracy":text_acc,"mean_copy_gate_on_answer":gate_mean,"qa":qa}

def main():
    cfg=json.loads((ROOT/"experiment_configs/m10_document_pointer_local_v03.json").read_text(encoding="utf-8"));torch.set_num_threads(cfg["cpu_threads"]);torch.set_num_interop_threads(1)
    path,raw,cut,_,_,memory,test_counts,known,cold=v1.read_data()
    train_rows=v1.make_rows(memory,sorted(memory),v1.TRAIN_Q);eval_rows=v1.make_rows(memory,known,v1.TEST_Q)
    print(json.dumps({"train_QA_rows":len(train_rows),"eval_QA_rows":len(eval_rows),"known_speakers":len(known),"cold_speakers":len(cold)}),flush=True)
    records=[];stamp=datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    for seed in cfg["seeds"]:
        for route in ("no_memory","pointer_local"):
            rec=train(route,cfg,seed,train_rows,raw[:cut],raw[cut:],eval_rows);records.append(rec);print(json.dumps(rec),flush=True)
    mem={"known_test_speakers":len(known),"cold_start_test_speakers":len(cold),"known_tagged_test_lines":sum(test_counts[s] for s in known),"cold_start_tagged_test_lines":sum(test_counts[s] for s in cold),"payload_bytes":sum(map(len,memory.values()))}
    out={"experiment_id":EXP,"timestamp":stamp,"config":cfg,"dataset":{"path":str(path.relative_to(ROOT)),"bytes":len(raw),"train_bytes":cut,"test_bytes":len(raw)-cut,"split":"chronological 90/10"},"memory":mem,"qa_rows":len(eval_rows),"environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),"cpu":platform.processor(),"threads":torch.get_num_threads(),"device":"CPU"},"records":records}
    rawdir=ROOT/"results/raw";rawdir.mkdir(parents=True,exist_ok=True);rawpath=rawdir/f"{EXP}_{stamp}.json";rawpath.write_text(json.dumps(out,indent=2),encoding="utf-8");print("RAW_RESULT="+str(rawpath),flush=True)
    write_report(out,rawpath)

def write_report(out,rawpath):
    cfg=out["config"];records=out["records"];seeds=cfg["seeds"];routes=("no_memory","pointer_local");stats={}
    for route in routes:
        rs=[r for r in records if r["route"]==route];stats[route]={}
        for key,fn in (("exact",lambda r:r["qa"]["exact"]),("qa_nll",lambda r:r["qa"]["answer_nll_nats_per_byte"]),("text_nll",lambda r:r["heldout_byte_nll"]),("train_s",lambda r:r["training_seconds"]),("peak",lambda r:r["peak_rss_bytes"]),("gen_s",lambda r:r["qa"]["generation_seconds_per_query"])):
            a=[fn(r) for r in rs];stats[route][key]=(float(np.mean(a)),float(np.std(a,ddof=1)))
    paired=[next(r["qa"]["exact"] for r in records if r["route"]=="pointer_local" and r["seed"]==s)-next(r["qa"]["exact"] for r in records if r["route"]=="no_memory" and r["seed"]==s) for s in seeds]
    nll_gain=[next(r["qa"]["answer_nll_nats_per_byte"] for r in records if r["route"]=="no_memory" and r["seed"]==s)-next(r["qa"]["answer_nll_nats_per_byte"] for r in records if r["route"]=="pointer_local" and r["seed"]==s) for s in seeds]
    text_delta=[next(r["heldout_byte_nll"] for r in records if r["route"]=="pointer_local" and r["seed"]==s)-next(r["heldout_byte_nll"] for r in records if r["route"]=="no_memory" and r["seed"]==s) for s in seeds]
    stamp=out["timestamp"];stem=f"{EXP}_{stamp}";report=ROOT/"experiments/milestone_08"/f"{stem}.md";leader=ROOT/"results/leaderboard"/"m10_document_pointer_local_v03.csv";leader.parent.mkdir(parents=True,exist_ok=True)
    with leader.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["route","exact_mean","exact_sd","answer_nll_mean","answer_nll_sd","heldout_byte_nll_mean","heldout_byte_nll_sd","parameters","training_seconds_mean","peak_rss_mean"])
        for route in routes:w.writerow([route,*stats[route]["exact"],*stats[route]["qa_nll"],*stats[route]["text_nll"],records[0]["parameters"],stats[route]["train_s"][0],stats[route]["peak"][0]])
    report.write_text(f'''# {EXP}

- **Question:** Did pointer V02's byte-model NLL regression arise because answer loss perturbs the shared LM trunk, and can local gate-only learning preserve both exact copying and language loss?
- **Hypothesis:** Detaching the memory QA gradient from the vocabulary/GRU trunk will retain free-running source-byte copying while reducing ordinary held-out byte NLL regression.
- **Protocol:** five fresh paired seeds `{seeds}`, 90/10 chronological Tiny Shakespeare, 64-hidden-unit byte-GRU, 180 paired iterations per route. Each iteration runs one QA AdamW step and one next-byte AdamW step; gradient norm clip 1.0. `pointer_local` detaches the QA log-probability and gate features from the language-model trunk, so only the copy gate learns from answer hints; next-byte loss still trains the full model. No-memory uses the same parameterized model and receives no hints. Training uses four query forms; evaluation uses two held-out forms for 13 known speaker keys (26 repeated rows). The source memory is training-only.
- **Environment:** `{json.dumps(out['environment'])}`. Memory payload: {out['memory']['payload_bytes']:,} bytes; cold-start: {out['memory']['cold_start_tagged_test_lines']} tagged tail lines across {out['memory']['cold_start_test_speakers']} speaker types.

## Results (mean ± sample SD across seeds)

| Route | Exact free-running answer | Teacher-forced answer NLL | Held-out byte NLL | Training seconds | Generation seconds/query* | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | {stats['no_memory']['exact'][0]*100:.2f} ± {stats['no_memory']['exact'][1]*100:.2f}% | {stats['no_memory']['qa_nll'][0]:.4f} ± {stats['no_memory']['qa_nll'][1]:.4f} | {stats['no_memory']['text_nll'][0]:.4f} ± {stats['no_memory']['text_nll'][1]:.4f} | {stats['no_memory']['train_s'][0]:.2f} ± {stats['no_memory']['train_s'][1]:.2f} | {stats['no_memory']['gen_s'][0]:.4f} ± {stats['no_memory']['gen_s'][1]:.4f} | {stats['no_memory']['peak'][0]:.0f} ± {stats['no_memory']['peak'][1]:.0f} | {records[0]['parameters']:,} |
| Pointer, QA gradient local to gate | {stats['pointer_local']['exact'][0]*100:.2f} ± {stats['pointer_local']['exact'][1]*100:.2f}% | {stats['pointer_local']['qa_nll'][0]:.4f} ± {stats['pointer_local']['qa_nll'][1]:.4f} | {stats['pointer_local']['text_nll'][0]:.4f} ± {stats['pointer_local']['text_nll'][1]:.4f} | {stats['pointer_local']['train_s'][0]:.2f} ± {stats['pointer_local']['train_s'][1]:.2f} | {stats['pointer_local']['gen_s'][0]:.4f} ± {stats['pointer_local']['gen_s'][1]:.4f} | {stats['pointer_local']['peak'][0]:.0f} ± {stats['pointer_local']['peak'][1]:.0f} | {records[0]['parameters']:,} |

Paired exact gain: **{np.mean(paired)*100:+.2f} ± {np.std(paired,ddof=1)*100:.2f} pp**, positive {sum(x>0 for x in paired)}/{len(paired)}. Paired answer-NLL gain: **{np.mean(nll_gain):+.4f} ± {np.std(nll_gain,ddof=1):.4f}** nats/byte (positive is lower pointer loss). Paired held-out text NLL change: **{np.mean(text_delta):+.4f} ± {np.std(text_delta,ddof=1):.4f}** (positive is worse), per-seed values in raw JSON.

*Generation latency is not directly comparable if output lengths differ; no throughput conclusion should be drawn from seconds/query alone.

## Interpretation and limitations

This isolates the update path. Speaker labels are given; no learned text parser or noisy memory retrieval is evaluated. The test includes 13 entities repeated under two query forms. Exact answers demonstrate the pointer interface only. The copy gate can succeed while byte language loss regresses; retain the model only if the gate reduces that regression without losing exact copying. This is not an open-ended LM breakthrough.

## Decision / next

If the local gate preserves ordinary text NLL and exact recall, carry it to a second corpus and then learned document extraction. If not, test task-loss weighting or conditional pointer activation. Keep overall roadmap at 42.0% until a broader language gate is passed.

## Artifacts

- Raw: `results/raw/{rawpath.name}`
- Config/runner: `experiment_configs/m10_document_pointer_local_v03.json`, `scripts/run_m10_document_pointer_local_v03.py`
- Leaderboard: `results/leaderboard/m10_document_pointer_local_v03.csv`
''',encoding="utf-8")
    # Exact answer plot (no aggregate score).
    vals=[stats["no_memory"]["exact"][0]*100,stats["pointer_local"]["exact"][0]*100];labels=["No memory","Local pointer"];colors=["#64748b","#286c88"];parts=['<svg xmlns="http://www.w3.org/2000/svg" width="700" height="290"><rect width="100%" height="100%" fill="white"/><text x="350" y="26" text-anchor="middle" font-family="Arial" font-size="17">Local copy-gate exact answer generation</text>'];basey=220;scale=150
    for t in (0,25,50,75,100):
        y=basey-scale*t/100;parts.append(f'<line x1="90" y1="{y}" x2="630" y2="{y}" stroke="#ddd"/><text x="75" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{t}%</text>')
    for i,(v,l,c) in enumerate(zip(vals,labels,colors)):
        x=205+i*220;y=basey-scale*v/100;parts.append(f'<rect x="{x}" y="{y}" width="90" height="{basey-y}" fill="{c}"/><text x="{x+45}" y="{max(55,y-7)}" text-anchor="middle" font-family="Arial" font-size="12">{v:.1f}%</text><text x="{x+45}" y="{basey+22}" text-anchor="middle" font-family="Arial" font-size="12">{l}</text>')
    parts.append('</svg>');plots=ROOT/"results/plots";plots.mkdir(parents=True,exist_ok=True);(plots/f"{stem}.svg").write_text(''.join(parts),encoding="utf-8")

if __name__=="__main__":main()
