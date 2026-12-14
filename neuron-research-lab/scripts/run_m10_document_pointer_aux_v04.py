"""Joint byte-language and source-pointer objective for document recall."""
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
v1=load("docmem_v1_aux","run_m10_document_speaker_memory_v01.py")
v2=load("pointer_v2_aux","run_m10_document_pointer_generation_v02.py")
EXP="M10-DOCUMENT-POINTER-AUX-V04"

class AuxPointer(v2.PointerByteGRU):
    def forward(self,x,hint=None,return_vocab=False):
        h,_=self.rnn(self.emb(x));vocab_logits=self.head(h)
        if hint is None:return (vocab_logits,vocab_logits) if return_vocab else vocab_logits
        valid=hint>=0;log_vocab=F.log_softmax(vocab_logits,dim=-1);gate=self.copy_gate(h)
        generated=log_vocab+F.logsigmoid(-gate);copy=torch.full_like(generated,float("-inf"))
        copy.scatter_(2,hint.clamp_min(0).unsqueeze(-1),F.logsigmoid(gate))
        mixture=torch.where(valid.unsqueeze(-1),torch.logaddexp(generated,copy),log_vocab)
        return (mixture,vocab_logits) if return_vocab else mixture

def train(route,cfg,seed,train_rows,train_bytes,valid_bytes,eval_rows):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=AuxPointer(cfg["hidden_size"]);params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    rng=torch.Generator().manual_seed(seed+5000);corpus=torch.tensor(list(train_bytes),dtype=torch.long)
    peak=psutil.Process().memory_info().rss;t0=time.perf_counter()
    for step in range(cfg["steps"]):
        ids=torch.randint(0,len(train_rows),(cfg["batch_size"],),generator=rng)
        pointer=route=="pointer_aux";x,y,h,mask,_=v1.pack(train_rows,ids,use_hint=pointer)
        opt.zero_grad(set_to_none=True)
        if pointer:
            mixture,vocab_logits=model(x,h,return_vocab=True)
            yy=y.clone();yy[~mask]=-100
            copy_loss=F.cross_entropy(mixture.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
            vocab_loss=F.cross_entropy(vocab_logits.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
            loss=copy_loss+cfg["vocab_auxiliary_weight"]*vocab_loss
        else:
            logits=model(x);yy=y.clone();yy[~mask]=-100
            loss=F.cross_entropy(logits.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        xb,yb=v1.text_batch(corpus,cfg,rng)
        opt.zero_grad(set_to_none=True);lt=F.cross_entropy(model(xb).reshape(-1,256),yb.reshape(-1))
        lt.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%30==0:peak=max(peak,psutil.Process().memory_info().rss)
    elapsed=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss)
    text_nll,text_acc=v1.eval_text(model,valid_bytes,cfg,seed)
    qa=v2.evaluate_qa(model,eval_rows,cfg,use_pointer=(route=="pointer_aux"))
    gate_mean=None
    if pointer:
        probs=[];model.eval()
        with torch.no_grad():
            for i in range(0,len(eval_rows),cfg["batch_size"]):
                ids=list(range(i,min(i+cfg["batch_size"],len(eval_rows))))
                x,_,_,mask,_=v1.pack(eval_rows,ids,use_hint=True);h,_=model.rnn(model.emb(x));probs.extend(torch.sigmoid(model.copy_gate(h).squeeze(-1))[mask].tolist())
        gate_mean=float(np.mean(probs))
    return {"route":route,"seed":seed,"parameters":params,"training_seconds":elapsed,"peak_rss_bytes":peak,"heldout_byte_nll":text_nll,"heldout_byte_accuracy":text_acc,"mean_copy_gate_on_answer":gate_mean,"qa":qa}

def write_report(out,rawpath):
    records=out["records"];seeds=out["config"]["seeds"];routes=("no_memory","pointer_aux");stats={}
    for route in routes:
        rr=[r for r in records if r["route"]==route];stats[route]={}
        for key,fn in (("exact",lambda r:r["qa"]["exact"]),("qa_nll",lambda r:r["qa"]["answer_nll_nats_per_byte"]),("text_nll",lambda r:r["heldout_byte_nll"]),("train_s",lambda r:r["training_seconds"]),("peak",lambda r:r["peak_rss_bytes"]),("gen_s",lambda r:r["qa"]["generation_seconds_per_query"])):
            a=[fn(r) for r in rr];stats[route][key]=(float(np.mean(a)),float(np.std(a,ddof=1)))
    paired=[next(r["qa"]["exact"] for r in records if r["route"]=="pointer_aux" and r["seed"]==s)-next(r["qa"]["exact"] for r in records if r["route"]=="no_memory" and r["seed"]==s) for s in seeds]
    nll_gain=[next(r["qa"]["answer_nll_nats_per_byte"] for r in records if r["route"]=="no_memory" and r["seed"]==s)-next(r["qa"]["answer_nll_nats_per_byte"] for r in records if r["route"]=="pointer_aux" and r["seed"]==s) for s in seeds]
    text_delta=[next(r["heldout_byte_nll"] for r in records if r["route"]=="pointer_aux" and r["seed"]==s)-next(r["heldout_byte_nll"] for r in records if r["route"]=="no_memory" and r["seed"]==s) for s in seeds]
    stamp=out["timestamp"];stem=f"{EXP}_{stamp}";report=ROOT/"experiments/milestone_08"/f"{stem}.md";leader=ROOT/"results/leaderboard"/"m10_document_pointer_aux_v04.csv";leader.parent.mkdir(parents=True,exist_ok=True)
    with leader.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["route","exact_mean","exact_sd","answer_nll_mean","answer_nll_sd","heldout_byte_nll_mean","heldout_byte_nll_sd","parameters","training_seconds_mean","peak_rss_mean"])
        for route in routes:w.writerow([route,*stats[route]["exact"],*stats[route]["qa_nll"],*stats[route]["text_nll"],records[0]["parameters"],stats[route]["train_s"][0],stats[route]["peak"][0]])
    m=out["memory"]
    report.write_text(f'''# {EXP}

- **Question:** Can auxiliary vocabulary loss repair pointer V02's held-out text-NLL regression while preserving exact source-byte copying?
- **Hypothesis:** Combining pointer-mixture answer loss with raw byte-softmax answer loss trains the copy gate and shared language trunk together; weight 1.0 balances both objectives.
- **Protocol:** five fresh paired seeds `{seeds}`; Tiny Shakespeare chronological 90/10; 64-unit GRU, same 180 QA+text paired iterations, AdamW, gradient clip 1.0. Pointer QA objective is `L_mix + {out['config']['vocab_auxiliary_weight']:.2f} * L_vocab`; both routes then receive the same corpus next-byte update. Four train and two held-out question forms; 13 training-seen speakers / 26 repeated evaluation rows. Training-only memory and deterministic literal-copy reference. Same parameter count across routes.
- **Coverage:** {m['known_test_speakers']} known speaker labels ({m['known_tagged_test_lines']} tagged tail lines); {m['cold_start_test_speakers']} cold-start labels ({m['cold_start_tagged_test_lines']} lines). Payload bytes: {m['payload_bytes']:,}.
- **Environment:** `{json.dumps(out['environment'])}`.

## Results (mean ± sample SD across five seeds)

| Route | Exact free-running answer | Teacher-forced answer NLL | Held-out text NLL | Train seconds | Generation seconds/query* | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | {stats['no_memory']['exact'][0]*100:.2f} ± {stats['no_memory']['exact'][1]*100:.2f}% | {stats['no_memory']['qa_nll'][0]:.4f} ± {stats['no_memory']['qa_nll'][1]:.4f} | {stats['no_memory']['text_nll'][0]:.4f} ± {stats['no_memory']['text_nll'][1]:.4f} | {stats['no_memory']['train_s'][0]:.2f} ± {stats['no_memory']['train_s'][1]:.2f} | {stats['no_memory']['gen_s'][0]:.4f} ± {stats['no_memory']['gen_s'][1]:.4f} | {stats['no_memory']['peak'][0]:.0f} ± {stats['no_memory']['peak'][1]:.0f} | {records[0]['parameters']:,} |
| Pointer + vocab auxiliary | {stats['pointer_aux']['exact'][0]*100:.2f} ± {stats['pointer_aux']['exact'][1]*100:.2f}% | {stats['pointer_aux']['qa_nll'][0]:.4f} ± {stats['pointer_aux']['qa_nll'][1]:.4f} | {stats['pointer_aux']['text_nll'][0]:.4f} ± {stats['pointer_aux']['text_nll'][1]:.4f} | {stats['pointer_aux']['train_s'][0]:.2f} ± {stats['pointer_aux']['train_s'][1]:.2f} | {stats['pointer_aux']['gen_s'][0]:.4f} ± {stats['pointer_aux']['gen_s'][1]:.4f} | {stats['pointer_aux']['peak'][0]:.0f} ± {stats['pointer_aux']['peak'][1]:.0f} | {records[0]['parameters']:,} |

Paired exact gain: **{np.mean(paired)*100:+.2f} ± {np.std(paired,ddof=1)*100:.2f} pp**, positive {sum(x>0 for x in paired)}/{len(paired)}. Paired answer-NLL gain: **{np.mean(nll_gain):+.4f} ± {np.std(nll_gain,ddof=1):.4f} nats/byte** (positive means lower pointer loss). Paired held-out text NLL change: **{np.mean(text_delta):+.4f} ± {np.std(text_delta,ddof=1):.4f}** (positive is worse).

*Seconds/query is affected by no-memory generation reaching the byte cap; do not treat it as matched-throughput evidence.

## Interpretation / decision

This evaluates a source-copying interface with explicit speaker IDs, not learned extraction, open-ended prose, or noisy retrieval. The known-speaker set has 13 unique keys. Keep this objective only if exact generation remains high and held-out byte loss approaches the matched no-memory route. A positive result is a component-level gain, not an LLM breakthrough. Roadmap remains 42.0% complete; 58.0% remains.

## Artifacts

- Raw: `results/raw/{rawpath.name}`
- Runner/config: `scripts/run_m10_document_pointer_aux_v04.py`, `experiment_configs/m10_document_pointer_aux_v04.json`
- Leaderboard: `results/leaderboard/m10_document_pointer_aux_v04.csv`
''',encoding="utf-8")
    vals=[stats["no_memory"]["exact"][0]*100,stats["pointer_aux"]["exact"][0]*100];labels=["No memory","Pointer + vocab"];cols=["#64748b","#286c88"];parts=['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="290"><rect width="100%" height="100%" fill="white"/><text x="360" y="26" text-anchor="middle" font-family="Arial" font-size="17">Pointer with auxiliary vocabulary objective</text>'];by=220;scale=150
    for t in (0,25,50,75,100):
        y=by-scale*t/100;parts.append(f'<line x1="90" y1="{y}" x2="650" y2="{y}" stroke="#ddd"/><text x="75" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{t}%</text>')
    for i,(v,l,c) in enumerate(zip(vals,labels,cols)):
        x=210+i*230;y=by-scale*v/100;parts.append(f'<rect x="{x}" y="{y}" width="90" height="{by-y}" fill="{c}"/><text x="{x+45}" y="{max(55,y-7)}" text-anchor="middle" font-family="Arial" font-size="12">{v:.1f}%</text><text x="{x+45}" y="{by+22}" text-anchor="middle" font-family="Arial" font-size="12">{l}</text>')
    parts.append('</svg>');plot=ROOT/"results/plots";plot.mkdir(parents=True,exist_ok=True);(plot/f"{stem}.svg").write_text(''.join(parts),encoding="utf-8")

def main():
    cfg=json.loads((ROOT/"experiment_configs/m10_document_pointer_aux_v04.json").read_text(encoding="utf-8"));torch.set_num_threads(cfg["cpu_threads"]);torch.set_num_interop_threads(1)
    path,raw,cut,_,_,memory,test_counts,known,cold=v1.read_data();train_rows=v1.make_rows(memory,sorted(memory),v1.TRAIN_Q);eval_rows=v1.make_rows(memory,known,v1.TEST_Q)
    print(json.dumps({"train_QA_rows":len(train_rows),"eval_QA_rows":len(eval_rows),"known_speakers":len(known),"cold_speakers":len(cold)}),flush=True)
    records=[];stamp=datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    for seed in cfg["seeds"]:
        for route in ("no_memory","pointer_aux"):
            rec=train(route,cfg,seed,train_rows,raw[:cut],raw[cut:],eval_rows);records.append(rec);print(json.dumps(rec),flush=True)
    mem={"known_test_speakers":len(known),"cold_start_test_speakers":len(cold),"known_tagged_test_lines":sum(test_counts[s] for s in known),"cold_start_tagged_test_lines":sum(test_counts[s] for s in cold),"payload_bytes":sum(map(len,memory.values()))}
    out={"experiment_id":EXP,"timestamp":stamp,"config":cfg,"dataset":{"path":str(path.relative_to(ROOT)),"bytes":len(raw),"train_bytes":cut,"test_bytes":len(raw)-cut,"split":"chronological 90/10"},"memory":mem,"qa_rows":len(eval_rows),"environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),"cpu":platform.processor(),"threads":torch.get_num_threads(),"device":"CPU"},"records":records}
    rawdir=ROOT/"results/raw";rawdir.mkdir(parents=True,exist_ok=True);rp=rawdir/f"{EXP}_{stamp}.json";rp.write_text(json.dumps(out,indent=2),encoding="utf-8");print("RAW_RESULT="+str(rp),flush=True);write_report(out,rp)

if __name__=="__main__":main()
