"""Trainable byte pointer-generator for source-grounded utterance recall.

Uses V01R1's corrected source split and speaker-tag parsing. The copy branch
forms a normalized mixture between next-byte softmax and the retrieved memory
byte; a hidden-state gate controls the mixture at each output position.
"""
from __future__ import annotations

import csv, importlib.util, json, math, platform, random, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location("docmem_base",ROOT/"scripts/run_m10_document_speaker_memory_v01.py")
base=importlib.util.module_from_spec(spec);sys.modules["docmem_base"]=base;spec.loader.exec_module(base)
EXP="M10-DOCUMENT-POINTER-GENERATION-V02"


class PointerByteGRU(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.emb=nn.Embedding(257,hidden,padding_idx=0)
        self.rnn=nn.GRU(hidden,hidden,batch_first=True)
        self.head=nn.Linear(hidden,256)
        self.copy_gate=nn.Linear(hidden,1)

    def forward(self,x,hint=None):
        h,_=self.rnn(self.emb(x)); logits=self.head(h)
        if hint is None:return logits
        valid=hint>=0
        log_vocab=F.log_softmax(logits,dim=-1)
        gate=self.copy_gate(h)
        log_copy=F.logsigmoid(gate)
        log_generate=F.logsigmoid(-gate)
        generated=log_vocab+log_generate
        copy=torch.full_like(generated,float("-inf"))
        copy.scatter_(2,hint.clamp_min(0).unsqueeze(-1),log_copy)
        mixture=torch.logaddexp(generated,copy)
        return torch.where(valid.unsqueeze(-1),mixture,log_vocab)


def generate(model,prompt,payload,max_bytes,use_pointer):
    x=torch.tensor([list(prompt)],dtype=torch.long)+1
    out=bytearray();started=time.perf_counter()
    with torch.no_grad():
        for pos in range(max_bytes):
            cropped=x[:,-128:]
            hint=None
            if use_pointer and pos<len(payload):
                hint=torch.full_like(cropped,-1)
                hint[0,-1]=payload[pos]
            logits=model(cropped,hint)[:,-1,:]
            token=int(logits.argmax(-1).item());out.append(token)
            if token==10:break
            x=torch.cat((x,torch.tensor([[token+1]],dtype=torch.long)),dim=1)
    return bytes(out),time.perf_counter()-started


def evaluate_qa(model,rows,cfg,use_pointer):
    model.eval();exact=[];nll=[];samples=[];durations=[]
    for row in rows:
        x,y,h,mask,_=base.pack([row],[0],use_hint=use_pointer)
        with torch.no_grad():
            logits=model(x,h)
            loss=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1),ignore_index=-100,reduction="none").reshape_as(y)
            nll.append(float(loss[mask].mean().item()))
        pred,sec=generate(model,row["prompt"],row["hint"],cfg["generation_max_bytes"],use_pointer)
        durations.append(sec);exact.append(float(pred==row["target"]))
        if len(samples)<8:samples.append({"speaker":row["speaker"],"template":row["template"],"target":row["target"].decode("utf-8","replace"),"generated":pred.decode("utf-8","replace")})
    return {"exact":float(np.mean(exact)),"n":len(rows),"answer_nll_nats_per_byte":float(np.mean(nll)),"generation_seconds_total":float(sum(durations)),"generation_seconds_per_query":float(np.mean(durations)),"samples":samples}


def train(route,cfg,seed,train_rows,train_bytes,valid_bytes,eval_rows):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=PointerByteGRU(cfg["hidden_size"]);params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    rng=torch.Generator().manual_seed(seed+5000);corpus=torch.tensor(list(train_bytes),dtype=torch.long)
    peak=psutil.Process().memory_info().rss;t0=time.perf_counter()
    for step in range(cfg["steps"]):
        ids=torch.randint(0,len(train_rows),(cfg["batch_size"],),generator=rng)
        x,y,h,mask,_=base.pack(train_rows,ids,use_hint=(route=="learned_pointer"))
        opt.zero_grad(set_to_none=True);logits=model(x,h);yy=y.clone();yy[~mask]=-100
        loss=F.cross_entropy(logits.reshape(-1,256),yy.reshape(-1),ignore_index=-100)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        xb,yb=base.text_batch(corpus,cfg,rng)
        opt.zero_grad(set_to_none=True);text_loss=F.cross_entropy(model(xb).reshape(-1,256),yb.reshape(-1))
        text_loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step%30==0:peak=max(peak,psutil.Process().memory_info().rss)
    train_seconds=time.perf_counter()-t0;peak=max(peak,psutil.Process().memory_info().rss)
    text_nll,text_acc=base.eval_text(model,valid_bytes,cfg,seed)
    qa=evaluate_qa(model,eval_rows,cfg,use_pointer=(route=="learned_pointer"))
    with torch.no_grad():gate_mean=float(torch.sigmoid(model.copy_gate.weight.new_tensor(0.)+model.copy_gate.bias).mean()) if model.copy_gate.bias is not None else None
    # Report the learned gate on teacher-forced QA positions, where a retrieval byte exists.
    if route=="learned_pointer":
        values=[]
        model.eval()
        with torch.no_grad():
            for i in range(0,len(eval_rows),cfg["batch_size"]):
                ids=list(range(i,min(i+cfg["batch_size"],len(eval_rows))))
                x,_,_,mask,chosen=base.pack(eval_rows,ids,use_hint=True)
                h,_=model.rnn(model.emb(x));g=torch.sigmoid(model.copy_gate(h).squeeze(-1));values.extend(g[mask].tolist())
        gate_mean=float(np.mean(values)) if values else None
    return {"route":route,"seed":seed,"parameters":params,"training_seconds":train_seconds,"peak_rss_bytes":peak,"heldout_byte_nll":text_nll,"heldout_byte_accuracy":text_acc,"mean_copy_gate_on_answer":gate_mean if route=="learned_pointer" else None,"qa":qa}


def summarize(records,cfg,mem,stamp,rawpath,out):
    routes=("no_memory","learned_pointer")
    stats={}
    for route in routes:
        rr=[r for r in records if r["route"]==route]
        stats[route]={}
        for key,fn in (("exact",lambda r:r["qa"]["exact"]),("qa_nll",lambda r:r["qa"]["answer_nll_nats_per_byte"]),("text_nll",lambda r:r["heldout_byte_nll"]),("train_s",lambda r:r["training_seconds"]),("peak",lambda r:r["peak_rss_bytes"]),("gen_s",lambda r:r["qa"]["generation_seconds_per_query"])):
            values=[fn(r) for r in rr];stats[route][key]=(float(np.mean(values)),float(np.std(values,ddof=1)))
    seeds=cfg["seeds"]
    paired=[next(r["qa"]["exact"] for r in records if r["route"]=="learned_pointer" and r["seed"]==s)-next(r["qa"]["exact"] for r in records if r["route"]=="no_memory" and r["seed"]==s) for s in seeds]
    nll_gain=[next(r["qa"]["answer_nll_nats_per_byte"] for r in records if r["route"]=="no_memory" and r["seed"]==s)-next(r["qa"]["answer_nll_nats_per_byte"] for r in records if r["route"]=="learned_pointer" and r["seed"]==s) for s in seeds]
    text_delta=[next(r["heldout_byte_nll"] for r in records if r["route"]=="learned_pointer" and r["seed"]==s)-next(r["heldout_byte_nll"] for r in records if r["route"]=="no_memory" and r["seed"]==s) for s in seeds]
    report=ROOT/"experiments/milestone_08"/f"{EXP}_{stamp}.md";memstats=out["memory"]
    leaderboard=ROOT/"results/leaderboard"/"m10_document_pointer_generation_v02.csv";leaderboard.parent.mkdir(parents=True,exist_ok=True)
    with leaderboard.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["route","exact_mean","exact_sd","answer_nll_mean","answer_nll_sd","heldout_byte_nll_mean","heldout_byte_nll_sd","parameters","training_seconds_mean","generation_seconds_per_query_mean","peak_rss_bytes_mean","notes"])
        for route in routes:w.writerow([route,*stats[route]["exact"],*stats[route]["qa_nll"],*stats[route]["text_nll"],records[0]["parameters"],stats[route]["train_s"][0],stats[route]["gen_s"][0],stats[route]["peak"][0],"five paired seeds; copy source is training-only payload"])
        w.writerow(["literal_copy_ceiling",1.0,0.0,"","","","",0,"","","","deterministic copy upper bound; not a trained LM"])
    report.write_text(f'''# {EXP}

- **Question:** Does a trainable copy/generate mixture convert training-document memory bytes into exact free-running answers, improving on the V01R1 additive hint?
- **Hypothesis:** A normalized mixture with a per-position gate can assign high probability to the retrieved byte while retaining a learned vocabulary distribution when memory is absent.
- **Protocol:** five fresh paired seeds `{seeds}`; same 64-unit recurrent backbone and 180 paired iterations (one AdamW QA update plus one Tiny Shakespeare next-byte update per iteration, gradient clip 1.0). No-memory and pointer routes use the same expanded model parameterization. The pointer emits `log((1-p_copy)*p_vocab + p_copy*one_hot(memory_byte))`; `p_copy` is a sigmoid of the GRU output state and is trained by next-byte cross-entropy. Training-only speaker memory, chronological 90/10 split, four training question forms, two unseen test forms. Literal copy is a deterministic upper bound.
- **Coverage:** `{memstats['known_test_speakers']}` known speaker labels / `{memstats['known_tagged_test_lines']}` tagged tail lines, plus `{memstats['cold_start_test_speakers']}` cold-start labels / `{memstats['cold_start_tagged_test_lines']}` lines. Exact QA uses `{out['qa_rows']}` repeated known-speaker prompt rows; cold-start roles have no retrieved payload.
- **Environment:** `{json.dumps(out['environment'])}`.

## Results (mean ± sample SD across seeds)

| Route | Exact free-running answer | Teacher-forced answer NLL | Held-out text NLL | Train s/seed | Generation s/query | Peak RSS | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | {stats['no_memory']['exact'][0]*100:.2f} ± {stats['no_memory']['exact'][1]*100:.2f}% | {stats['no_memory']['qa_nll'][0]:.4f} ± {stats['no_memory']['qa_nll'][1]:.4f} | {stats['no_memory']['text_nll'][0]:.4f} ± {stats['no_memory']['text_nll'][1]:.4f} | {stats['no_memory']['train_s'][0]:.2f} ± {stats['no_memory']['train_s'][1]:.2f} | {stats['no_memory']['gen_s'][0]:.6f} ± {stats['no_memory']['gen_s'][1]:.6f} | {stats['no_memory']['peak'][0]:.0f} ± {stats['no_memory']['peak'][1]:.0f} | {records[0]['parameters']:,} |
| Learned pointer | {stats['learned_pointer']['exact'][0]*100:.2f} ± {stats['learned_pointer']['exact'][1]*100:.2f}% | {stats['learned_pointer']['qa_nll'][0]:.4f} ± {stats['learned_pointer']['qa_nll'][1]:.4f} | {stats['learned_pointer']['text_nll'][0]:.4f} ± {stats['learned_pointer']['text_nll'][1]:.4f} | {stats['learned_pointer']['train_s'][0]:.2f} ± {stats['learned_pointer']['train_s'][1]:.2f} | {stats['learned_pointer']['gen_s'][0]:.6f} ± {stats['learned_pointer']['gen_s'][1]:.6f} | {stats['learned_pointer']['peak'][0]:.0f} ± {stats['learned_pointer']['peak'][1]:.0f} | {records[0]['parameters']:,} |
| Literal copy | 100.00% | uncalibrated | not a language model | n/a | n/a | payload {memstats['payload_bytes']:,} bytes | 0 |

Paired exact gain, pointer minus no memory: **{np.mean(paired)*100:+.2f} ± {np.std(paired,ddof=1)*100:.2f} pp**, positive {sum(x>0 for x in paired)}/{len(paired)} seeds. Paired answer-NLL gain: **{np.mean(nll_gain):+.4f} ± {np.std(nll_gain,ddof=1):.4f} nats/byte** (positive is lower pointer loss). Paired ordinary-text NLL change: **{np.mean(text_delta):+.4f} ± {np.std(text_delta,ddof=1):.4f}** (positive is worse). Per-seed values are in raw JSON.

![Pointer generation outcomes](../../results/plots/{EXP}_{stamp}.svg)

## Interpretation and limits

Speaker IDs are explicit corpus metadata, and each entity's stored answer is its last training-source line; no learned document parser is tested. The 26 query rows repeat only 13 identities. Copy inputs are correct by construction, so this experiment tests the decoder/memory interface rather than retrieval robustness. Exact copying alone is not a language-model breakthrough; free-running exact answer, held-out prose loss, and compute must be interpreted separately. Results are screen evidence, not broad-model superiority.

## Decision / next

Retain the pointer only if it improves exact free-running generation over no memory consistently while avoiding harm to ordinary text loss and meeting the predeclared gate. If it succeeds, replicate on fresh seeds and a second source before attempting open-prose document extraction. Roadmap remains 41.5% complete; 58.5% remains.

## Artifacts

- Raw: `results/raw/{rawpath.name}`
- Config: `experiment_configs/m10_document_pointer_generation_v02.json`
- Runner: `scripts/run_m10_document_pointer_generation_v02.py`
- Leaderboard: `results/leaderboard/m10_document_pointer_generation_v02.csv`
''',encoding="utf-8")
    # Separate exact-output and text-NLL panels; no aggregate score.
    labels=["No memory","Learned pointer","Literal copy"]
    vals=[stats["no_memory"]["exact"][0]*100,stats["learned_pointer"]["exact"][0]*100,100]
    colors=["#64748b","#286c88","#0f766e"];parts=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="300"><rect width="100%" height="100%" fill="white"/><text x="420" y="28" text-anchor="middle" font-family="Arial" font-size="18">Exact source-utterance generation</text>']
    basey=230;scale=170
    for tick in (0,25,50,75,100):
        y=basey-scale*tick/100;parts.append(f'<line x1="90" y1="{y}" x2="760" y2="{y}" stroke="#ddd"/><text x="75" y="{y+4}" text-anchor="end" font-family="Arial" font-size="11">{tick}%</text>')
    for i,(label,val,col) in enumerate(zip(labels,vals,colors)):
        x=170+i*200;y=basey-scale*val/100
        parts.append(f'<rect x="{x}" y="{y}" width="80" height="{basey-y}" fill="{col}"/><text x="{x+40}" y="{max(48,y-6)}" text-anchor="middle" font-family="Arial" font-size="12">{val:.1f}%</text><text x="{x+40}" y="{basey+24}" text-anchor="middle" font-family="Arial" font-size="12">{label}</text>')
    parts.append('</svg>');plot=ROOT/"results/plots"/f"{EXP}_{stamp}.svg";plot.parent.mkdir(parents=True,exist_ok=True);plot.write_text(''.join(parts),encoding="utf-8")


def main():
    cfg=json.loads((ROOT/"experiment_configs/m10_document_pointer_generation_v02.json").read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["cpu_threads"]);torch.set_num_interop_threads(1)
    path,raw,cut,train_text,test_text,memory,test_counts,known,cold=base.read_data()
    train_rows=base.make_rows(memory,sorted(memory),base.TRAIN_Q)
    eval_rows=base.make_rows(memory,known,base.TEST_Q)
    print(json.dumps({"training_speakers":len(memory),"train_QA_rows":len(train_rows),"known_test_speakers":len(known),"eval_rows":len(eval_rows),"cold_speakers":len(cold)}),flush=True)
    records=[];stamp=datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    for seed in cfg["seeds"]:
        for route in ("no_memory","learned_pointer"):
            rec=train(route,cfg,seed,train_rows,raw[:cut],raw[cut:],eval_rows)
            records.append(rec);print(json.dumps(rec),flush=True)
    mem={"training_speakers":len(memory),"test_speaker_types":len(test_counts),"known_test_speakers":len(known),"cold_start_test_speakers":len(cold),"known_tagged_test_lines":sum(test_counts[s] for s in known),"cold_start_tagged_test_lines":sum(test_counts[s] for s in cold),"payload_bytes":sum(map(len,memory.values()))}
    out={"experiment_id":EXP,"timestamp":stamp,"config":cfg,"dataset":{"path":str(path.relative_to(ROOT)),"bytes":len(raw),"train_bytes":cut,"test_bytes":len(raw)-cut,"split":"chronological 90/10"},"memory":mem,"qa_rows":len(eval_rows),"environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),"cpu":platform.processor(),"threads":torch.get_num_threads(),"device":"CPU"},"records":records,"literal_copy_ceiling":{"exact":1.0,"n":len(eval_rows),"description":"training-source payload copy, deterministic upper bound"}}
    rawdir=ROOT/"results/raw";rawdir.mkdir(parents=True,exist_ok=True);rawpath=rawdir/f"{EXP}_{stamp}.json";rawpath.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print("RAW_RESULT="+str(rawpath),flush=True);summarize(records,cfg,mem,stamp,rawpath,out)


if __name__=="__main__":main()
