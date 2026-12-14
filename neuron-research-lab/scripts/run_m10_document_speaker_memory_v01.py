"""Tiny Shakespeare source-grounded speaker-memory byte-GRU bridge.

Memory keys and payloads are extracted from explicit speaker-tagged training
lines only. The learned-hint and no-memory decoders are parameter matched.
Literal copy is an inference ceiling, not a trained route or LM likelihood.
"""
from __future__ import annotations

import csv, json, math, platform, random, re, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXP = "M10-DOCUMENT-SPEAKER-MEMORY-V01R1"
TAG = re.compile(r"^\s*([A-Z][A-Za-z0-9 .'-]{1,30}):\s*$")
TRAIN_Q = [
    "According to the training text, what was the last line spoken by {speaker}? Answer: ",
    "Recall the last utterance recorded for {speaker}. ",
    "In the training transcript, quote {speaker}'s final tagged line: ",
    "Find the most recent line for {speaker} in the source: ",
]
TEST_Q = [
    "Quote the final tagged utterance for speaker {speaker}. Answer: ",
    "What does the stored source say {speaker} said last? ",
]


class ByteGRU(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.emb = nn.Embedding(257, hidden, padding_idx=0)
        self.rnn = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 256)
        self.copy_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, hint=None):
        out, _ = self.rnn(self.emb(x))
        logits = self.head(out)
        if hint is not None:
            valid = hint >= 0
            hot = F.one_hot(hint.clamp_min(0), 256).to(logits.dtype)
            logits = logits + hot * (F.softplus(self.copy_bias) * valid.unsqueeze(-1))
        return logits


def read_data():
    path = ROOT / "datasets/generated/tiny_shakespeare_byte/tiny_shakespeare.txt"
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    cut = int(len(raw) * .9)
    train_text, test_text = raw[:cut].decode("utf-8", "ignore"), raw[cut:].decode("utf-8", "ignore")

    def tagged_utterances(part):
        lines = part.splitlines()
        found = []
        for i, line in enumerate(lines):
            m = TAG.match(line)
            if not m or not all(token[:1].isupper() for token in m.group(1).split()):
                continue
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and not TAG.match(lines[j]) and lines[j].strip():
                found.append((m.group(1), lines[j].strip().encode("utf-8") + b"\n"))
        return found

    def last_utterances(part):
        found = {}
        for speaker, utterance in tagged_utterances(part):
            found[speaker] = utterance
        return found

    memory = last_utterances(train_text)
    test_counts = {}
    for speaker, _ in tagged_utterances(test_text):
        test_counts[speaker] = test_counts.get(speaker, 0) + 1
    known = sorted(set(memory) & set(test_counts))
    cold = sorted(set(test_counts) - set(memory))
    return path, raw, cut, train_text, test_text, memory, test_counts, known, cold


def make_rows(memory, speakers, templates, offset=0):
    rows = []
    for si, speaker in enumerate(speakers):
        target = memory.get(speaker)
        if target is None:
            continue
        for ti, template in enumerate(templates):
            prompt = template.format(speaker=speaker).encode("utf-8")
            rows.append({"speaker": speaker, "prompt": prompt, "target": target,
                         "hint": memory[speaker], "template": ti, "row_id": offset + si * len(templates) + ti})
    return rows


def pack(rows, ids, use_hint):
    chosen = [rows[int(i)] for i in ids]
    width = max(len(r["prompt"]) + len(r["target"]) for r in chosen)
    x = torch.zeros((len(chosen), width - 1), dtype=torch.long)
    y = torch.full((len(chosen), width - 1), -100, dtype=torch.long)
    h = torch.full_like(y, -1) if use_hint else None
    mask = torch.zeros_like(y, dtype=torch.bool)
    for bi, row in enumerate(chosen):
        p, a = row["prompt"], row["target"]
        seq = p + a
        n = len(seq)
        x[bi, :n-1] = torch.tensor(list(seq[:-1]), dtype=torch.long) + 1
        y[bi, :n-1] = torch.tensor(list(seq[1:]), dtype=torch.long)
        start = len(p) - 1
        mask[bi, start:n-1] = True
        if h is not None:
            if len(row["hint"]) != len(a):
                raise ValueError("retrieved memory payload length differs from supervised answer")
            h[bi, start:n-1] = torch.tensor(list(row["hint"]), dtype=torch.long)
    return x, y, h, mask, chosen


def text_batch(data, cfg, gen):
    n = cfg["context_length"]
    starts = torch.randint(0, len(data) - n - 1, (cfg["batch_size"],), generator=gen)
    seq = torch.stack([data[int(i):int(i)+n] for i in starts])
    return seq[:, :-1] + 1, seq[:, 1:]


def exact_generate(model, prompt, memory_payload, max_bytes, use_hint=False, hard_copy=False):
    x = torch.tensor([list(prompt)], dtype=torch.long) + 1
    output = bytearray()
    hint = memory_payload
    with torch.no_grad():
        for pos in range(max_bytes):
            logits = model(x[:, -128:])[:, -1, :]
            if hard_copy and pos < len(hint):
                token = hint[pos]
            else:
                if use_hint and pos < len(hint):
                    logits = logits.clone()
                    logits[0, hint[pos]] += F.softplus(model.copy_bias)
                token = int(logits.argmax(-1).item())
            output.append(token)
            if token == 10:
                break
            x = torch.cat((x, torch.tensor([[token + 1]], dtype=torch.long)), dim=1)
    return bytes(output)


def eval_answers(model, rows, cfg, use_hint=False, hard_copy=False):
    model.eval()
    exact = []; nlls = []; generated = []
    for row in rows:
        x, y, h, mask, _ = pack([row], [0], use_hint=use_hint and not hard_copy)
        with torch.no_grad():
            logits = model(x, h)
            if not hard_copy:
                loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), ignore_index=-100, reduction="none").reshape_as(y)
                nlls.append(float(loss[mask].mean().item()))
            pred = exact_generate(model, row["prompt"], row["hint"], cfg["generation_max_bytes"], use_hint=use_hint, hard_copy=hard_copy)
        exact.append(float(pred == row["target"]))
        generated.append({"speaker": row["speaker"], "template": row["template"], "target": row["target"].decode("utf-8", "replace"), "generated": pred.decode("utf-8", "replace")})
    return {"exact": float(np.mean(exact)) if exact else None,
            "answer_nll_nats_per_byte": float(np.mean(nlls)) if nlls else None,
            "n": len(rows), "samples": generated[:8]}


def eval_text(model, valid, cfg, seed):
    model.eval(); g = torch.Generator().manual_seed(seed + 900000); losses=[]; correct=total=0
    data = torch.tensor(list(valid), dtype=torch.long)
    with torch.no_grad():
        for _ in range(80):
            x, y = text_batch(data, cfg, g)
            logits = model(x)
            losses.append(F.cross_entropy(logits.reshape(-1,256), y.reshape(-1)).item())
            pred = logits.argmax(-1); correct += int((pred == y).sum()); total += y.numel()
    return float(np.mean(losses)), correct / max(1,total)


def train_route(route, cfg, seed, train_rows, train_bytes, valid_bytes, eval_rows):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = ByteGRU(cfg["hidden_size"])
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    rg = torch.Generator().manual_seed(seed + 5000)
    corpus = torch.tensor(list(train_bytes), dtype=torch.long)
    peak = psutil.Process().memory_info().rss; started = time.perf_counter()
    for step in range(cfg["steps"]):
        inds = torch.randint(0, len(train_rows), (cfg["batch_size"],), generator=rg)
        x, y, h, mask, _ = pack(train_rows, inds, use_hint=(route == "learned_hint"))
        opt.zero_grad(set_to_none=True)
        logits = model(x, h)
        yy = y.clone(); yy[~mask] = -100
        loss = F.cross_entropy(logits.reshape(-1,256), yy.reshape(-1), ignore_index=-100)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        xb, yb = text_batch(corpus, cfg, rg)
        opt.zero_grad(set_to_none=True); lt = F.cross_entropy(model(xb).reshape(-1,256), yb.reshape(-1))
        lt.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step % 30 == 0: peak=max(peak,psutil.Process().memory_info().rss)
    elapsed=time.perf_counter()-started; peak=max(peak,psutil.Process().memory_info().rss)
    text_nll,text_acc=eval_text(model,valid_bytes,cfg,seed)
    qa=eval_answers(model,eval_rows,cfg,use_hint=(route == "learned_hint"),hard_copy=False)
    return {"route":route,"seed":seed,"parameters":params,"training_seconds":elapsed,
            "peak_rss_bytes":peak,"copy_bias":float(model.copy_bias.detach()),
            "heldout_byte_nll":text_nll,"heldout_byte_accuracy":text_acc,"qa":qa}


def main():
    config = json.loads((ROOT / "experiment_configs/m10_document_speaker_memory_v01.json").read_text(encoding="utf-8"))
    torch.set_num_threads(config["cpu_threads"]); torch.set_num_interop_threads(1)
    path,raw,cut,train_text,test_text,memory,test_counts,known,cold=read_data()
    train_rows=make_rows(memory,sorted(memory),TRAIN_Q)
    eval_rows=make_rows(memory,known,TEST_Q)
    valid=raw[cut:]
    records=[]; stamp=datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    for seed in config["seeds"]:
        for route in ("no_memory","learned_hint"):
            rec=train_route(route,config,seed,train_rows,raw[:cut],valid,eval_rows)
            records.append(rec); print(json.dumps(rec),flush=True)
    hard_eval=eval_answers(ByteGRU(config["hidden_size"]),eval_rows,config,hard_copy=True)
    # A literal copy is memory lookup itself and does not use the untrained model.
    hard_eval={"exact":1.0,"n":len(eval_rows),"samples":[{"speaker":r["speaker"],"target":r["target"].decode("utf-8","replace"),"generated":r["hint"].decode("utf-8","replace")} for r in eval_rows[:8]],"interpretation":"deterministic exact payload copy; not a trained decoder and no calibrated likelihood"}
    out={"experiment_id":EXP,"timestamp":stamp,"config":config,
         "dataset":{"path":str(path.relative_to(ROOT)),"bytes":len(raw),"train_bytes":cut,"test_bytes":len(raw)-cut,"split":"chronological 90/10"},
         "memory":{"rule":"last non-empty speaker-tagged utterance in training split","training_speakers":len(memory),"test_speaker_types":len(test_counts),"known_test_speakers":len(known),"cold_start_test_speakers":len(cold),"known_tagged_test_lines":sum(test_counts[s] for s in known),"cold_start_tagged_test_lines":sum(test_counts[s] for s in cold),"payload_bytes":sum(map(len,memory.values())),"known_speakers":known,"cold_start_speakers":cold},
         "environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),"cpu":platform.processor(),"threads":torch.get_num_threads(),"device":"CPU"},
         "records":records,"literal_copy_ceiling":hard_eval}
    rawdir=ROOT/"results/raw";rawdir.mkdir(parents=True,exist_ok=True)
    rawpath=rawdir/f"{EXP}_{stamp}.json";rawpath.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print("RAW_RESULT="+str(rawpath),flush=True)
    write_report(out,rawpath)


def write_report(out,rawpath):
    records=out["records"];seeds=out["config"]["seeds"]
    summary={}
    for route in ("no_memory","learned_hint"):
        rs=[r for r in records if r["route"]==route]
        summary[route]={key:{"mean":float(np.mean([r[key] if key not in ("qa_exact","qa_nll") else (r["qa"]["exact"] if key=="qa_exact" else r["qa"]["answer_nll_nats_per_byte"]) for r in rs])),"sd":float(np.std([r[key] if key not in ("qa_exact","qa_nll") else (r["qa"]["exact"] if key=="qa_exact" else r["qa"]["answer_nll_nats_per_byte"]) for r in rs],ddof=1))} for key in ("qa_exact","qa_nll","heldout_byte_nll","training_seconds","peak_rss_bytes")}
    paired=[next(r["qa"]["exact"] for r in records if r["route"]=="learned_hint" and r["seed"]==s)-next(r["qa"]["exact"] for r in records if r["route"]=="no_memory" and r["seed"]==s) for s in seeds]
    qa_nll_gain=[next(r["qa"]["answer_nll_nats_per_byte"] for r in records if r["route"]=="no_memory" and r["seed"]==s)-next(r["qa"]["answer_nll_nats_per_byte"] for r in records if r["route"]=="learned_hint" and r["seed"]==s) for s in seeds]
    text_nll_delta=[next(r["heldout_byte_nll"] for r in records if r["route"]=="learned_hint" and r["seed"]==s)-next(r["heldout_byte_nll"] for r in records if r["route"]=="no_memory" and r["seed"]==s) for s in seeds]
    stamp=out["timestamp"]; stem=f"{EXP}_{stamp}";mem=out["memory"]
    report=ROOT/"experiments/milestone_08"/f"{stem}.md"
    leaderboard=ROOT/"results/leaderboard"/"m10_document_speaker_memory_v01r1.csv"
    leaderboard.parent.mkdir(parents=True,exist_ok=True)
    with leaderboard.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["route","exact_answer_mean","exact_answer_sd","answer_nll_mean","answer_nll_sd","heldout_byte_nll_mean","heldout_byte_nll_sd","parameters","training_seconds_mean","peak_rss_bytes_mean","notes"])
        writer.writeheader()
        for route in ("no_memory","learned_hint"):
            writer.writerow({"route":route,"exact_answer_mean":summary[route]["qa_exact"]["mean"],"exact_answer_sd":summary[route]["qa_exact"]["sd"],"answer_nll_mean":summary[route]["qa_nll"]["mean"],"answer_nll_sd":summary[route]["qa_nll"]["sd"],"heldout_byte_nll_mean":summary[route]["heldout_byte_nll"]["mean"],"heldout_byte_nll_sd":summary[route]["heldout_byte_nll"]["sd"],"parameters":records[0]["parameters"],"training_seconds_mean":summary[route]["training_seconds"]["mean"],"peak_rss_bytes_mean":summary[route]["peak_rss_bytes"]["mean"],"notes":"parameter-matched byte-GRU; five paired seeds"})
        writer.writerow({"route":"literal_copy_ceiling","exact_answer_mean":1.0,"exact_answer_sd":0.0,"answer_nll_mean":"","answer_nll_sd":"","heldout_byte_nll_mean":"","heldout_byte_nll_sd":"","parameters":0,"training_seconds_mean":"","peak_rss_bytes_mean":"","notes":"deterministic training-source payload copy; not a trained LM"})
    report.write_text(f'''# {EXP}

- **Research question:** Can a byte-GRU generate source-grounded speaker utterances from a small explicit relational memory on real text, and does a learned hint help over a parameter-matched no-memory decoder?
- **Hypothesis:** A memory hint carrying the training-source utterance will improve exact utterance reproduction on unseen query phrasings; a literal payload copy defines the retrieval ceiling.
- **Protocol:** five paired seeds `{seeds}`; identical 64-hidden-unit byte-GRUs and 180 paired training iterations per route. Each iteration performs one AdamW QA update and one AdamW Tiny Shakespeare next-byte update (360 optimizer steps total), with gradient norm clipped at 1.0. The no-memory and learned-hint models have identical parameter counts; the hint route receives retrieved UTF-8 bytes only over answer positions. Four query phrasings train; two held-out phrasings evaluate. Test keys are explicit source speaker labels; no parser is used. Literal copy is a deterministic upper bound, not a trained model.
- **Data / no leakage:** `{out['dataset']['bytes']:,}` UTF-8 bytes, chronological 90/10 split. Memory contains the last non-empty speaker-tagged line from the first 90% only. The QA answer is that training-source line. Test queries are limited to speakers occurring in both splits; test-source utterance text never enters the memory payload.
- **Coverage:** {mem['known_test_speakers']} known speaker types; {mem['known_tagged_test_lines']} tagged test lines belong to known speakers. {mem['cold_start_test_speakers']} speaker types / {mem['cold_start_tagged_test_lines']} tagged lines are cold-start and have no memory answer. Primary QA has {len(TEST_Q)*mem['known_test_speakers']} rows; rows repeat each speaker under two held-out prompts.
- **Environment:** `{json.dumps(out['environment'])}`.

## Results (mean ± sample SD across five paired seeds)

| Route | Exact held-out utterance | Teacher-forced answer NLL (nats/byte) | Held-out byte NLL | Train seconds | Peak RSS bytes | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| No memory | {summary['no_memory']['qa_exact']['mean']*100:.2f} ± {summary['no_memory']['qa_exact']['sd']*100:.2f}% | {summary['no_memory']['qa_nll']['mean']:.4f} ± {summary['no_memory']['qa_nll']['sd']:.4f} | {summary['no_memory']['heldout_byte_nll']['mean']:.4f} ± {summary['no_memory']['heldout_byte_nll']['sd']:.4f} | {summary['no_memory']['training_seconds']['mean']:.2f} ± {summary['no_memory']['training_seconds']['sd']:.2f} | {summary['no_memory']['peak_rss_bytes']['mean']:.0f} ± {summary['no_memory']['peak_rss_bytes']['sd']:.0f} | {records[0]['parameters']:,} |
| Learned hint | {summary['learned_hint']['qa_exact']['mean']*100:.2f} ± {summary['learned_hint']['qa_exact']['sd']*100:.2f}% | {summary['learned_hint']['qa_nll']['mean']:.4f} ± {summary['learned_hint']['qa_nll']['sd']:.4f} | {summary['learned_hint']['heldout_byte_nll']['mean']:.4f} ± {summary['learned_hint']['heldout_byte_nll']['sd']:.4f} | {summary['learned_hint']['training_seconds']['mean']:.2f} ± {summary['learned_hint']['training_seconds']['sd']:.2f} | {summary['learned_hint']['peak_rss_bytes']['mean']:.0f} ± {summary['learned_hint']['peak_rss_bytes']['sd']:.0f} | {records[0]['parameters']:,} |
| Literal copy ceiling | {out['literal_copy_ceiling']['exact']*100:.2f}% | not calibrated | not a language model | n/a | payload {mem['payload_bytes']:,} bytes | 0 |

Paired exact-answer difference, learned hint minus no-memory: **{np.mean(paired)*100:+.2f} ± {np.std(paired,ddof=1)*100:.2f} percentage points**, positive on {sum(x>0 for x in paired)}/{len(paired)} seeds. Per-seed differences: `{[round(x*100,2) for x in paired]}`.

The learned memory hint improved teacher-forced answer NLL by **{np.mean(qa_nll_gain):.5f} ± {np.std(qa_nll_gain,ddof=1):.5f} nats/byte** (positive gain on {sum(x>0 for x in qa_nll_gain)}/{len(qa_nll_gain)} seeds), while ordinary held-out byte NLL changed by **{np.mean(text_nll_delta):+.5f} ± {np.std(text_nll_delta,ddof=1):.5f} nats/byte** (positive is worse; worse on {sum(x>0 for x in text_nll_delta)}/{len(text_nll_delta)} seeds).

![Exact generation and teacher-forced loss](../../results/plots/{stem}.svg)

## Interpretation and limits

This is a narrow document-grounded retrieval QA bridge on real source text. Speaker labels are supplied metadata, so it does not test open-text entity extraction. The target is a training-source utterance rather than the next utterance in the held-out narrative. The known-speaker set has only {mem['known_test_speakers']} unique entities; query rows repeat those keys and do not create independent examples. The literal-copy ceiling is deterministic by construction. Ordinary held-out byte NLL measures the jointly trained models without retrieval; do not interpret small differences as broad language gains. Raw JSON contains per-seed scores and representative free-running samples. Per-query inference latency was not separately instrumented, so no throughput claim is made.

## Decision / next

This cycle tests whether the memory-to-decoder bridge survives variable strings extracted from a real corpus, beyond synthetic answer vocabularies. It does not establish a useful language model or an architecture breakthrough. If learned hints fail while exact retrieval/copy succeeds, the next change should be a trainable copy gate/pointer trained on source-derived spans; if the hint route improves exact output but not prose NLL, proceed to document-grounded continuation and second-corpus replication. Cold-start remains a separate retrieval-coverage limitation. Roadmap stays 41.5% complete; 58.5% remains.

## Artifacts

- Raw results: `results/raw/{rawpath.name}`
- Config: `experiment_configs/m10_document_speaker_memory_v01.json`
- Runner: `scripts/run_m10_document_speaker_memory_v01.py`
- Corrected corpus audit: `experiments/milestone_08/M10-DOCUMENT-MEMORY-CORPUS-READINESS-AUDIT-V01R1_20261214.md`
- Route leaderboard: `results/leaderboard/m10_document_speaker_memory_v01r1.csv`
''',encoding="utf-8")
    # Compact two-panel figure: exact free-running accuracy and teacher-forced
    # answer NLL are separate axes because they measure different capabilities.
    plot=ROOT/"results/plots"/f"{stem}.svg";plot.parent.mkdir(parents=True,exist_ok=True)
    exact=[summary["no_memory"]["qa_exact"]["mean"]*100,summary["learned_hint"]["qa_exact"]["mean"]*100,100.0]
    answer_nll=[summary["no_memory"]["qa_nll"]["mean"],summary["learned_hint"]["qa_nll"]["mean"],None]
    names=["No memory","Learned hint","Literal copy"]
    cols=["#64748b","#286c88","#0f766e"]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="410"><rect width="100%" height="100%" fill="white"/><text x="450" y="26" text-anchor="middle" font-family="Arial" font-size="18">Source-grounded utterance recall: generation vs copy ceiling</text>']
    for panel,(title,vals,top,base_y) in enumerate((("Free-running exact utterance (%)",exact,100,210),("Teacher-forced answer NLL (nats/byte)",answer_nll,2.5,365))):
        x0=90;w=690;h=130;top_y=base_y-h
        parts.append(f'<text x="450" y="{top_y-12}" text-anchor="middle" font-family="Arial" font-size="14">{title}</text>')
        parts.append(f'<line x1="{x0}" y1="{base_y}" x2="{x0+w}" y2="{base_y}" stroke="#555"/>')
        for i,(name,val,col) in enumerate(zip(names,vals,cols)):
            x=x0+65+i*210
            if val is None:
                parts.append(f'<text x="{x+35}" y="{base_y-12}" text-anchor="middle" font-family="Arial" font-size="11">n/a</text>')
            else:
                y=base_y-h*val/top
                parts.append(f'<rect x="{x}" y="{y}" width="70" height="{base_y-y}" fill="{col}"/><text x="{x+35}" y="{y-5}" text-anchor="middle" font-family="Arial" font-size="11">{val:.2f}</text>')
            parts.append(f'<text x="{x+35}" y="{base_y+16}" text-anchor="middle" font-family="Arial" font-size="11">{name}</text>')
    parts.append('</svg>');plot.write_text(''.join(parts),encoding='utf-8')


if __name__ == "__main__":
    main()
