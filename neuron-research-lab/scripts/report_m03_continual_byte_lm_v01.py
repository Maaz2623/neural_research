import json, math, statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'results/raw/M03-CONTINUAL-BYTE-LM-V02_V01.json'
d=json.loads(RAW.read_text(encoding='utf-8')); records=d['records']; routes=d['config']['routes']; domains=d['config']['datasets']
effects={}
for domain in domains:
    a={r['seed']:r['nll'] for r in records if r['route']==routes[0] and r['eval_domain']==domain and r['stage']==3}
    b={r['seed']:r['nll'] for r in records if r['route']==routes[1] and r['eval_domain']==domain and r['stage']==3}
    keys=sorted(set(a)&set(b)); delta=[b[k]-a[k] for k in keys]
    effects[domain]={'replay_minus_sequential_mean':statistics.mean(delta),'sd':statistics.stdev(delta) if len(delta)>1 else 0,'per_seed':{str(k):b[k]-a[k] for k in keys}}
d['paired_final_nll_effects']=effects
RAW.write_text(json.dumps(d,indent=2),encoding='utf-8')

# Stage trajectory SVG; per-domain seed counts vary because each seed has one of three order rotations.
W,H=1100,660; L,T,B=85,75,490; panel=290; gap=55
colors={'sequential_finetune':'#3975a8','reservoir_replay_50pct':'#d48131'}
labels={'sequential_finetune':'Sequential fine-tune','reservoir_replay_50pct':'Reservoir replay 50%'}
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<style>text{font-family:Arial,sans-serif;fill:#26343c}.title{font-size:20px;font-weight:bold}.sub{font-size:15px;font-weight:bold}.small{font-size:11px}</style>',f'<text x="70" y="32" class="title">{d["experiment_id"]}: full-tail NLL after each learning stage</text>']
for di,domain in enumerate(domains):
    x0=L+di*(panel+gap);x1=x0+panel
    svg.append(f'<text x="{x0}" y="55" class="sub">{domain.title()}</text>')
    vals=[r['nll'] for r in records if r['eval_domain']==domain];lo=max(1.0,min(vals)-.15);hi=max(vals)+.15
    for t in range(5):
        v=lo+(hi-lo)*t/4;y=B-(v-lo)/(hi-lo)*(B-T)
        svg.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e8ecef"/><text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" class="small">{v:.2f}</text>')
    for route in routes:
        pts=[]
        for stage in range(1,4):
            rr=[r['nll'] for r in records if r['route']==route and r['eval_domain']==domain and r['stage']==stage]
            if rr:
                mean=statistics.mean(rr);sd=statistics.stdev(rr) if len(rr)>1 else 0;x=x0+(stage-1)*panel/2;y=B-(mean-lo)/(hi-lo)*(B-T);pts.append((x,y,mean,sd,len(rr)))
        if len(pts)>1:svg.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_,_,_ in pts)}" fill="none" stroke="{colors[route]}" stroke-width="3"/>')
        for x,y,mean,sd,n in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[route]}"/><text x="{x:.1f}" y="{y-9:.1f}" text-anchor="middle" class="small">{mean:.2f} (n={n})</text>')
    for stage in range(1,4):
        x=x0+(stage-1)*panel/2;svg.append(f'<text x="{x:.1f}" y="{B+22}" text-anchor="middle" class="small">stage {stage}</text>')
for i,route in enumerate(routes):
    x=390+i*260;svg.append(f'<line x1="{x}" y1="570" x2="{x+28}" y2="570" stroke="{colors[route]}" stroke-width="3"/><text x="{x+36}" y="574" class="small">{labels[route]}</text>')
svg.append('<text x="75" y="620" class="small">Lower is better. Complete chronological 10% validation tails; means ± SD across available order rotations. Plot annotates seed count per point.</text>');svg.append('</svg>')
plot=ROOT/'results/plots/M03-CONTINUAL-BYTE-LM-V02_V01.svg';plot.write_text('\n'.join(svg),encoding='utf-8')

def fmt_effect(domain):
    e=effects[domain];return f"{e['replay_minus_sequential_mean']:+.4f} ± {e['sd']:.4f}"
lines=[]
for route in routes:
    for domain in domains:
        rr=[r for r in records if r['route']==route and r['eval_domain']==domain and r['stage']==3]
        lines.append(f"| {route} | {domain} | {statistics.mean(r['nll'] for r in rr):.4f} ± {statistics.stdev(r['nll'] for r in rr):.4f} (n={len(rr)}) | {statistics.mean(r['perplexity'] for r in rr):.2f} | {statistics.mean(r['byte_accuracy'] for r in rr):.4f} |")
first=[]
for route in routes:
  for domain in domains:
    dif=d['forgetting'][route][domain]['per_seed']; first.append(f"- {route}, {domain}: final minus first post-learning NLL {statistics.mean(dif):+.4f} ± {statistics.stdev(dif) if len(dif)>1 else 0:.4f} nats/byte, n={len(dif)} (negative means later training helped).")
report=f'''# M03-CONTINUAL-BYTE-LM-V02 — sequential multi-document byte language learning

- **Question:** Does episodic replay reduce forgetting when one byte-GRU learns three books sequentially?
- **Protocol:** Five seeds, three rotated domain orders; each book has a chronological 90/10 train/validation split. Same 24-unit byte-GRU, AdamW, 150 updates per stage, batch 16, context 96.
- **Routes:** sequential fine-tuning and cumulative reservoir replay. Replay uses half the minibatch for stored windows from all previously seen books and half for the current book; update count and tokens per update are identical. Capacity is 4,096 windows, allocated evenly across learned books (1,365 per book at the final stage).
- **Evaluation:** Complete held-out tail of every seen book after each stage. Stage 3 metrics are paired across all five seeds and the same domain order for both routes. Retention is measured relative to each book's first post-learning score.
- **Environment:** Python {d['environment']['python'].split()[0]}, PyTorch {d['environment']['torch']}, NumPy {d['environment']['numpy']}, CPU, {d['environment']['threads']} threads.

## Final-stage results

| Route | Corpus | NLL mean ± SD | Perplexity | Byte accuracy |
|---|---|---:|---:|---:|
{chr(10).join(lines)}

Paired replay-minus-sequential final NLL: Shakespeare {fmt_effect('shakespeare')}; Frankenstein {fmt_effect('frankenstein')}; Alice {fmt_effect('alice')} nats/byte. Negative favors replay. Each contrast has five matched seeds; the effects vary substantially by seed and are not treated as a reliable replay win.

## Cost

| Route | Parameters | Total train time mean ± SD (s) | Peak process RSS mean ± SD (MB) | Replay raw payload |
|---|---:|---:|---:|---:|
{chr(10).join(f"| {route} | {round(statistics.mean(m['parameters'] for m in d['metadata'] if m.get('route')==route and 'parameters' in m)):,} | {statistics.mean([m['final_training_seconds'] for m in d['metadata'] if m.get('route')==route and 'final_training_seconds' in m]):.1f} ± {statistics.stdev([m['final_training_seconds'] for m in d['metadata'] if m.get('route')==route and 'final_training_seconds' in m]):.1f} | {statistics.mean([m['final_peak_rss_bytes']/1e6 for m in d['metadata'] if m.get('route')==route and 'final_peak_rss_bytes' in m]):.1f} ± {statistics.stdev([m['final_peak_rss_bytes']/1e6 for m in d['metadata'] if m.get('route')==route and 'final_peak_rss_bytes' in m]):.1f} | {statistics.mean([m['final_replay_payload_bytes'] for m in d['metadata'] if m.get('route')==route and 'final_replay_payload_bytes' in m]):,.0f} B |" for route in routes)}

![Full-tail language quality over learning stages](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/M03-CONTINUAL-BYTE-LM-V02_V01.svg)

## Retention and interpretation

{chr(10).join(first)}

This schedule did **not** produce catastrophic forgetting: average NLL improved on every book after subsequent training, even for sequential fine-tuning. The three public-domain books share style/vocabulary, so this is compatible with positive cross-domain transfer and does not establish robustness to conflicting information or unrelated distributions. Replay effects on final NLL were mixed within seeds: its paired effect SD was larger than the mean on all three corpora. The hypothesis that replay would clearly reduce forgetting is therefore **inconclusive**, and the experiment does not yet earn the language-model retention gate.

The cumulative replay buffer reached 4,095 windows × 97 bytes = 397,215 raw payload bytes, before Python object overhead. Peak RSS reflects the whole Python/PyTorch process and is not attributable solely to the replay buffer.

## Limitations and next experiment

Small models, short training budgets, three related corpora, only three fixed order rotations, and one replay ratio. The benchmark tests continual language modeling but no relational-neuron memory. Next use less-related domains or controlled conflicting document facts, increase order crossing, and compare a replay buffer with a persistent associative-memory route while reporting complete text quality and costs.

## Reproduction

`.venv\\Scripts\\python.exe scripts/run_m03_continual_byte_lm_v01.py`; fixed configuration: `experiment_configs/m03_continual_byte_lm_v01.json`. Raw all-stage records: `{RAW.relative_to(ROOT).as_posix()}`.
'''
report_path=ROOT/'experiments/milestone_03/M03-CONTINUAL-BYTE-LM-V02_V01.md';report_path.write_text(report,encoding='utf-8')
import csv
leaderboard=ROOT/'results/leaderboard/continual_byte_lm.csv'
with leaderboard.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['experiment','seed','route','order','stage','eval_domain','nll','perplexity','byte_accuracy','evaluated_bytes']);w.writeheader()
    for r in records:w.writerow({'experiment':d['experiment_id'],'seed':r['seed'],'route':r['route'],'order':'>'.join(r['order']),'stage':r['stage'],'eval_domain':r['eval_domain'],'nll':r['nll'],'perplexity':r['perplexity'],'byte_accuracy':r['byte_accuracy'],'evaluated_bytes':r['evaluated_bytes']})
print(json.dumps({'report':str(report_path),'plot':str(plot),'leaderboard':str(leaderboard),'paired_effects':effects},indent=2))

