"""Render the report, SVG, and isolated leaderboard from a preserved V24 run."""
from __future__ import annotations
import argparse, csv, json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0

def render_svg(data, path):
    runs = data['runs']; summary = data['summary']; paired = data['paired']
    W,H=1080,500; left=(88,565); right=(676,1018); top,bottom=100,365
    nll_routes=['gru_only','fixed_0.93','calibrated_scalar_mix','nll_calibrated_gate']
    labels=['GRU only','Fixed α=.93','Scalar fit','Feature gate']
    colors=['#9aa6b2','#557b9f','#7da89b','#d38347']
    y=lambda v: bottom-v/3.5*(bottom-top)
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       '<rect width="100%" height="100%" fill="#fbfaf7"/>',
       '<style>text{font-family:Arial,sans-serif;fill:#25313a}.title{font-size:21px;font-weight:bold}.sub{font-size:13px;fill:#58636d}.axis{font-size:11px}.label{font-size:12px}.small{font-size:10px}</style>',
       f'<text x="48" y="34" class="title">NLL-trained memory fusion: held-out Frankenstein bytes</text>',
       '<text x="48" y="58" class="sub">Five seeds · 80% train / 10% calibration / 10% future test · every third byte scored</text>',
       '<text x="300" y="84" text-anchor="middle" class="label">Next-byte NLL (lower is better)</text>',
       '<text x="847" y="84" text-anchor="middle" class="label">Paired gate effect on final test</text>']
    for v in range(0,4):
        yy=y(v);p.append(f'<line x1="{left[0]}" y1="{yy:.1f}" x2="{left[1]}" y2="{yy:.1f}" stroke="#d9d9d5"/>')
        p.append(f'<text x="{left[0]-12}" y="{yy+4:.1f}" text-anchor="end" class="axis">{v}</text>')
    p.append(f'<line x1="{left[0]}" y1="{top}" x2="{left[0]}" y2="{bottom}" stroke="#52606b"/><line x1="{left[0]}" y1="{bottom}" x2="{left[1]}" y2="{bottom}" stroke="#52606b"/>')
    xs=[145,250,355,460]
    for route,label,color,x in zip(nll_routes,labels,colors,xs):
        vals=[r['results'][route]['nll'] for r in runs];m=statistics.mean(vals);sd=statistics.stdev(vals);yy=y(m)
        p.append(f'<rect x="{x-22}" y="{yy:.1f}" width="44" height="{bottom-yy:.1f}" rx="3" fill="{color}"/>')
        p.append(f'<line x1="{x}" y1="{y(m+sd):.1f}" x2="{x}" y2="{y(m-sd):.1f}" stroke="#24313a" stroke-width="1.5"/><line x1="{x-6}" y1="{y(m+sd):.1f}" x2="{x+6}" y2="{y(m+sd):.1f}" stroke="#24313a"/><line x1="{x-6}" y1="{y(m-sd):.1f}" x2="{x+6}" y2="{y(m-sd):.1f}" stroke="#24313a"/>')
        for i,v in enumerate(vals):p.append(f'<circle cx="{x+(i-2)*7}" cy="{y(v):.1f}" r="2.5" fill="#17232a"/>')
        p.append(f'<text x="{x}" y="{bottom+20}" text-anchor="middle" class="axis">{label}</text>')
        p.append(f'<text x="{x}" y="{yy-9:.1f}" text-anchor="middle" class="small">{m:.3f}</text>')
    # Paired gate-minus-control nats/byte. Negative is better.
    xcols=[748,922]; effects=[paired['nll_calibrated_gate_minus_fixed_0.93']['per_seed'],paired['nll_calibrated_gate_minus_calibrated_scalar_mix']['per_seed']]
    elabels=['vs fixed α=.93','vs scalar fit']
    ydiff=lambda v: top+(0.01-v)/0.07*(bottom-top)
    for tick in [-.06,-.04,-.02,0]:
        yy=ydiff(tick);p.append(f'<line x1="{right[0]}" y1="{yy:.1f}" x2="{right[1]}" y2="{yy:.1f}" stroke="{"#59656d" if tick==0 else "#d9d9d5"}" stroke-width="{"1.5" if tick==0 else "1"}"/>');p.append(f'<text x="{right[0]-10}" y="{yy+4:.1f}" text-anchor="end" class="axis">{tick:.02f}</text>')
    p.append(f'<line x1="{right[0]}" y1="{top}" x2="{right[0]}" y2="{bottom}" stroke="#52606b"/><line x1="{right[0]}" y1="{bottom}" x2="{right[1]}" y2="{bottom}" stroke="#52606b"/>')
    for x,vals,label in zip(xcols,effects,elabels):
        m=statistics.mean(vals);sd=statistics.stdev(vals);p.append(f'<line x1="{x}" y1="{ydiff(m+sd):.1f}" x2="{x}" y2="{ydiff(m-sd):.1f}" stroke="#bd642d" stroke-width="4"/>')
        p.append(f'<circle cx="{x}" cy="{ydiff(m):.1f}" r="7" fill="#bd642d"/>')
        for i,v in enumerate(vals):p.append(f'<circle cx="{x+(i-2)*13}" cy="{ydiff(v):.1f}" r="3.5" fill="#315d70"/>')
        p.append(f'<text x="{x}" y="{bottom+20}" text-anchor="middle" class="axis">{label}</text>')
        p.append(f'<text x="{x}" y="{ydiff(m)-13:.1f}" text-anchor="middle" class="small">{m:+.3f}</text>')
    p.append('<text x="540" y="452" text-anchor="middle" class="small">Bars show mean ± seed SD; dots show individual seeds. Right panel: negative paired differences favor the feature gate.</text>')
    p.append('</svg>');path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(p),encoding='utf-8')

def render_report(data, raw_path, report_path, plot_path):
    cfg=data['config'];runs=data['runs'];s=data['summary'];paired=data['paired'];env=data['environment'];nbytes=(ROOT/cfg['dataset']).stat().st_size
    def ms(key):return mean_sd([r[key] for r in runs])
    train_n=int(nbytes*cfg['train_fraction']);cal_end=int(nbytes*cfg['calibration_fraction_end']);cal_n=cal_end-train_n;test_n=nbytes-cal_end
    rows='\n'.join(f"| {name} | {s[name]['nll_mean']:.5f} ± {s[name]['nll_sd']:.5f} | {s[name]['accuracy_mean']:.4f} ± {s[name]['accuracy_sd']:.4f} | {s[name]['alpha_mean']:.3f} ± {s[name]['alpha_sd']:.3f} |" for name in ['gru_only','fixed_0.20','fixed_0.50','fixed_0.70','fixed_0.93','calibrated_scalar_mix','nll_calibrated_gate'])
    report=f'''# {data['experiment_id']} — NLL-calibrated fusion

**Date:** {data['timestamp']} · **Milestone:** 8, language-learning feasibility probe · **Status:** Same-corpus gate gain found; transfer and independent confirmation pending.

## Question and hypothesis

Does predicting the mixture weight from context features and fitting it directly to next-byte negative log likelihood (NLL) improve later text prediction over fixed and scalar-only memory fusion? The hypothesis is that the best retrieval weight changes with support, context ambiguity, GRU uncertainty, and model-memory disagreement. This directly tests the objective mismatch found in V23, where a predictor of top-byte correctness harmed NLL.

## Model and method

The small GRU returns a 256-byte distribution p_LM. A training-only, variable-order byte n-gram index returns p_mem using the longest available 1–4-byte context, backing off when needed. The prediction is p=(1−α)p_LM+αp_mem. The feature route uses α=sigmoid(MLP(z)); z contains log support, normalized memory entropy, memory top-share, selected n-gram order, normalized GRU entropy, a second copy of normalized memory entropy, clipped KL(p_LM‖p_mem), and argmax agreement. The 16-unit tanh MLP has {runs[0]['results']['nll_calibrated_gate']['gate_parameters']} parameters. Feature mean and scale are fit on calibration bytes only. Both the MLP and scalar α control minimize calibration next-byte NLL; test targets never enter fitting. The scalar starts at the fixed α={cfg['gate_init_alpha']:.2f} and has one trainable parameter.

## Data and reproducibility

- Dataset: `{cfg['dataset']}` ({nbytes:,} bytes). Chronological split: first {train_n:,} bytes for GRU/index; next {cal_n:,} for calibration; last {test_n:,} for test. All retrieval queries use preceding bytes, and the index contains training bytes only.
- Every {cfg['position_stride']}rd byte in calibration and test was sampled, yielding {runs[0]['calibration_positions']:,} calibration and {runs[0]['test_positions']:,} test positions per seed. Same sampled positions and corpus split were used for all routes.
- Five paired seeds: `{cfg['seeds']}`. GRU: {cfg['steps']} AdamW updates, batch {cfg['batch_size']}, context {cfg['context_length']}, hidden size {cfg['hidden_size']}, learning rate {cfg['learning_rate']}, weight decay {cfg['weight_decay']}. Gate: {cfg['gate_steps']} AdamW updates, width {cfg['gate_width']}, learning rate {cfg['gate_lr']}, weight decay {cfg['gate_weight_decay']}.
- Environment: {env['platform']}; CPU `{env['cpu']}`, 8 logical CPUs, ~15.8 GiB RAM, CPU-only; Python {env['python'].split()[0]}, PyTorch {env['torch']}, NumPy {env['numpy']}.
- GRU parameters: {runs[0]['lm_parameters']:,}. Index payload estimate: {statistics.mean(r['index_estimated_bytes'] for r in runs):,.0f} bytes; measured post-build process RSS increase: {statistics.mean(r['index_rss_delta_bytes'] for r in runs):,.0f} ± {statistics.stdev(r['index_rss_delta_bytes'] for r in runs):,.0f} bytes. Mean runtime per seed: index build {ms('index_build_seconds')[0]:.2f} ± {ms('index_build_seconds')[1]:.2f}s; GRU fit {ms('gru_training_seconds')[0]:.2f} ± {ms('gru_training_seconds')[1]:.2f}s; feature-gate fit {ms('gate_fit_seconds')[0]:.2f} ± {ms('gate_fit_seconds')[1]:.2f}s; test batch inference (GRU plus index feature extraction) {ms('test_inference_seconds')[0]:.2f} ± {ms('test_inference_seconds')[1]:.2f}s for ~14.3k bytes. The initial runner mislabeled end-of-run RSS as peak RSS; the preserved JSON has been corrected to `process_rss_end_bytes`, and no peak measurement is claimed.

## Results

Mean ± sample SD across five seeds; lower NLL is better.

| Route | Test NLL (nats/byte) | Byte accuracy | Mean retrieval weight |
|---|---:|---:|---:|
{rows}

![Five-seed NLL and paired gate effect](../../{plot_path.relative_to(ROOT).as_posix()})

Paired feature-gate NLL differences (negative favors gate):

- vs fixed α=.93: **{paired['nll_calibrated_gate_minus_fixed_0.93']['mean']:+.5f} ± {paired['nll_calibrated_gate_minus_fixed_0.93']['sd']:.5f} nats/byte**, {paired['nll_calibrated_gate_minus_fixed_0.93']['wins']}/5 seeds improve; per seed `{[round(v,5) for v in paired['nll_calibrated_gate_minus_fixed_0.93']['per_seed']]}`.
- vs calibration-fitted scalar: **{paired['nll_calibrated_gate_minus_calibrated_scalar_mix']['mean']:+.5f} ± {paired['nll_calibrated_gate_minus_calibrated_scalar_mix']['sd']:.5f} nats/byte**, {paired['nll_calibrated_gate_minus_calibrated_scalar_mix']['wins']}/5 seeds improve; per seed `{[round(v,5) for v in paired['nll_calibrated_gate_minus_calibrated_scalar_mix']['per_seed']]}`.
- Accuracy stayed essentially flat: feature gate {s['nll_calibrated_gate']['accuracy_mean']:.4f} vs fixed mix {s['fixed_0.93']['accuracy_mean']:.4f}. The win is probabilistic calibration, not more top-1 bytes.

## Interpretation and decision

The NLL-trained feature gate beats the predeclared fixed mix and the calibration-optimized constant on the untouched temporal tail, exceeding the 0.005-nat criterion on all five seeds. V23's top-1 reliability-as-mixture-weight hypothesis failed; V24 supports the narrower hypothesis that context features can select a better same-corpus interpolation weight when optimized for the actual log-loss objective.

This is a meaningful result for a retrieval-fusion method, **not a breakthrough neuron or language-model architecture**. The n-gram sidecar is non-neural and stores text-derived continuations. The experiment used one corpus and one chronological split; the sampled test positions are temporally correlated. It does not compare the feature gate against a matched Transformer or establish broad language generalization. NLL fell while byte accuracy did not improve. The feature vector accidentally contains memory entropy twice; this redundant input is preserved in V24 and will be removed in V25.

**Decision:** retain the gate as a candidate fusion rule and run a reciprocal cross-corpus transfer experiment with frozen gate weights and calibration statistics. Then replicate on fresh seeds and a distinct held-out text. If transfer fails, diagnose which feature distributions shift before any architecture claims. Do not increase roadmap credit yet.

## Reproduction files

- Config: `experiment_configs/natural_text_nll_calibrated_fusion_v24.json`
- Runner: `scripts/run_natural_text_nll_calibrated_fusion_v24.py`
- Renderer: `scripts/render_natural_text_nll_fusion_v24.py --raw {raw_path.relative_to(ROOT).as_posix()}`
- Raw results: `{raw_path.relative_to(ROOT).as_posix()}`
- Plot: `{plot_path.relative_to(ROOT).as_posix()}`
'''
    report_path.parent.mkdir(parents=True,exist_ok=True);report_path.write_text(report,encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,required=True);args=ap.parse_args();raw=args.raw if args.raw.is_absolute() else ROOT/args.raw
    data=json.loads(raw.read_text(encoding='utf-8'));stamp=data['timestamp'];stem=data['experiment_id']+'_'+stamp
    plot=ROOT/'results/plots'/f'{stem}.svg';report=ROOT/'experiments/milestone_08'/f'{stem}.md'
    render_svg(data,plot);render_report(data,raw,report,plot)
    lb=ROOT/'results/leaderboard/natural_text_nll_gate_v24.csv';lb.parent.mkdir(parents=True,exist_ok=True)
    with lb.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['corpus','route','seeds','test_nll_mean','test_nll_sd','byte_accuracy_mean','byte_accuracy_sd','mean_alpha','gru_parameters','gate_parameters'])
        for route,row in data['summary'].items():
            w.writerow(['Frankenstein',route,len(data['runs']),row['nll_mean'],row['nll_sd'],row['accuracy_mean'],row['accuracy_sd'],row['alpha_mean'],data['runs'][0]['lm_parameters'],data['runs'][0]['results'][route].get('gate_parameters',0)])
    print(json.dumps({'report':str(report),'plot':str(plot),'leaderboard':str(lb)},indent=2))

if __name__=='__main__':main()
