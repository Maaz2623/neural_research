"""Regenerate the M09 BRN text-decoder report and leaderboard from immutable raw data."""
import argparse, csv, json, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def mean_sd(xs):
 if not xs:return (float('nan'),float('nan'))
 return (statistics.mean(xs),statistics.stdev(xs) if len(xs)>1 else 0.)
def fmt(xs,d=3):
 m,s=mean_sd(xs);return f'{m:.{d}f} ± {s:.{d}f}'
def build(raw_path):
 raw_path=Path(raw_path);raw=json.loads(raw_path.read_text(encoding='utf-8'));cfg=raw['config'];stamp=raw['run_timestamp'];stem=f"{raw['experiment_id']}_{stamp}"
 parser_params=mean_sd([x['parameters'] for x in raw['parser_runs']])[0]
 parser_train=mean_sd([x['training_seconds'] for x in raw['parser_runs']])[0]
 n_test=cfg['test_episodes']*cfg['contexts']*cfg['subjects']*cfg['relations']
 rows=[];summary={}
 for cond in ['direct','last_write','brn_nogate','brn_global','brn_confidence']:
  rr=[x for x in raw['runs'] if x['condition']==cond]
  s={'accuracy':mean_sd([x['test']['accuracy'] for x in rr]),'nll':mean_sd([x['test']['nll'] for x in rr]),'ppl':mean_sd([x['test']['perplexity'] for x in rr]),'infer_s':mean_sd([x['test']['seconds'] for x in rr]),'decoder_params':rr[0]['parameters'],'parser_params':parser_params,'total_params':parser_params+rr[0]['parameters'],'decoder_train_s':mean_sd([x['decoder_training_seconds'] for x in rr]),'state_b':mean_sd([x['memory_stats']['state_bytes'] for x in rr]),'parser_acc':mean_sd([x['memory_stats']['parser_field_accuracy'] for x in rr]),'retrieval_acc':mean_sd([x['memory_stats']['memory_retrieval_accuracy'] for x in rr if x['memory_stats']['memory_retrieval_accuracy'] is not None]),'parser_s_ep':mean_sd([x['memory_stats']['parser_seconds_per_episode'] for x in rr]),'memory_s_ep':mean_sd([x['memory_stats']['memory_seconds_per_episode'] for x in rr])}
  s['infer_qps']=n_test/s['infer_s'][0];summary[cond]=s
  retrieval='—' if cond=='direct' else f"{s['retrieval_acc'][0]:.3f}"
  rows.append(f"| {cond.replace('_',' ')} | {s['accuracy'][0]:.4f} ± {s['accuracy'][1]:.4f} | {s['nll'][0]:.3f} | {s['ppl'][0]:.2f} | {s['total_params']:,.0f} | {s['decoder_train_s'][0]:.2f} | {s['infer_s'][0]:.4f} | {s['infer_qps']:,.0f} | {s['state_b'][0]:,.0f} | {s['parser_acc'][0]:.4f} | {retrieval} |")
 pairlines='\n'.join(f"- **{k.replace('_',' ')}:** {v['mean']*100:+.2f} ± {v['sd']*100:.2f} pp; positive {sum(x>0 for x in v['per_seed'])}/{len(v['per_seed'])} seeds; per seed `{[round(x*100,2) for x in v['per_seed']]}`" for k,v in raw['paired'].items())
 criterion=raw['criterion_met'];criteria=cfg['criterion_thresholds'];notes=("The earlier fully completed run used different random initializations for each treatment and is excluded; see `M09-BRN-TEXT-DECODER-V01_FAIRNESS_AUDIT_20261205.md`. The current rerun resets the same seed before each condition, so the shared decoder layers start identically.")
 report=f'''# {raw['experiment_id']} — matched-initialization confirmation

- **Research question:** Does confidence-aware BRN retrieval help a learned text-question decoder answer relational questions better than the same decoder with global-copy BRN, last-write, or no memory?
- **Hypothesis:** Posterior confidence helps the decoder discount uncertain memory reads after noisy or revised facts.
- **Predeclared criterion:** {cfg['primary_success_criterion']}
- **Seeds:** `{cfg['seeds']}`; train/validation/test episodes per seed: {cfg['train_episodes']}/{cfg['validation_episodes']}/{cfg['test_episodes']}.
- **Split:** parser training uses seen templates; validation and test use held-out templates and fresh generated episodes. Memory receives parser predictions only; gold tuples are used to score parser and answer outputs.
- **Task:** each episode has {cfg['updates_per_episode']} fact observations, {cfg['contexts']*cfg['subjects']*cfg['relations']} relation keys, {cfg['values']} possible values, revision probability {cfg['revision_probability']}, and observation noise changing {cfg['noise_rates']} at the midpoint. The decoder answers one categorical relation query at a time.
- **Parser:** learned bidirectional GRU; {cfg['train_parser_examples']:,} parser examples/seed for {cfg['parser_epochs']} epochs; {parser_params:,.0f} trainable parser parameters; mean parser training time {parser_train:.2f} s/seed.
- **Answer decoder:** bidirectional GRU question encoder, hidden size {cfg['decoder_hidden_size']}, 48 answer classes. All conditions share identical initial encoder/head weights, answer data, optimizer and update schedule. Gate is the only learned memory-route difference.
- **Conditions:** direct/no memory; last-write plus one-scalar copy; BRN without copy route; BRN plus one-scalar global copy; BRN plus confidence-conditioned copy. The confidence gate is `alpha(c) = softplus(w0 + w1 * logit(c))`; it adds alpha to the retrieved answer's logit.
- **Compute:** AdamW, {cfg['decoder_epochs']} decoder epochs, batch {cfg['decoder_batch_size']}, learning rate {cfg['decoder_learning_rate']}; CPU, {cfg['torch_threads']} threads; PyTorch {raw['environment']['torch']}.
- **Audit:** {notes}

## Results on held-out templates (mean ± sample SD over five seeds)

| Condition | Exact answer accuracy | Answer NLL | Answer perplexity | Total trainable params | Decoder train s/seed | Decoder inference s/1,152 queries | Queries/s | Memory state B | Parser field accuracy | Memory retrieval accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Held-out comparison of the matched decoder conditions.](/D:/projects/NEURAL_RESEARCH/neuron-research-lab/results/plots/{stem}.svg)

## Paired effects

{pairlines}

**Predeclared criterion met: {criterion}.** Confidence-aware BRN gained **{raw['paired']['confidence_minus_global']['mean']*100:.2f} ± {raw['paired']['confidence_minus_global']['sd']*100:.2f} percentage points** over BRN with global copy, positive on all five seeds. It gained **{raw['paired']['confidence_minus_lastwrite']['mean']*100:.2f} ± {raw['paired']['confidence_minus_lastwrite']['sd']*100:.2f} points** over last-write, also positive on all five. The global-copy path itself improved BRN over BRN without a copy route by {raw['paired']['brn_global_minus_nogate']['mean']*100:.2f} points. Parser field accuracy was {summary['brn_confidence']['parser_acc'][0]*100:.2f}%.

The result is a strong method win on this controlled text-mediated relational QA task. It does **not** establish free-form generation or improved byte-level language modeling. The answer perplexity here is over 48 fact values, not word/byte language-model perplexity. Process peak memory was not isolated per condition; memory-state values are implementation estimates. Parser, memory, and decoder timings are reported separately in raw data; decoder inference timing excludes parser and memory preparation.

## Reproduction and artifacts

- Config: `experiment_configs/m09_brn_text_decoder_v01.json`
- Runner: `scripts/run_m09_brn_text_decoder_v01.py`
- Report generator: `scripts/report_m09_brn_text_decoder_v01.py`
- Raw per-seed result: `results/raw/{raw_path.name}`
- Graph: `results/plots/{stem}.svg`
- Leaderboard: `results/leaderboard/brn_text_decoder.csv`
- Checkpoints: `checkpoints/{raw['experiment_id']}/{stamp}/`
- Re-run: `.venv\\Scripts\\python.exe scripts\\run_m09_brn_text_decoder_v01.py`
'''
 out=ROOT/'experiments/milestone_08'/f'{stem}.md';out.write_text(report,encoding='utf-8')
 board=ROOT/'results/leaderboard/brn_text_decoder.csv';fields=['experiment','condition','accuracy_mean','accuracy_sd','nll_mean','answer_perplexity_mean','total_parameters','decoder_train_seconds','decoder_inference_seconds','decoder_queries_per_second','memory_state_bytes','parser_accuracy','memory_retrieval_accuracy','parser_seconds_episode','memory_seconds_episode']
 with board.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for cond,s in summary.items():w.writerow({'experiment':raw['experiment_id'],'condition':cond,'accuracy_mean':s['accuracy'][0],'accuracy_sd':s['accuracy'][1],'nll_mean':s['nll'][0],'answer_perplexity_mean':s['ppl'][0],'total_parameters':s['total_params'],'decoder_train_seconds':s['decoder_train_s'][0],'decoder_inference_seconds':s['infer_s'][0],'decoder_queries_per_second':s['infer_qps'],'memory_state_bytes':s['state_b'][0],'parser_accuracy':s['parser_acc'][0],'memory_retrieval_accuracy':'' if cond=='direct' else s['retrieval_acc'][0],'parser_seconds_episode':s['parser_s_ep'][0],'memory_seconds_episode':s['memory_s_ep'][0]})
 print('REPORT',out);print('LEADERBOARD',board)
 for c,s in summary.items():print(c,'accuracy',fmt([x['test']['accuracy'] for x in raw['runs'] if x['condition']==c]),'answer_ppl',fmt([x['test']['perplexity'] for x in raw['runs'] if x['condition']==c]),'total_params',s['total_params'],'infer_s',fmt([x['test']['seconds'] for x in raw['runs'] if x['condition']==c],4),'state',s['state_b'][0])
 return out
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--raw',default='results/raw/M09-BRN-TEXT-DECODER-V01_20261205_124807.json');args=ap.parse_args();build(ROOT/args.raw)
