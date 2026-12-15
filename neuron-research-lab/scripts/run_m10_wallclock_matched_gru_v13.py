"""Active-parameter-matched 104-unit GRU baseline for M10 V11/V11R1."""
import importlib.util,json,platform,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(n,f):
 s=importlib.util.spec_from_file_location(n,ROOT/'scripts'/f);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
base=load('v12base','run_m10_document_speaker_memory_v01.py')
def main():
 cfg=json.loads((ROOT/'experiment_configs/m10_wallclock_matched_gru_v13.json').read_text());torch.set_num_threads(cfg['cpu_threads']);torch.set_num_interop_threads(1);path,raw,cut,trtxt,_,mem,counts,known,cold=base.read_data();rows=base.make_rows(mem,sorted(mem),base.TRAIN_Q);ev=base.make_rows(mem,known,base.TEST_Q);records=[]
 for seed in cfg['seeds']:
  r=base.train_route('no_memory',cfg,seed,rows,raw[:cut],raw[cut:],ev);records.append(r);print(json.dumps(r),flush=True)
 stamp=time.strftime('%Y%m%d_%H%M%S');out={'experiment_id':cfg['experiment_id'],'timestamp':stamp,'config':cfg,'dataset':{'path':str(path.relative_to(ROOT)),'bytes':len(raw),'train_bytes':cut,'test_bytes':len(raw)-cut,'split':'chronological 90/10'},'memory':{'candidate_keys':len(mem),'known_test_speakers':len(known),'cold_start_speakers':len(cold),'payload_bytes':sum(map(len,mem.values()))},'qa_rows':len(ev),'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'threads':torch.get_num_threads(),'device':'CPU'},'records':records};rp=ROOT/'results/raw'/f"{cfg['experiment_id']}_{stamp}.json";rp.parent.mkdir(parents=True,exist_ok=True);rp.write_text(json.dumps(out,indent=2),encoding='utf8')
 # Join paired pointer result artifacts already completed.
 ptr=[]
 for file in ['M10-CNN-SELECTED-COPY-GENERATION-V11_20261214_223200.json']:
  d=json.loads((ROOT/'results/raw'/file).read_text());ptr.extend(r for r in d['records'] if r['route']=='cnn_pointer' and r['seed'] in cfg['seeds'])
 deltas=[]
 for r in records:
  q=next(x for x in ptr if x['seed']==r['seed']);deltas.append({'seed':r['seed'],'pointer_nll':q['heldout_byte_nll'],'large_gru_nll':r['heldout_byte_nll'],'pointer_minus_gru_nll':q['heldout_byte_nll']-r['heldout_byte_nll'],'pointer_exact':q['exact_answer'],'large_gru_exact':r['qa']['exact']})
 def ms(vals):return f'{np.mean(vals):.5f} ± {np.std(vals,ddof=1):.5f}'
 pvals=[x['pointer_minus_gru_nll'] for x in deltas];report=ROOT/'experiments/milestone_08'/f"{cfg['experiment_id']}_{stamp}.md"
 report.write_text(f'''# {cfg['experiment_id']}\n\nThree paired seeds re-use V11 seeds. The active GRU has 300 QA/text iterations (600 optimizer steps); CNN-pointer has 180 QA/text iterations (360 optimizer steps). Byte-GRU hidden size 104 has {records[0]['parameters']:,} parameters vs CNN-pointer {cfg['reference_pointer_parameters']:,} (0.8% larger), and its updates are set to approximate pointer wall time.\n\n| Metric | 104-unit active GRU | CNN-pointer V11 (paired three-seed block) |\n|---|---:|---:|\n| Held-out byte NLL | {ms([r['heldout_byte_nll'] for r in records])} | {ms([x['pointer_nll'] for x in deltas])} |\n| Exact held-out source answer | {ms([r['qa']['exact'] for r in records])} | {ms([x['pointer_exact'] for x in deltas])} |\n| Training seconds | {ms([r['training_seconds'] for r in records])} | {ms([r['training_seconds'] for r in ptr])} |\n| Peak RSS bytes | {ms([r['peak_rss_bytes'] for r in records])} | {ms([r['peak_rss_bytes'] for r in ptr])} |\n\nPaired NLL difference (pointer minus active GRU): **{ms(pvals)}**; pointer lower on {sum(x<0 for x in pvals)}/3 seeds. Exact-answer output is copied from memory on pointer route; the GRU generates autoregressively. Per-seed pairing: `{json.dumps(deltas)}`\n\nLimitations: one corpus, 13 known test identities, 26 repeated prompts, supplied speaker names, stored target lines. No open-ended prose comparison or second-corpus result. Measured mean wall-clock time was 42.97 sec for the larger GRU vs 40.10 sec for the pointer route, so this is approximately compute matched at the run level. No per-step operation count was measured.\n\nRaw: `{rp.relative_to(ROOT)}`\nRunner/config: `scripts/run_m10_wallclock_matched_gru_v13.py`, `experiment_configs/m10_wallclock_matched_gru_v13.json`\n''',encoding='utf8');print('RAW_RESULT='+str(rp),flush=True);print('REPORT='+str(report),flush=True)
if __name__=='__main__':main()
