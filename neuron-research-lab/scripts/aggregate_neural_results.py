"""Rebuild the sequence baseline table and per-experiment plots from immutable raw runs."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
 records={}; fields=['experiment_id','architecture','benchmark','train_length','test_length','mean_token_accuracy','std_token_accuracy','mean_exact_sequence_accuracy','mean_parameters','mean_train_seconds','mean_inference_seconds','mean_peak_rss_sampled_bytes']
 for raw in sorted((ROOT/'results/raw').glob('*.json')):
  try:r=json.loads(raw.read_text(encoding='utf-8'))
  except Exception:continue
  if (not isinstance(r.get('summary'),list) or not r.get('config',{}).get('models')
      or not all('token_accuracy' in x for x in r.get('summary',[]))):continue
  c=r['config'];test_len=c.get('test_sequence_length',c['sequence_length']); rows=r['summary']
  for s in rows:
   same=[x for x in r['runs'] if x.get('architecture')==s['architecture']]
   peak=[x['peak_rss_bytes_sampled'] for x in same if x.get('peak_rss_bytes_sampled') is not None]
   rec={'experiment_id':c['experiment_id'],'architecture':s['architecture'],'benchmark':c['benchmark'],'train_length':c['sequence_length'],'test_length':test_len,'mean_token_accuracy':s['token_accuracy']['mean'],'std_token_accuracy':s['token_accuracy']['std'],'mean_exact_sequence_accuracy':s['exact_sequence_accuracy']['mean'],'mean_parameters':s['parameters']['mean'],'mean_train_seconds':s['train_seconds']['mean'],'mean_inference_seconds':s['inference_seconds']['mean'],'mean_peak_rss_sampled_bytes':float(np.mean(peak)) if peak else ''}
   records[(rec['experiment_id'],rec['architecture'])]=rec
  # Plot this immutable run record.
  width,height,left,top,plotw,ploth=720,340,90,40,580,230; marks=[]
  for tick in [0,.2,.4,.6,.8,1.0]:
   y=top+(1-tick)*ploth;marks.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plotw}" y2="{y:.1f}" stroke="#ddd"/><text x="35" y="{y+4:.1f}" font-size="12">{tick:.1f}</text>')
  colors=['#176b87','#d58b27','#8059a6','#37805a'];points=[]
  for i,s in enumerate(rows):
   x=left+55+i*145;y=top+(1-s['token_accuracy']['mean'])*ploth;points.append(f'<circle cx="{x}" cy="{y:.1f}" r="7" fill="{colors[i%4]}"/><text x="{x-38}" y="300" font-size="12">{s["architecture"]}</text><text x="{x-18}" y="{y-12:.1f}" font-size="12">{s["token_accuracy"]["mean"]:.3f}</text>')
  svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><text x="90" y="22" font-size="16">{c["experiment_id"]}: token accuracy</text>{"".join(marks)}{"".join(points)}</svg>'
  (ROOT/'results/plots'/f"{c['experiment_id']}.svg").write_text(svg,encoding='utf-8')
 with (ROOT/'results/leaderboard/sequence_baselines.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records.values())
 print(f'Wrote {len(records)} model/experiment rows from preserved raw records.')
if __name__=='__main__':main()
