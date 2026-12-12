"""Plot ten-seed text-mediated exact-answer results across two fresh blocks."""
import json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
all_runs=[]
for v in ('02','03'):
 d=json.loads((ROOT/f'results/raw/M03-SGTM-NEURAL-TEXT-INTERFACE-V{v}_V02.json').read_text(encoding='utf-8'))
 all_runs.extend(d['runs'])
names=['last_write','temporal_v12_skip_missing','edrn_v11','sgtm_v02']
labels=['Last-write','TVM V1.2*','EDRN V1.1','SGTM V0.2'];colors=['#8995a3','#4c78a8','#f2a541','#27866e']
vals={n:[next(x['answer_exact_accuracy'] for x in r['models'] if x['model']==n) for r in all_runs] for n in names}
W,H=880,470;left,top,cw,ch=90,90,700,270
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="470" viewBox="0 0 880 470">','<rect width="100%" height="100%" fill="#fff"/>',
'<text x="38" y="40" font-family="Arial,sans-serif" font-size="23" font-weight="bold" fill="#17212b">SGTM text-mediated exact answer results</text>',
'<text x="38" y="66" font-family="Arial,sans-serif" font-size="14" fill="#526273">10 independent parser/data seeds across two blocks · held-out generated wording</text>']
for t in (0,.2,.4,.6,.8,1):
 y=top+ch*(1-t);svg += [f'<line x1="{left}" y1="{y:.1f}" x2="{left+cw}" y2="{y:.1f}" stroke="#dce2e8"/>',f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="12" fill="#526273">{t:.1f}</text>']
barw=108;gap=55;start=left+22
for i,n in enumerate(names):
 mean=statistics.mean(vals[n]);sd=statistics.stdev(vals[n]);x=start+i*(barw+gap);h=mean*ch;y=top+ch-h;color=colors[i]
 svg.append(f'<rect x="{x}" y="{y:.1f}" width="{barw}" height="{h:.1f}" rx="4" fill="{color}"/>')
 err=sd*ch;mid=x+barw/2
 svg += [f'<line x1="{mid}" y1="{y-err:.1f}" x2="{mid}" y2="{y+err:.1f}" stroke="#23303d" stroke-width="2"/>',f'<line x1="{mid-9}" y1="{y-err:.1f}" x2="{mid+9}" y2="{y-err:.1f}" stroke="#23303d" stroke-width="2"/>',f'<line x1="{mid-9}" y1="{y+err:.1f}" x2="{mid+9}" y2="{y+err:.1f}" stroke="#23303d" stroke-width="2"/>',f'<text x="{mid}" y="{y-err-9:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="14" font-weight="bold" fill="#17212b">{mean:.3f} ± {sd:.3f}</text>',f'<text x="{mid}" y="{top+ch+24}" text-anchor="middle" font-family="Arial,sans-serif" font-size="13" fill="#253342">{labels[i]}</text>']
svg.append(f'<text x="38" y="{H-35}" font-family="Arial,sans-serif" font-size="12" fill="#526273">Answer is exact retrieved value text; no neural byte decoder. *TVM V1.2 is fail-closed on missing dates.</text>')
svg.append('</svg>')
out=ROOT/'results/plots/M03-SGTM-NEURAL-TEXT-INTERFACE-V02_V02.svg';out.write_text('\n'.join(svg),encoding='utf-8');print(out)
