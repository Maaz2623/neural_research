import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/raw/M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V02_V01.json'
OUT=ROOT/'results/plots/M03-TWO-HYPOTHESIS-PRIOR-SHIFT-V02_V01.svg'
SCENARIOS=['low_revision_independent_noise','base_revision_independent_noise','high_revision_independent_noise','base_revision_recurring_noise']
LABELS=['Low change\nindependent noise','Base change\nindependent noise','High change\nindependent noise','Base change\nrecurring noise']
MODELS=['last_write','edrn_v04_hard','brn_v06_rate_matched','v07_fixed_prior','v07_rate_matched']
NAMES=['Last write','EDRN V0.4','BRN V0.6 matched','V0.7 fixed','V0.7 matched']
COLORS=['#7a8795','#c17a45','#2878a5','#8d70b0','#4b9b78']
d=json.loads(DATA.read_text(encoding='utf-8'))
W,H=1180,610; left,right=85,1145; top,bottom=70,480; panel=500; gap=95
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">', '<rect width="100%" height="100%" fill="#fff"/>', '<style>text{font-family:Arial,sans-serif;fill:#24313a}.small{font-size:12px}.axis{font-size:14px}.title{font-size:19px;font-weight:bold}</style>']
parts.append('<text x="85" y="30" class="title">M03 V0.7 prior shift: accuracy and Brier score</text>')
panels=[('accuracy','Accuracy',0.,1.),('brier','Multiclass Brier (lower is better)',0.,1.7)]
for pi,(metric,title,ymin,ymax) in enumerate(panels):
    x0=left+pi*(panel+gap); x1=x0+panel
    parts.append(f'<text x="{x0}" y="58" class="axis" font-weight="bold">{title}</text>')
    for t in range(6):
        val=ymin+(ymax-ymin)*t/5; y=bottom-(val-ymin)/(ymax-ymin)*(bottom-top)
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e5e9ec"/>')
        parts.append(f'<text x="{x0-10}" y="{y+4:.1f}" text-anchor="end" class="small">{val:.1f}</text>')
    groupw=(panel-24)/len(SCENARIOS); barw=groupw/(len(MODELS)+1)
    for si,sc in enumerate(SCENARIOS):
        gx=x0+12+si*groupw
        for mi,(model,color) in enumerate(zip(MODELS,COLORS)):
            stat=d['summary'][sc][model]['all'][metric];v=stat['mean'];sd=stat['sd']
            bh=(v-ymin)/(ymax-ymin)*(bottom-top);bx=gx+(mi+.5)*barw;by=bottom-bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{barw*.72:.1f}" height="{bh:.1f}" fill="{color}"/>')
            ey=bottom-min(ymax,max(ymin,v+sd)-ymin)/(ymax-ymin)*(bottom-top);ey2=bottom-min(ymax,max(ymin,v-sd)-ymin)/(ymax-ymin)*(bottom-top)
            parts.append(f'<line x1="{bx+barw*.36:.1f}" y1="{ey:.1f}" x2="{bx+barw*.36:.1f}" y2="{ey2:.1f}" stroke="#24313a" stroke-width="1.2"/>')
        label=LABELS[si].split('\n');cx=gx+groupw/2
        for li,line in enumerate(label):parts.append(f'<text x="{cx:.1f}" y="{bottom+22+li*15}" text-anchor="middle" class="small">{line}</text>')
for i,(name,color) in enumerate(zip(NAMES,COLORS)):
    x=95+(i%3)*270;y=555+(i//3)*24
    parts.append(f'<rect x="{x}" y="{y-12}" width="14" height="14" fill="{color}"/><text x="{x+21}" y="{y}" class="small">{name}</text>')
parts.append('<text x="85" y="598" class="small">Bars show mean ± SD across five seeds; metrics average late stages 4–6 within each seed.</text>')
parts.append('</svg>');OUT.write_text('\n'.join(parts),encoding='utf-8');print(OUT)
