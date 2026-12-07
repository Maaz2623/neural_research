"""Generate the saved SVG comparison for the M08 collapsed-bank run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw/M08-COLLAPSED-LIKELIHOOD-BANK-V01_20261204_165413.json"
OUT = ROOT / "results/plots/M08-COLLAPSED-LIKELIHOOD-BANK-V01_20261204.svg"
d = json.loads(RAW.read_text(encoding="utf-8"))
conditions = list(d["summary"])
methods = [
    ("top2_window_512_128", "Window 512/128", "#3978a8"),
    ("full_exact_bank_995", "Full exact bank", "#e39a37"),
    ("top2_pruned_6", "Pruned M6", "#55a66b"),
    ("collapsed_bank_995", "Collapsed .995", "#bb5262"),
]
W, H = 1120, 700
parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         '<rect width="100%" height="100%" fill="#fbfaf7"/>',
         '<style>text{font-family:Arial,sans-serif;fill:#242729}.small{font-size:12px}.label{font-size:13px}.title{font-size:23px;font-weight:700}.sub{font-size:14px;fill:#555}</style>',
         '<text x="45" y="42" class="title">Collapsed likelihood bank: compact state, weaker recovery</text>',
         '<text x="45" y="67" class="sub">Checkpoint 1,536 (512 events after shift); six off-grid conditions; mean of 10 fresh seeds</text>']
# Main grouped accuracy chart.
x0, y0, cw, ch = 82, 115, 990, 350
lo, hi = 55, 85
Y = lambda v: y0 + ch - (v-lo)/(hi-lo)*ch
for tick in range(lo, hi+1, 5):
    yy = Y(tick)
    parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+cw}" y2="{yy:.1f}" stroke="#d9d8d2"/>')
    parts.append(f'<text x="{x0-12}" y="{yy+4:.1f}" text-anchor="end" class="small">{tick}%</text>')
groupw = cw/len(conditions)
barw = 24
for ci, cond in enumerate(conditions):
    center = x0 + groupw*(ci+.5)
    for mi, (method, name, color) in enumerate(methods):
        val = d["summary"][cond][method]["1536"]["accuracy"]["mean"]*100
        bx = center - (len(methods)*barw+18)/2 + mi*(barw+6)
        by = Y(val)
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{barw}" height="{y0+ch-by:.1f}" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{bx+barw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" class="small">{val:.1f}</text>')
    label = cond.replace("__", " / ").replace("zipf_alpha_1_5", "Zipf 1.5").replace("uniform", "Uniform").replace("_off_grid", "")
    parts.append(f'<text x="{center:.1f}" y="{y0+ch+22}" text-anchor="middle" class="small">{label}</text>')
parts.append(f'<text x="24" y="{y0+ch/2}" transform="rotate(-90 24 {y0+ch/2})" text-anchor="middle" class="label">All-key accuracy</text>')
# Legend.
lx, ly = 90, 510
for i, (_, label, color) in enumerate(methods):
    x = lx + i*235
    parts.append(f'<rect x="{x}" y="{ly-13}" width="15" height="15" fill="{color}" rx="2"/><text x="{x+22}" y="{ly}" class="label">{label}</text>')
# Resource comparison bars (time and state normalized to corresponding maxima).
parts.append('<text x="82" y="558" class="label" font-weight="700">Resource comparison (episode runtime and estimated state)</text>')
resource_methods = ["top2_frozen", "top2_window_512_128", "full_exact_bank_995", "top2_pruned_6", "collapsed_bank_995"]
labels = ["Frozen top-2", "Window", "Full bank", "Pruned M6", "Collapsed .995"]
maxms = max(sum(d["summary"][c][m]["median_seconds_per_episode"] for c in conditions)/len(conditions)*1000 for m in resource_methods)
maxb = max(sum(d["summary"][c][m]["state_bytes_mean"] for c in conditions)/len(conditions) for m in resource_methods)
for i, (m, label) in enumerate(zip(resource_methods, labels)):
    yy = 590 + i*20
    ms = sum(d["summary"][c][m]["median_seconds_per_episode"] for c in conditions)/len(conditions)*1000
    b = sum(d["summary"][c][m]["state_bytes_mean"] for c in conditions)/len(conditions)
    parts.append(f'<text x="82" y="{yy+11}" class="small">{label}</text>')
    parts.append(f'<rect x="210" y="{yy}" width="{ms/maxms*350:.1f}" height="12" fill="#577e9e"/><text x="{218+ms/maxms*350:.1f}" y="{yy+11}" class="small">{ms:.1f} ms</text>')
    parts.append(f'<rect x="620" y="{yy}" width="{b/maxb*320:.1f}" height="12" fill="#8b759d"/><text x="{628+b/maxb*320:.1f}" y="{yy+11}" class="small">{b:,.0f} B</text>')
parts.append('<text x="210" y="686" class="small">Runtime</text><text x="620" y="686" class="small">State estimate</text>')
parts.append('</svg>')
OUT.write_text("\n".join(parts), encoding="utf-8")
print(OUT)
