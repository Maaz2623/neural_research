"""Controlled BRN-style raw-value payload retrieval screen (no neural parser)."""
from __future__ import annotations
import json, random, re, statistics, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SEEDS = [73101, 73107, 73113, 73119, 73129]
SLOTS = 48
TRAIN_VALUES = [f"{a}-{b}" for a in ("amber", "brisk", "cedar", "distant") for b in ("fox", "harbor", "orbit", "willow")]
TEST_VALUES = [f"{a}-{b}" for a in ("amber", "brisk", "cedar", "distant") for b in ("comet", "meadow", "signal", "velvet")]
TEMPLATES = ["record {slot} stores value={value}", "for key {slot}, the registered item is {value}", "entry {slot} :: payload [{value}]"]
PATTERNS = [re.compile(r"record (\d+) stores value=(.+)$"), re.compile(r"for key (\d+), the registered item is (.+)$"), re.compile(r"entry (\d+) :: payload \[(.+)\]$")]

def parse(text):
    for pattern in PATTERNS:
        match = pattern.fullmatch(text)
        if match:
            return int(match.group(1)), match.group(2).encode("utf-8")
    return None

class PayloadBRN:
    """Minimal relational register: key=(context,entity,relation), value=raw bytes."""
    def __init__(self, require_confirmation=False):
        self.state = {}
        self.pending = {}
        self.confirm = require_confirmation
    def observe(self, key, payload):
        if not self.confirm or key not in self.state or self.state[key] == payload:
            self.state[key] = payload; self.pending.pop(key, None); return
        if self.pending.get(key) == payload:
            self.state[key] = payload; self.pending.pop(key, None)
        else:
            self.pending[key] = payload
    def query(self, key): return self.state.get(key)
    def state_bytes(self): return sum(len(k) + len(v) for k,v in self.state.items()) + sum(len(k)+len(v) for k,v in self.pending.items())

def run_seed(seed):
    rng=random.Random(seed); truth=[rng.choice(TRAIN_VALUES) for _ in range(SLOTS)]
    # Half the slots receive unseen combinations only at test; values are not in the ID decoder vocabulary.
    held={i for i in range(SLOTS) if i%2==1}
    for i in held: truth[i]=rng.choice(TEST_VALUES)
    docs=[]; gold=[]
    for _ in range(5):
        order=list(range(SLOTS)); rng.shuffle(order)
        for k in order:
            template=rng.randrange(len(TEMPLATES)); docs.append(TEMPLATES[template].format(slot=k,value=truth[k])); gold.append((k,truth[k].encode()))
    # 20% revisions, each supported twice; 10% isolated false reports on otherwise stable keys.
    rev=set(rng.sample(range(SLOTS), SLOTS//5)); noise=set(rng.sample([k for k in range(SLOTS) if k not in rev], SLOTS//10))
    for k in rev:
        v=rng.choice(TEST_VALUES if k in held else TRAIN_VALUES); truth[k]=v
        for _ in range(2):
            template=rng.randrange(3);docs.append(TEMPLATES[template].format(slot=k,value=v));gold.append((k,v.encode()))
    for k in noise:
        v=rng.choice(TEST_VALUES if k in held else TRAIN_VALUES);v=(v+"-noise").encode()
        template=rng.randrange(3);docs.append(TEMPLATES[template].format(slot=k,value=v.decode()));gold.append((k,v))
    plain=PayloadBRN(False);confirmed=PayloadBRN(True); parsed=0
    for text,(k,v) in zip(docs,gold):
        result=parse(text)
        if result is None: continue
        parsed+=int(result==(k,v));pk,pv=result;plain.observe((0,pk,0),pv);confirmed.observe((0,pk,0),pv)
    rows=[]
    vocab={v:i for i,v in enumerate(TRAIN_VALUES)}
    for k,v in enumerate(truth):
        key=(0,k,0);p=plain.query(key);c=confirmed.query(key);target=v.encode()
        rows.append({"seed":seed,"slot":k,"split":"compositional_unseen" if k in held else "seen","plain_exact":p==target,"confirmed_exact":c==target,"id_exact":(TRAIN_VALUES[vocab[v]].encode()==target) if v in vocab else False,"payload_present":p is not None,"target_bytes":len(target)})
    return {"seed":seed,"parser_exact":parsed/len(docs),"documents":len(docs),"slots":rows,"plain_state_bytes":plain.state_bytes(),"confirmed_state_bytes":confirmed.state_bytes()}

def main():
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S'); exp='M13-BRN-BYTE-PAYLOAD-V01'; runs=[run_seed(s) for s in SEEDS]
    rows=[r for run in runs for r in run['slots']]
    summary={}
    for split in ('seen','compositional_unseen'):
        rr=[r for r in rows if r['split']==split]; summary[split]={}
        for metric in ('plain_exact','confirmed_exact','id_exact','payload_present'):
            per=[]
            for seed in SEEDS:
                sr=[r[metric] for r in rr if r['seed']==seed];per.append(sum(sr)/len(sr))
            summary[split][metric]={"mean":statistics.mean(per),"sd":statistics.stdev(per),"per_seed":per}
    raw={"experiment_id":exp,"timestamp":stamp,"hypothesis":"Raw-byte payload memory can preserve unseen spellings that fixed categorical IDs cannot; confirmation may reject isolated false writes.","status":"controlled synthetic screen; parser is template-matched regex, not learned natural-language parsing","seeds":SEEDS,"config":{"slots":SLOTS,"train_value_count":len(TRAIN_VALUES),"unseen_compositional_values":len(TEST_VALUES),"revisions":SLOTS//5,"isolated_noise":SLOTS//10,"templates":TEMPLATES},"runs":runs,"summary":summary}
    rawp=ROOT/'results/raw'/f'{exp}_{stamp}.json';rawp.write_text(json.dumps(raw,indent=2),encoding='utf-8')
    lines=[f'# {exp}', '',f'- Timestamp: {stamp}; paired seeds: {SEEDS}.','- Question: does a BRN-style memory that stores literal observed value bytes support unseen compositional spellings better than a fixed categorical ID readout?','- Data: 48 relation slots/seed, 16 training spellings and 16 unseen combinations; three templated fact forms; 20% two-confirmation revisions and 10% isolated conflicting writes.','- Parser: hand-written template-matched regex. This isolates storage/retrieval and is not evidence for learned text parsing.','- No answer decoder was trained: output is exact memory payload retrieval. Treat as a memory-interface diagnostic, not language generation.','', '## Results (mean ± SD across five seed-level rates)','', '| Split | Fixed-ID exact | Raw payload, last-write | Raw payload, confirmation | Payload present |','|---|---:|---:|---:|---:|']
    for split,label in [('seen','Seen spelling'),('compositional_unseen','Unseen combinations')]:
        s=summary[split];lines.append(f"| {label} | {s['id_exact']['mean']*100:.1f} ± {s['id_exact']['sd']*100:.1f}% | {s['plain_exact']['mean']*100:.1f} ± {s['plain_exact']['sd']*100:.1f}% | {s['confirmed_exact']['mean']*100:.1f} ± {s['confirmed_exact']['sd']*100:.1f}% | {s['payload_present']['mean']*100:.1f} ± {s['payload_present']['sd']*100:.1f}% |")
    lines += ['', '## Parser and memory state', '',f"Regex extraction exactness averaged {statistics.mean(r['parser_exact'] for r in runs)*100:.1f}% across generated documents. Last-write state averaged {statistics.mean(r['plain_state_bytes'] for r in runs):.0f} estimated payload bytes; confirmation state averaged {statistics.mean(r['confirmed_state_bytes'] for r in runs):.0f}.",'','## Interpretation and limits','','A successful unseen-spelling result would show only that literal payload retention removes the fixed-ID spelling ceiling when slot parsing succeeds. The regex sees the exact generated template family; there is no learned parser, open text, neural decoder, or language-model objective. Confirmation behavior trades revision responsiveness against one-off noise. Do not count this as a language-model milestone.', '', '## Reproduction', '', 'Run `.venv\\Scripts\\python.exe scripts\\run_m13_brn_byte_payload_v01.py`.', '']
    report=ROOT/'experiments/milestone_08'/f'{exp}_{stamp}.md';report.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'report':str(report),'raw':str(rawp),'summary':summary,'parser_exact_mean':statistics.mean(r['parser_exact'] for r in runs)},indent=2))
if __name__=='__main__':main()
