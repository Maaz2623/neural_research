"""Test frozen textual parser generalization and well-formed false-date sensitivity."""
from __future__ import annotations
import json, random, re, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12
from scripts.run_m03_textual_validity_extraction_v03 import parse, SEEDS

HELD_OUT = [
    "item{n} now carries status code{n}b, in force beginning {date}.",
    "The status for item{n} has been code{n}b since {date}.",
    "Starting {date}, set item{n}'s status to code{n}b.",
]

def trial(seed):
    rng = random.Random(seed)
    n = 64
    unseen = []
    for i in range(n):
        dt = datetime(2024, 1, 1).date().fromordinal(738886 + i)
        unseen.append(rng.choice(HELD_OUT).format(n=f"{i:02d}", date=dt.strftime("%B %d, %Y")))
    unseen_parse = sum(parse(x) is not None for x in unseen) / n
    rows = []
    for i in range(n):
        old_t = 738000 + i
        new_t = old_t + 100
        # Claim payloads are the same; only a plausible but false validity date is injected.
        order = [(0, old_t), (1, new_t)]
        if rng.random() < .5: order.reverse()
        mem = TemporalValidityMemoryV12(1, 1, 1)
        for val, t in order:
            mem.step({"context":0,"subject":0,"relation":0,"kind":"write","value":val,"valid_at":t})
        clean = mem.step({"context":0,"subject":0,"relation":0,"kind":"query"}) == 1
        # Inject a date 10 years in the future onto the older value, mimicking a well-formed false claim.
        bad = TemporalValidityMemoryV12(1, 1, 1)
        bad_events = [(0, old_t + 3650), (1, new_t)]
        rng.shuffle(bad_events)
        for val, t in bad_events:
            bad.step({"context":0,"subject":0,"relation":0,"kind":"write","value":val,"valid_at":t})
        attacked = bad.step({"context":0,"subject":0,"relation":0,"kind":"query"}) == 1
        rows.append((clean, attacked))
    return {"seed":seed,"heldout_template_parse_coverage":unseen_parse,
            "truthful_timestamp_accuracy":sum(x[0] for x in rows)/n,
            "false_future_date_accuracy":sum(x[1] for x in rows)/n,
            "attack_flip_rate":sum(a and not b for a,b in rows)/n}

def main():
    start=time.perf_counter(); runs=[trial(s) for s in SEEDS]
    keys=["heldout_template_parse_coverage","truthful_timestamp_accuracy","false_future_date_accuracy","attack_flip_rate"]
    summary={k:{"mean":sum(x[k] for x in runs)/len(runs),"sd":(sum((x[k]-sum(y[k] for y in runs)/len(runs))**2 for x in runs)/(len(runs)-1))**.5} for k in keys}
    result={"experiment_id":"M03-TEMPORAL-CUE-ADVERSARIAL-V01","seeds":SEEDS,"runs":runs,"summary":summary,
      "design":"Frozen V03 parser evaluated on three held-out phrasings; direct register test compares truthful timestamps with a plausible false date 10 years in the future attached to the older value.",
      "interpretation":"This is a falsification probe. The direct memory arm isolates timestamp-register behavior; held-out template probe measures frozen parser coverage. Synthetic inputs only.",
      "elapsed_seconds":time.perf_counter()-start}
    raw=ROOT/"results/raw/M03-TEMPORAL-CUE-ADVERSARIAL-V01_V01.json"; raw.write_text(json.dumps(result,indent=2),encoding="utf-8")
    report=ROOT/"experiments/milestone_03/M03-TEMPORAL-CUE-ADVERSARIAL-V01_V01.md"
    report.write_text(f'''# M03 temporal cue adversarial test V01\n\n- **Question:** Does the frozen text parser generalize to held-out wording, and can the timestamp register resist a plausible false date?\n- **Method:** Five seeds; 64 synthetic claims each; three held-out sentence forms; direct register test compares the correct newest date with an older fact assigned a well-formed date ten years in the future.\n- **Results:** held-out parser coverage {summary['heldout_template_parse_coverage']['mean']:.3f} ± {summary['heldout_template_parse_coverage']['sd']:.3f}; truthful timestamp accuracy {summary['truthful_timestamp_accuracy']['mean']:.3f} ± {summary['truthful_timestamp_accuracy']['sd']:.3f}; false-future-date accuracy {summary['false_future_date_accuracy']['mean']:.3f} ± {summary['false_future_date_accuracy']['sd']:.3f}; attack-induced flip rate {summary['attack_flip_rate']['mean']:.3f} ± {summary['attack_flip_rate']['sd']:.3f}.\n- **Decision:** A failure on held-out wording or false dates limits V1.2 to a trusted-structured-metadata register. No language-model progress credit.\n- **Limitations:** Synthetic strings; adversary knows the mechanism; no probabilistic timestamp verification or answer generation.\n- **Raw:** `results/raw/M03-TEMPORAL-CUE-ADVERSARIAL-V01_V01.json`\n''',encoding="utf-8")
    print(json.dumps({"summary":summary,"raw":str(raw),"report":str(report)},indent=2))

if __name__=="__main__": main()
