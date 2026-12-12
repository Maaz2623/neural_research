"""Evaluate date/value extraction and timestamp-memory behavior from rendered text."""
from __future__ import annotations

import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from architectures.experimental.temporal_validity_memory_v12 import TemporalValidityMemoryV12

SEEDS = [11003, 11027, 11047, 11057, 11071]
DATE_FORMATS = ["%Y-%m-%d", "%B %d, %Y", "%d %b %Y", "%m/%d/%Y"]
TEMPLATES = [
    "For {subject}, the {relation} was {value}; this became valid on {date}.",
    "The {relation} of {subject} changed to {value}, effective {date}.",
    "As of {date}, {subject}'s {relation} is {value}.",
    "{subject}: {relation} = {value} (valid from {date}).",
]
PATTERN = re.compile(
    r"^(?:For (?P<s1>[^,]+), the (?P<r1>[^ ]+) was (?P<v1>[^;]+); this became valid on (?P<d1>.+)\.|"
    r"The (?P<r2>[^ ]+) of (?P<s2>[^ ]+) changed to (?P<v2>[^,]+), effective (?P<d2>.+)\.|"
    r"As of (?P<d3>.+?), (?P<s3>[^']+)'s (?P<r3>[^ ]+) is (?P<v3>[^.]+)\.|"
    r"(?P<s4>[^:]+): (?P<r4>[^ ]+) = (?P<v4>[^ ]+) \(valid from (?P<d4>.+)\)\.)$"
)


def render(s, r, v, dt, rng):
    date = dt.strftime(rng.choice(DATE_FORMATS))
    return rng.choice(TEMPLATES).format(subject=s, relation=r, value=v, date=date)


def parse(text):
    m = PATTERN.match(text)
    if not m:
        return None
    g = m.groupdict()
    for i in range(1, 5):
        if g[f"s{i}"] is not None:
            subject, relation, value, ds = g[f"s{i}"], g[f"r{i}"], g[f"v{i}"], g[f"d{i}"]
            break
    else:
        return None
    parsed_date = None
    for fmt in DATE_FORMATS:
        try:
            parsed_date = datetime.strptime(ds, fmt).date().toordinal()
            break
        except ValueError:
            pass
    if parsed_date is None:
        return None
    return subject, relation, value, parsed_date


def trial(seed):
    rng = random.Random(seed)
    # Each key receives two chronologically ordered claims, but arrival order may be reversed.
    nkeys = 64
    records = []
    truth = {}
    for i in range(nkeys):
        subject, relation = f"item{i:02d}", "status"
        old, new = f"code{i:02d}a", f"code{i:02d}b"
        d0 = datetime(2020, 1, 1).date().fromordinal(737425 + rng.randrange(0, 1000))
        d1 = datetime.fromordinal(d0.toordinal() + 20 + rng.randrange(1, 200))
        records.append(render(subject, relation, old, d0, rng))
        records.append(render(subject, relation, new, d1, rng))
        # Randomize arrival order independently of validity time.
        if rng.random() < .5:
            records[-2:] = records[-2:][::-1]
        truth[(subject, relation)] = (new, d1.date().toordinal())
    rng.shuffle(records)
    # Add corruption: 10% of records have date text changed to an unparseable token.
    ncorrupt = int(.10 * len(records))
    corrupt_indices = set(rng.sample(range(len(records)), ncorrupt))
    for j in corrupt_indices:
        records[j] = re.sub(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|[A-Z][a-z]+ \d{1,2}, \d{4}|\d{1,2} [A-Z][a-z]{2} \d{4}", "unknown-date", records[j])
    parsed = [parse(x) for x in records]
    extracted = sum(p is not None for p in parsed)
    # The parser is tested on every uncorrupted record; invalid dates should fail closed.
    memory = TemporalValidityMemoryV12(1, nkeys, 1)
    lastwrite = {}
    for p in parsed:
        if p is None:
            continue
        s, r, v, valid_at = p
        i = int(s[4:])
        event = {"context": 0, "subject": i, "relation": 0, "kind": "write", "value": 0 if v.endswith("a") else 1, "valid_at": valid_at}
        memory.step(event)
        lastwrite[i] = event["value"]
    # Each key maps value index 0->old, 1->new; compare final retrieval with latest-valid truth.
    v12_correct = 0
    last_correct = 0
    for i in range(nkeys):
        got = memory.step({"context": 0, "subject": i, "relation": 0, "kind": "query"})
        v12_correct += got == 1
        last_correct += lastwrite.get(i, -1) == 1
    # Equal-time conflict policy: first accepted value persists, and is reported explicitly.
    eq = TemporalValidityMemoryV12(1, 1, 1)
    eq.step({"context": 0, "subject": 0, "relation": 0, "kind": "write", "value": 0, "valid_at": 100})
    eq.step({"context": 0, "subject": 0, "relation": 0, "kind": "write", "value": 1, "valid_at": 100})
    equal_time_kept_first = eq.step({"context": 0, "subject": 0, "relation": 0, "kind": "query"}) == 0
    return {"seed": seed, "parse_coverage": extracted / len(records), "corrupt_records": ncorrupt,
            "temporal_memory_accuracy": v12_correct / nkeys, "lastwrite_accuracy": last_correct / nkeys,
            "equal_time_conflict_kept_first": equal_time_kept_first, "state_bytes_estimate": memory.state_bytes_estimate()}


def main():
    start = time.perf_counter()
    runs = [trial(s) for s in SEEDS]
    fields = ["parse_coverage", "temporal_memory_accuracy", "lastwrite_accuracy"]
    summary = {k: {"mean": sum(x[k] for x in runs) / len(runs),
                   "sd": (sum((x[k] - sum(y[k] for y in runs) / len(runs)) ** 2 for x in runs) / (len(runs) - 1)) ** .5}
               for k in fields}
    result = {"experiment_id": "M03-TEXTUAL-VALIDITY-EXTRACTION-V01", "date": "2026-12-12",
              "hypothesis": "Explicit validity cues parsed from varied text let timestamp memory beat arrival-order last-write under reordered claims.",
              "limitations": ["Templated synthetic text; regex parser is hand-designed, not learned.", "Corruption is an unparseable-date fail-closed case, not adversarial but plausible wrong dates.", "No byte-GRU or language-loss comparison; this is a parser-to-memory gate only."],
              "seeds": SEEDS, "runs": runs, "summary": summary, "elapsed_seconds": time.perf_counter() - start}
    out = ROOT / "results/raw/M03-TEXTUAL-VALIDITY-EXTRACTION-V01_V01.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = ROOT / "experiments/milestone_03/M03-TEXTUAL-VALIDITY-EXTRACTION-V01_V01.md"
    report.write_text(f'''# M03 textual validity extraction V01\n\n- **Date:** 2026-12-12\n- **Question:** Can explicit freshness cues in varied rendered text be parsed and used to resolve arrival-order conflicts?\n- **Hypothesis:** Parsed validity dates let V1.2 choose the newest valid claim, while last-write follows arrival order.\n- **Method:** Five seeds; 64 keys per seed; two dated values per key; four sentence templates and four date formats; randomized arrival order; 10% dates corrupted into an unparseable token; equal-time conflicts checked separately. Parser is a fixed regex/date-format parser, not a trained model.\n- **Results:** parse coverage {summary['parse_coverage']['mean']:.3f} ± {summary['parse_coverage']['sd']:.3f}; V1.2 accuracy {summary['temporal_memory_accuracy']['mean']:.3f} ± {summary['temporal_memory_accuracy']['sd']:.3f}; last-write accuracy {summary['lastwrite_accuracy']['mean']:.3f} ± {summary['lastwrite_accuracy']['sd']:.3f}.\n- **Interpretation:** This measures extraction-to-register behavior on controlled templated text. It does not establish general natural-language date understanding, robustness to plausible false dates, or language generation.\n- **Limitations:** No byte-GRU/replay control or language-loss measure; corruption is detectable format damage rather than an incorrect but well-formed date.\n- **Decision:** Treat as a parser-to-memory feasibility gate only. Next test must include plausible timestamp misinformation and free-form answer generation against a learned byte baseline.\n- **Raw data:** `results/raw/M03-TEXTUAL-VALIDITY-EXTRACTION-V01_V01.json`\n''', encoding="utf-8")
    print(json.dumps({"raw": str(out), "report": str(report), "summary": summary, "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
