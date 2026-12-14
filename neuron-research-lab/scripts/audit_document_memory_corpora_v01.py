"""Reproducible data-readiness scan for a natural-document memory bridge.

This is corpus structure analysis only. The Alice quote/name heuristic is a
coverage proxy, not a speaker parser and must not be read as extraction
precision or benchmark accuracy.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def shakespeare():
    text = (ROOT / "datasets/generated/tiny_shakespeare_byte/tiny_shakespeare.txt").read_text(encoding="utf-8")
    # Speaker labels occupy their own line; match that exact source convention
    # so narrative lines containing colons are not counted as characters.
    pattern = re.compile(r"^\s*([A-Z][A-Za-z0-9 .'-]{1,30}):\s*$")

    def labels(part):
        lines = part.splitlines()
        found = []
        for i, line in enumerate(lines):
            match = pattern.match(line)
            if not match or not all(token[:1].isupper() for token in match.group(1).split()):
                continue
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and not pattern.match(lines[j]) and lines[j].strip():
                found.append(match.group(1))
        return found

    rows = labels(text)
    out = {"characters": len(text), "tagged_total": len(rows), "splits": {}}
    for fraction in (0.8, 0.9):
        cut = int(len(text) * fraction)
        train = labels(text[:cut])
        test = labels(text[cut:])
        train_speakers = set(train)
        known_rows = sum(speaker in train_speakers for speaker in test)
        out["splits"][str(fraction)] = {
            "train_characters": cut,
            "test_characters": len(text) - cut,
            "train_tagged_lines": len(train),
            "test_tagged_lines": len(test),
            "test_lines_with_speaker_seen_in_train": known_rows,
            "test_known_speaker_line_fraction": known_rows / max(1, len(test)),
            "train_speaker_types": len(train_speakers),
            "test_speaker_types": len(set(test)),
            "test_speaker_types_seen_in_train": len(set(test) & train_speakers),
        }
    return out


def alice():
    text = (ROOT / "datasets/generated/alice_byte/alice.txt").read_text(encoding="utf-8")
    n = len(text)
    train_end, valid_end = int(n * .8), int(n * .9)
    train, validation, test = text[:train_end], text[train_end:valid_end], text[valid_end:]
    # Crude candidate list: repeated capitalized words in train, excluding a
    # hand-listed set of obvious sentence-initial/common words.
    stop = set("The And But She He They You What When There Then Alice Chapter Would This That It As In On At After Once Her His Now So If Why Well Come However For Who Let Yes Off Not".split())
    counts = Counter(re.findall(r"\b[A-Z][a-z]{2,}\b", train))
    candidates = {word for word, count in counts.items() if count >= 8 and word not in stop}
    split_rows = {}
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        quotes = list(re.finditer("“([^”]{8,400})”", part))
        unique_name_window = 0
        ambiguous_name_window = 0
        for quote in quotes:
            window = part[max(0, quote.start() - 110):min(len(part), quote.end() + 110)]
            hits = sum(bool(re.search(r"\b" + re.escape(candidate) + r"\b", window)) for candidate in candidates)
            unique_name_window += hits == 1
            ambiguous_name_window += hits > 1
        split_rows[name] = {
            "characters": len(part),
            "curly_quoted_spans_8_to_400_chars": len(quotes),
            "spans_with_exactly_one_candidate_name_in_110_char_window": unique_name_window,
            "spans_with_multiple_candidate_names_in_window": ambiguous_name_window,
        }
    return {"characters": n, "split_fractions": [0.8, 0.1, 0.1], "candidate_name_count": len(candidates), "splits": split_rows}


if __name__ == "__main__":
    import json
    print(json.dumps({"tiny_shakespeare": shakespeare(), "alice": alice()}, indent=2))
