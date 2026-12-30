"""Score an entire recording against local, speaker-label-free plain text.

This evaluation never trains, edits a manifest, prints text or reads a test
split implicitly. Pass the original draft first and optional proposals second.
"""

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    lower = "".join(ch.lower() for ch in text if ch.isalnum())
    return unicodedata.normalize("NFC", "".join(ch for ch in lower if ch.isalnum()))


def distance(reference, text):
    """Unit-cost Levenshtein distance using Myers' bit-vector recurrence."""
    if not reference:
        return len(text)
    match = {}
    for i, ch in enumerate(reference):
        match[ch] = match.get(ch, 0) | (1 << i)
    high = 1 << (len(reference) - 1)
    mask = (high << 1) - 1
    positive, negative = mask, 0
    score = len(reference)
    for ch in text:
        equal = match.get(ch, 0)
        xv = equal | negative
        xh = (((equal & positive) + positive) ^ positive) | equal
        hp = negative | ~(xh | positive)
        hn = positive & xh
        score += bool(hp & high) - bool(hn & high)
        hp = (hp << 1) | 1
        hn <<= 1
        positive = (hn | ~(xv | hp)) & mask
        negative = hp & xv
    return score


def load(path):
    rows = {}
    previous = 0
    digests = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) for k in ("id", "sha256", "text")
        ):
            raise ValueError("expected a draft with id, sha256 and text")
        start, duration = row.get("start"), row.get("duration")
        if not (
            all(type(v) in (float, int) and math.isfinite(v) for v in (start, duration))
            and start >= 0
            and start + 1e-6 >= previous
            and 0.25 <= duration <= 15
        ):
            raise ValueError("invalid timing or overlapping cuts")
        key = unicodedata.normalize("NFC", row["id"].strip())
        if not key or key in rows:
            raise ValueError("invalid or duplicate id")
        if not re.fullmatch("[a-fA-F0-9]{64}", row["sha256"]):
            raise ValueError("invalid recording digest")
        previous = start + duration
        digests.add(row["sha256"].lower())
        rows[key] = normalize(row["text"])
    if len(digests) != 1:
        raise ValueError("expected one recording")
    return rows, digests.pop()


def score(reference, rows):
    text = "".join(rows.values())
    errors = distance(reference, text)
    return {
        "cuts": len(rows),
        "characters": len(text),
        "errors": errors,
        "cer_percent": round(100 * errors / len(reference), 4),
    }


def check_proposal(original, digest, proposal, other):
    if other != digest or [i for i in proposal if i in original] != list(original):
        raise ValueError("recording changed or cuts were dropped or reordered")
    if any(words not in proposal[i] for i, words in original.items()):
        raise ValueError("proposal removed original characters")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--recovered", type=Path)
    args = parser.parse_args()
    ref = normalize(args.reference.read_text(encoding="utf-8-sig"))
    if not ref:
        parser.error("empty normalized reference")
    try:
        original, digest = load(args.draft)
        if args.recovered:
            proposal, other = load(args.recovered)
            check_proposal(original, digest, proposal, other)
    except ValueError as exc:
        parser.error(str(exc))
    report = {"reference_characters": len(ref), "draft": score(ref, original)}
    if args.recovered:
        report["recovered"] = score(ref, proposal)
        report["inserted_cuts"] = len(proposal) - len(original)
        report["extended_cuts"] = sum(
            words != proposal[i] for i, words in original.items()
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
