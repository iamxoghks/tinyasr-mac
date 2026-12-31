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


def read_manifest(path):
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
            all(type(v) in (float, int) and abs(v) < 1e10 and math.isfinite(v) for v in (start, duration))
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
        rows[key] = row
    if len(digests) != 1:
        raise ValueError("expected one recording")
    return rows, digests.pop()


def percent(text):
    return text.replace("%", "퍼센트").replace("％", "퍼센트")


def normalized_rows(rows, convert=None):
    return {
        k: normalize(convert(v["text"]) if convert else v["text"])
        for k, v in rows.items()
    }


def load(path):
    rows, digest = read_manifest(path)
    return normalized_rows(rows), digest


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
    parser.add_argument("--reference", type=Path, help="local plain-text CER reference")
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--recovered", type=Path)
    parser.add_argument("--events", type=Path, help="local time-coded cues and optional listening judgments")
    parser.add_argument("--spoken-units", action="store_true", help="also score CER with the percent sign read aloud")
    args = parser.parse_args()
    if not (args.reference or args.events):
        parser.error("supply --reference or --events")
    if args.spoken_units and not args.reference:
        parser.error("--spoken-units requires --reference")
    try:
        draft, digest = read_manifest(args.draft)
        original = normalized_rows(draft)
        recovered = None
        report = {}
        if args.recovered:
            recovered, other = read_manifest(args.recovered)
            proposal = normalized_rows(recovered)
            check_proposal(original, digest, proposal, other)
            report["inserted_cuts"] = len(proposal) - len(original)
            report["extended_cuts"] = sum(
                words != proposal[i] for i, words in original.items()
            )
        if args.reference:
            text = args.reference.read_text(encoding="utf-8-sig")
            ref = normalize(text)
            if not ref:
                parser.error("empty normalized reference")
            report["reference_characters"] = len(ref)
            report["draft"] = score(ref, original)
            if recovered is not None:
                report["recovered"] = score(ref, proposal)
            if args.spoken_units:
                spoken = normalize(percent(text))
                units = {"reference_characters": len(spoken)}
                units["draft"] = score(spoken, normalized_rows(draft, percent))
                if recovered is not None:
                    units["recovered"] = score(spoken, normalized_rows(recovered, percent))
                report["spoken_units"] = units
        if args.events:
            if __package__:
                from .score_events import evaluate
            else:
                from score_events import evaluate
            report["events"] = evaluate(args.events, digest, draft, recovered)
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
