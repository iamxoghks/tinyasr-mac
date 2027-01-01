"""Evaluate local, time-bounded spoken cues and individually audited additions.

This measures phrase presence in overlapping cuts, not precise word timing,
speaker identity, or the correctness of the words surrounding a phrase.
"""

import json
import math
import re
import unicodedata
from collections import Counter

KINDS = ("short", "turn", "sentence", "term", "number")
VERDICTS = ("correct", "partial", "false", "uncertain")


def finite(x):
    return type(x) in (int, float) and abs(x) < 1e10 and math.isfinite(x)


def parse_events(path, digest):
    entries = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not entries or not all(isinstance(row, dict) for row in entries):
        raise ValueError("expected JSONL recording header and annotations")
    header, *entries = entries
    length = header.get("duration")
    if (
        header.get("kind") != "recording"
        or header.get("sha256") != digest
        or not finite(length)
        or length <= 0
        or not entries
    ):
        raise ValueError("check recording digest, duration and annotations")
    seen, cues, additions = set(), [], {}
    for i, row in enumerate(entries, 2):
        kind, key = row.get("kind"), row.get("id")
        t, d, text = row.get("start"), row.get("duration"), row.get("text")
        if not (
            isinstance(key, str)
            and key.strip()
            and finite(t)
            and finite(d)
            and t >= 0
            and d > 0
            and t + d <= length + 1e-6
            and isinstance(text, str)
            and any(c.isalnum() for c in text)
        ):
            raise ValueError(f"invalid annotation {i}")
        key = unicodedata.normalize("NFC", key.strip())
        if key in seen:
            raise ValueError(f"duplicate annotation id at entry {i}")
        seen.add(key)
        variants = row.get("also", [])
        if not (
            isinstance(variants, list) and len(variants) <= 8
            and all(isinstance(v, str) and any(c.isalnum() for c in v) for v in variants)
            and (not variants or kind == "number")
        ):
            raise ValueError(f"invalid number variants at entry {i}")
        if kind == "addition" and row.get("verdict") in VERDICTS:
            additions[key] = row
        elif kind in KINDS and (kind != "short" or d <= 2):
            cues.append(row)
        else:
            raise ValueError(f"invalid annotation kind, verdict or length at entry {i}")
    return length, cues, additions


def clean(text):
    text = unicodedata.normalize("NFC", text).lower().replace("−", "-")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return re.sub(r"[^\w.%+\-]|_", " ", text).strip()


def pattern(cue):
    def phrase(text):
        return r"\s*".join(re.escape(p) for p in clean(text).split())

    term = phrase(cue["text"])
    if cue["kind"] == "number":
        words = "|".join([term, *map(phrase, cue.get("also", []))])
        return re.compile(r"(?<![\d.+\-])(?:" + words + r")(?![\d.])")
    if cue["kind"] == "term":
        # Permit Korean case particles after a name or acronym.
        return re.compile(r"(?<![a-z0-9])" + term + r"(?![a-z0-9])")
    return re.compile(r"(?<!\w)" + term + r"(?!\w)")


def matches(cues, rows, *, shared=False):
    """Yield each cue in time order, cut overlap, and word-bounded match.

    Share one cursor for disjoint timelines. Excerpt probes may annotate
    several aspects of a single utterance and use one cursor per category.
    """
    # Offsets are global, even when two probes intersect different sets of cuts.
    data = []
    strings = []
    offset = 0
    for row in rows.values():
        part = clean(row["text"])
        data.append((row["start"], row["start"] + row["duration"], offset, offset + len(part)))
        strings.append(part)
        offset += len(part) + 1
    text = " ".join(strings)
    cursor = Counter()
    first = 0
    for cue in sorted(cues, key=lambda c: c["start"]):
        kind, t = cue["kind"], cue["start"]
        key = None if shared else kind
        while first < len(data) and data[first][1] <= t:
            first += 1
        last = first
        while last < len(data) and data[last][0] < t + cue["duration"]:
            last += 1
        if first == last:
            yield cue, False, False
            continue
        pos = max(data[first][2], cursor[key])
        match = pattern(cue).search(text, pos, data[last - 1][3])
        if match:
            cursor[key] = match.end()
        yield cue, True, bool(match)


def hits(cues, rows):
    totals, found = Counter(), Counter()
    for cue, _, matched in matches(cues, rows):
        kind = cue["kind"]
        totals[kind] += 1
        found[kind] += int(matched)
    return {
        k: {
            "hits": found[k],
            "total": totals[k],
            "misses": totals[k] - found[k],
            "recall_percent": round(100 * found[k] / totals[k], 2),
        }
        for k in KINDS
        if totals[k]
    }


def audit(original, proposal, duration, annotations):
    # Match exact target text and time as well as id. A stale listening
    # decision must not silently transfer to a different decode.
    changed = {
        k: row
        for k, row in proposal.items()
        if k not in original or original[k]["text"] != row["text"]
    }
    counts = Counter()
    for k, decision in annotations.items():
        if k not in changed or any(
            decision[f] != changed[k][f] for f in ("text", "start", "duration")
        ):
            raise ValueError("audit does not match the proposed cut")
        counts[decision["verdict"]] += 1
    pending = len(changed) - len(annotations)
    return {
        "proposals": len(changed),
        "not_audited": pending,
        **{v: counts[v] for v in VERDICTS},
        "false_per_hour": (
            None if pending or counts["uncertain"] else round(counts["false"] * 3600 / duration, 4)
        ),
    }


def evaluate(path, digest, draft, recovered):
    length, cues, annotations = parse_events(path, digest)
    groups = {"draft": draft}
    if recovered is not None:
        groups["recovered"] = recovered
    elif annotations:
        raise ValueError("addition judgments require --recovered")
    result = {}
    for name, rows in groups.items():
        if any(row["start"] + row["duration"] > length + 1e-6 for row in rows.values()):
            raise ValueError("cut after recording end")
        if cues:
            result[name] = hits(cues, rows)
            if any(c.get("also") for c in cues):
                literal = [{**c, "also": []} for c in cues if c["kind"] == "number"]
                result[name]["number_literal"] = hits(literal, rows)["number"]
    if recovered is not None:
        result["additions"] = audit(draft, recovered, length, annotations)
    return result
