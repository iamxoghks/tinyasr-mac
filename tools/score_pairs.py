"""Compare two transcripts on the same local, fully annotated timelines.

The input JSONL contains relative paths to events, baseline and candidate
files. Do not mix edited, excerpt-only and verbatim references in a batch.
No automatic transcript is treated as a reference. Only counts are printed.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

if __package__:
    from . import score_events, score_long
else:
    import score_events
    import score_long


def timeline(events, digest):
    length, cues, decisions = score_events.parse_events(events, digest)
    if decisions or not cues:
        raise ValueError("expected a complete timed reference")
    previous = 0
    for cue in cues:
        short = cue["duration"] <= 2
        if cue["kind"] != ("short" if short else "sentence"):
            raise ValueError("label all cues up to 2 seconds short and the rest sentence")
        if cue["start"] + 1e-6 < previous:
            raise ValueError("expected non-overlapping reference cues in time order")
        previous = cue["start"] + cue["duration"]
    return length, cues


def measure(length, cues, rows):
    if any(r["start"] + r["duration"] > length + 1e-6 for r in rows.values()):
        raise ValueError("cut after recording end")
    ref = score_long.normalize(" ".join(e["text"] for e in cues))
    text = "".join(score_long.normalized_rows(rows).values())
    if not ref:
        raise ValueError("empty normalized reference")
    counts = Counter(
        reference_chars=len(ref),
        output_chars=len(text),
        errors=score_long.distance(ref, text),
        cues=len(cues),
        short=0,
        short_hits=0,
        short_uncovered=0,
        single=0,
        single_hits=0,
    )
    flags = []
    # One ordered cursor for the entire timeline. A hit within a long
    # sentence cannot count a second time as a nearby short response.
    for cue, covered, hit in score_events.matches(cues, rows, shared=True):
        flags.append((covered, hit))
        counts["uncovered"] += int(not covered)
        counts["hits"] += int(hit)
        if cue["kind"] == "short":
            counts["short"] += 1
            counts["short_hits"] += int(hit)
            counts["short_uncovered"] += int(not covered)
            if len(score_long.normalize(cue["text"])) == 1:
                counts["single"] += 1
                counts["single_hits"] += int(hit)
    return counts, flags


def rates(counts):
    def ratio(a, b):
        if not counts[b]:
            return None
        return round(100 * counts[a] / counts[b], 4)

    return {
        **counts,
        "cer_percent": ratio("errors", "reference_chars"),
        "short_recall_percent": ratio("short_hits", "short"),
        "single_recall_percent": ratio("single_hits", "single"),
    }


def local_path(base, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("expected a relative file path")
    target = (base / name).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise ValueError("expected a local file inside the batch directory")
    return target


def recording_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as audio:
        for block in iter(lambda: audio.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def transcript(path, recorded):
    # An empty CLI output has no row carrying a digest. Count it as a
    # complete omission only when the batch identifies the actual WAV.
    if recorded is not None and path.stat().st_size == 0:
        return {}, recorded
    rows, digest = score_long.read_manifest(path)
    if recorded is not None and digest != recorded:
        raise ValueError("transcript digest differs from supplied audio")
    return rows, digest


def compare(path):
    base = path.resolve().parent
    seen = set()
    totals = {"baseline": Counter(), "candidate": Counter()}
    changes = Counter(better=0, tied=0, worse=0, new_short_hits=0, lost_short_hits=0)
    for index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("expected a JSON object")
            recorded = None
            if "audio" in record:
                recorded = recording_hash(local_path(base, record["audio"]))
            before, digest = transcript(local_path(base, record.get("baseline")), recorded)
            after, other = transcript(local_path(base, record.get("candidate")), recorded)
            if digest != other or digest in seen:
                raise ValueError("mismatched or repeated recording digest")
            seen.add(digest)
            length, cues = timeline(local_path(base, record.get("events")), digest)
            a, first = measure(length, cues, before)
            b, second = measure(length, cues, after)
        except (OSError, OverflowError, UnicodeError) as err:
            raise ValueError(f"batch row {index} failed ({type(err).__name__})") from err
        except ValueError as err:
            raise ValueError(f"batch row {index}: {err}") from err
        totals["baseline"].update(a)
        totals["candidate"].update(b)
        delta = b["errors"] - a["errors"]
        changes["worse" if delta > 0 else "better" if delta < 0 else "tied"] += 1
        for cue, (_, old), (_, new) in zip(cues, first, second):
            if cue["kind"] == "short" and old != new:
                changes["new_short_hits" if new else "lost_short_hits"] += 1
    if not seen:
        raise ValueError("empty comparison batch")
    return {
        "recordings": len(seen),
        **{k: rates(v) for k, v in totals.items()},
        "paired_changes": dict(changes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.pairs), indent=2))
    except (ValueError, OSError, OverflowError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
