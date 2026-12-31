"""Write a local plain-text reading copy, leaving the timed draft untouched.

Edits are explicit replacements tied to a recording, cut id and original text.
This tool never infers a correction, removes a filler, or marks a cut reviewed.
"""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

if __package__:
    from .score_long import read_manifest
else:
    from score_long import read_manifest


def render(draft, edits=None, pause=1.5):
    rows, digest = read_manifest(draft)
    if not math.isfinite(pause) or pause < 0:
        raise ValueError("use a nonnegative paragraph gap in seconds")
    changes = {}
    if edits is not None:
        for n, line in enumerate(edits.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            edit = json.loads(line)
            if not isinstance(edit, dict):
                raise ValueError(f"expected an edit at line {n}")
            key, value = edit.get("id"), edit.get("reading")
            if not (
                isinstance(key, str)
                and key in rows
                and key not in changes
                and edit.get("sha256") == digest
                and edit.get("original") == rows[key]["text"]
                and isinstance(value, str)
                and value.strip()
                and value.isprintable()
            ):
                raise ValueError(f"invalid, duplicate or stale edit at line {n}")
            changes[key] = value
    lines = []
    end = None
    for key, row in rows.items():
        if end is not None:
            lines.append("\n\n" if row["start"] - end >= pause else " ")
        lines.append(changes.get(key, row["text"]).strip())
        end = row["start"] + row["duration"]
    return "".join(lines).strip() + "\n"


def publish(dest, text):
    if dest.suffix != ".txt":
        raise ValueError("choose a new .txt file for reading")
    with tempfile.NamedTemporaryFile(dir=dest.parent, mode="w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--edits", type=Path, help="local JSONL of explicit corrections")
    parser.add_argument("--pause", type=float, default=1.5, help="paragraph gap in seconds")
    args = parser.parse_args()
    try:
        publish(args.out, render(args.draft, args.edits, args.pause))
    except FileExistsError:
        parser.error("choose a new output path")
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
