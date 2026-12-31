"""Synthetic annotations. No models, external corpora or personal phrase lists."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.reading_copy import publish, render
from tools.score_events import audit, evaluate, hits
from tools.score_long import read_manifest

SHA = "b" * 64
HEADER = {"kind": "recording", "sha256": SHA, "duration": 60}


def row(key, t, text):
    return {"id": key, "text": text, "start": t, "duration": 1, "sha256": SHA}


def write(path, *entries):
    path.write_text("".join(json.dumps(v) + "\n" for v in entries), encoding="utf-8")


class Conversation(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.events = self.root / "events.jsonl"
        self.src = self.root / "draft.jsonl"
        self.first = row("a", 1, "지금은 1.5퍼센트입니다.")
        self.last = row("b", 4, "맞습니다.")
        write(self.src, self.first, self.last)
        self.raw, _ = read_manifest(self.src)

    def test_boundaries_repetition_and_variant_spellings(self):
        # One occurrence in a cut can only satisfy one cue of the same type.
        segments = {"a": row("a", 0, "네모 네. 크게 12년, 15%와 삼 년")}
        cues = [
            {**row(str(i), 0, word), "kind": kind}
            for i, (kind, word) in enumerate(
                [
                    ("short", "네"), ("short", "네"),
                    ("number", "2년"), ("number", "1.5%"), ("number", "3년"),
                ]
            )
        ]
        cues[-1]["also"] = ["삼 년"]
        write(self.events, HEADER, *cues)
        out = evaluate(self.events, SHA, segments, None)["draft"]
        self.assertEqual(out["short"]["hits"], 1)
        self.assertEqual(out["number"]["hits"], 1)
        self.assertEqual(out["number_literal"]["hits"], 0)

    def test_cues_can_cross_cuts_but_not_recording_time(self):
        rows = {"a": row("a", 0, "먼저"), "b": row("b", 1, "해 볼게요.")}
        cue = {"kind": "turn", "text": "먼저 해 볼게요", "start": 0.9, "duration": 0.2}
        for start, expected in [(0.9, 1), (0, 0), (1, 0), (2, 0)]:
            probe = {**cue, "start": start}
            self.assertEqual(hits([probe], rows)["turn"]["hits"], expected)
        early = {**cue, "text": "먼저", "start": 0}
        late = {**cue, "text": "해 볼게요", "start": 1}
        self.assertEqual(hits([late, early], rows)["turn"]["hits"], 2)

    def test_digest_duration_ids_variants_and_cue_types(self):
        cue = {**row("cue", 1, "문구"), "kind": "short"}
        for header, edits in [
            ({**HEADER, "sha256": "c" * 64}, {}),
            ({**HEADER, "duration": 3}, {}),
            (HEADER, {"duration": 2.01}),
            (HEADER, {"kind": "unknown"}),
            (HEADER, {"start": False}),
            (HEADER, {"duration": float("nan")}),
            (HEADER, {"text": ""}),
            (HEADER, {"also": ["임의"]}),
            (HEADER, {"kind": "number", "also": [None]}),
        ]:
            write(self.events, header, {**cue, **edits})
            with self.assertRaises(ValueError):
                evaluate(self.events, SHA, self.raw, None)
        write(self.events, HEADER, cue, cue)
        with self.assertRaises(ValueError):
            evaluate(self.events, SHA, self.raw, None)

    def test_rate_requires_complete_review_of_exact_additions(self):
        new = row("x", 3, "소리")
        changed = {**self.last, "text": "맞습니다. 끝."}
        proposal = {"a": self.first, "x": new, "b": changed}
        decisions = {"x": {**new, "verdict": "false"}}
        self.assertIsNone(audit(self.raw, proposal, 60, decisions)["false_per_hour"])
        decisions["b"] = {**changed, "verdict": "uncertain"}
        self.assertIsNone(audit(self.raw, proposal, 60, decisions)["false_per_hour"])
        decisions["b"]["verdict"] = "partial"
        report = audit(self.raw, proposal, 1800, decisions)
        self.assertEqual(report["false_per_hour"], 2)
        self.assertEqual(report["partial"], 1)
        for stale in [{"text": "차이"}, {"start": 4.2}, {"duration": 0.9}]:
            with self.assertRaises(ValueError):
                audit(self.raw, proposal, 60, {"x": {**decisions["x"], **stale}})

    def test_reading_copy_preserves_raw_and_rejects_stale_edits(self):
        before = self.src.read_bytes()
        edit = {"id": "b", "original": self.last["text"], "reading": "확인했습니다.", "sha256": SHA}
        write(self.events, edit)
        dest = self.root / "copy.txt"
        publish(dest, render(self.src, self.events))
        self.assertEqual(dest.read_text(), self.first["text"] + "\n\n확인했습니다.\n")
        self.assertEqual(dest.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            publish(dest, "do not replace")
        with self.assertRaises(ValueError):
            publish(self.src, "this must never become a training manifest")
        for key in ["id", "original", "sha256", "reading"]:
            write(self.events, {**edit, key: ""})
            with self.assertRaises(ValueError):
                render(self.src, self.events)
        write(self.events, edit, edit)
        with self.assertRaises(ValueError):
            render(self.src, self.events)
        self.assertEqual(self.src.read_bytes(), before)

    def test_cli_prints_counts_only_and_reports_both_units(self):
        ref = self.root / "reference.txt"
        ref.write_text("지금은 1.5%입니다. 맞습니다.", encoding="utf-8")
        write(self.events, HEADER, {**row("cue", 4, "맞습니다"), "kind": "short"})
        script = Path(__file__).resolve().parents[1] / "tools" / "score_long.py"
        result = subprocess.run(
            [sys.executable, script, "--reference", ref, "--draft", self.src,
             "--events", self.events, "--spoken-units"],
            capture_output=True, text=True, check=True, cwd=self.root,
        )
        value = json.loads(result.stdout)
        self.assertEqual(value["events"]["draft"]["short"]["hits"], 1)
        self.assertGreater(value["draft"]["errors"], 0)
        self.assertEqual(value["spoken_units"]["draft"]["errors"], 0)
        self.assertNotIn("지금", result.stdout + result.stderr)
        self.assertNotIn(SHA, result.stdout + result.stderr)
