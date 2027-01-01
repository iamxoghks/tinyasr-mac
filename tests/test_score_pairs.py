import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools import score_pairs


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.digest = "a" * 64
        self.header = {"kind": "recording", "sha256": self.digest, "duration": 8.0}
        self.batch = self.base / "batch.jsonl"
        self.paths = {"events": "gold", "baseline": "left", "candidate": "right"}
        self.save("batch.jsonl", [self.paths])

    def save(self, name, records):
        (self.base / name).write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
        )

    def cue(self, key, start, duration, text):
        return {
            "id": key, "text": text, "start": start, "duration": duration,
            "kind": "short" if duration <= 2 else "sentence",
        }

    def cut(self, *args):
        return {**self.cue(*args), "sha256": self.digest}

    def sample(self):
        cues = [self.cue("a", 0, 3, "가 나"), self.cue("b", 3, 0.5, "나")]
        self.save("gold", [self.header, *cues])
        self.save("left", [self.cut("old", 0, 4, "가 나")])
        self.save("right", [self.cut("new", 0, 4, "가 나 나")])

    def test_one_occurrence_cannot_satisfy_a_sentence_and_an_echo(self):
        self.sample()
        report = score_pairs.compare(self.batch)
        self.assertEqual(report["baseline"]["short_hits"], 0)
        self.assertEqual(report["baseline"]["hits"], 1)
        self.assertEqual(report["candidate"]["single_hits"], 1)
        self.assertEqual(report["candidate"]["cer_percent"], 0)
        self.assertEqual(report["paired_changes"]["new_short_hits"], 1)
        self.assertEqual(report["paired_changes"]["better"], 1)
        self.assertNotIn("가 나", json.dumps(report, ensure_ascii=False))

    def test_count_a_completely_missed_recording_only_with_supplied_audio(self):
        audio = self.base / "clip"
        audio.write_bytes(b"synthetic bytes for the digest check")
        self.digest = self.header["sha256"] = hashlib.sha256(audio.read_bytes()).hexdigest()
        self.sample()
        self.save("left", [])
        with self.assertRaises(ValueError):
            score_pairs.compare(self.batch)
        self.save("batch.jsonl", [{**self.paths, "audio": "clip"}])
        report = score_pairs.compare(self.batch)
        self.assertEqual(report["baseline"]["cer_percent"], 100)
        self.assertEqual(report["baseline"]["uncovered"], 2)
        self.assertEqual(report["paired_changes"]["new_short_hits"], 1)
        self.save("right", [])
        both = score_pairs.compare(self.batch)
        self.assertEqual(both["candidate"]["cer_percent"], 100)
        self.assertEqual(both["paired_changes"]["tied"], 1)
        audio.write_bytes(b"different bytes")
        with self.assertRaises(ValueError):
            score_pairs.compare(self.batch)

    def test_coverage_and_content_are_separate(self):
        self.save("gold", [self.header, self.cue("a", 1, 2, "하늘")])
        self.save("left", [self.cut("s", 3, 1, "하늘")])
        self.save("right", [self.cut("s", 1, 1, "바다")])
        r = score_pairs.compare(self.batch)
        self.assertEqual(r["baseline"]["uncovered"], 1)
        self.assertEqual(r["candidate"]["short_uncovered"], 0)
        self.assertEqual(r["candidate"]["short_hits"], 0)
        self.assertIsNone(r["candidate"]["single_recall_percent"])
        self.assertEqual(r["paired_changes"]["worse"], 1)

    def test_wrong_digest_duplicate_or_outside_input(self):
        self.sample()
        self.save("batch.jsonl", [self.paths, self.paths])
        with self.assertRaises(ValueError):
            score_pairs.compare(self.batch)
        self.save("batch.jsonl", [self.paths])
        self.save("right", [{**self.cut("new", 0, 1, "가"), "sha256": "b" * 64}])
        with self.assertRaises(ValueError):
            score_pairs.compare(self.batch)
        with self.assertRaises(ValueError):
            score_pairs.local_path(self.base, "../some-input")
        with self.assertRaises(ValueError):
            score_pairs.local_path(self.base, str(self.batch))

    def test_overlapping_cues_wrong_length_and_empty_batch(self):
        self.sample()
        for extra in [self.cue("b", 1, 2, "산"),
                      {**self.cue("c", 4, 1, "숲"), "kind": "sentence"}]:
            self.save("gold", [self.header, self.cue("a", 0, 3, "구름"), extra])
            with self.assertRaises(ValueError):
                score_pairs.compare(self.batch)
        self.save("batch.jsonl", [])
        with self.assertRaises(ValueError):
            score_pairs.compare(self.batch)

    def test_aggregate_uses_counts_across_recordings(self):
        self.sample()
        self.digest = "b" * 64
        second = {k: v + "2" for k, v in self.paths.items()}
        self.save("gold2", [{**self.header, "sha256": self.digest},
                            self.cue("b", 0, 1, "나")])
        self.save("left2", [self.cut("c", 0, 1, "나")])
        self.save("right2", [self.cut("c", 0, 1, "가")])
        self.save("batch.jsonl", [self.paths, second])
        report = score_pairs.compare(self.batch)
        self.assertEqual(report["recordings"], 2)
        self.assertEqual(report["baseline"]["cer_percent"], 25.0)
        self.assertEqual(report["candidate"]["cer_percent"], 25.0)
        self.assertEqual(report["paired_changes"]["lost_short_hits"], 1)
        self.assertEqual(report["paired_changes"]["new_short_hits"], 1)
