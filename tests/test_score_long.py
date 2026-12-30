"""Local scoring fixtures contain no audio, transcripts or model dependencies."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from tools.score_long import check_proposal, distance, load, normalize, score


class Scoring(unittest.TestCase):
    def test_unicode_distance_matches_independent_dp(self):
        rng = random.Random(299)
        for _ in range(100):
            a, b = (
                rng.choices("가나다라 ab12", k=rng.randrange(150)) for _ in range(2)
            )
            row = list(range(len(b) + 1))
            for i, c in enumerate(a):
                old, row = row, [i + 1]
                for j, d in enumerate(b):
                    row.append(min(old[j + 1] + 1, row[j] + 1, old[j] + (c != d)))
            self.assertEqual(distance("".join(a), "".join(b)), row[-1])
        self.assertEqual(normalize("ᄒ ᅡ 늘 A-1!"), "하늘a1")
        self.assertEqual(distance("", "가나다"), 3)

    def test_mixed_recordings_collisions_and_invalid_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "mock.jsonl"
            row = {
                "id": "a",
                "text": "가",
                "start": 0,
                "duration": 0.5,
                "sha256": "a" * 64,
            }
            next_row = {**row, "id": "b", "start": 0.5}
            for change in [
                {"id": "a"},
                {"sha256": "b" * 64},
                {"sha256": "broken"},
                {"sha256": None},
                {"id": " a "},
                {"start": False},
                {"duration": float("nan")},
                {"start": 0.45},
                {"duration": 20},
            ]:
                file.write_text(
                    json.dumps(row) + "\n" + json.dumps({**next_row, **change})
                )
                with self.assertRaises(ValueError):
                    load(file)
            file.write_text(json.dumps(row) + "\n" + json.dumps(next_row))
            self.assertEqual(load(file), ({"a": "가", "b": "가"}, "a" * 64))

    def test_recovery_must_keep_recording_order_and_original_words(self):
        original = {"a": "가", "b": "나"}
        proposal = {"a": "가", "new": "다", "b": "하나"}
        check_proposal(original, "same", proposal, "same")
        self.assertEqual(score("가다하나", proposal)["errors"], 0)
        self.assertEqual(score("가다하나", original)["errors"], 2)
        for rows, recording in [
            (proposal, "other"),
            ({"b": "나", "a": "가"}, "same"),
            ({"a": "가"}, "same"),
            ({"a": "다", "b": "나"}, "same"),
        ]:
            with self.assertRaises(ValueError):
                check_proposal(original, "same", rows, recording)


if __name__ == "__main__":
    unittest.main()
