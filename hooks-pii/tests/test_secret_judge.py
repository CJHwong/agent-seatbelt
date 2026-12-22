"""Unit tests for the judge: what it may drop, and that every doubt keeps the finding."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

import numpy as np  # ty: ignore[unresolved-import]

from detectors import secret_judge
from detectors.secret_judge import MAX_JUDGED, SecretJudge, load_judge


class FakeTokenizer:
    """One token per character, cut at a limit, behind one special token."""

    def __init__(self, limit: int = 2000) -> None:
        self.limit = limit

    def encode(self, text: str) -> SimpleNamespace:
        size = min(len(text), self.limit)
        offsets = [(0, 0)] + [(at, at + 1) for at in range(size)]
        return SimpleNamespace(ids=list(range(size + 1)), offsets=offsets)


def judge_that_says(chance: float, limit: int = 2000) -> SecretJudge:
    judge = SecretJudge.__new__(SecretJudge)
    judge.tokenizer = FakeTokenizer(limit)
    judge.session = MagicMock()
    judge.session.run.return_value = [np.array([chance], dtype=np.float32)]
    return judge


def secret(start: int, end: int, label: str = "secret") -> dict:
    return {"start": start, "end": end, "label": label}


class DropHarmlessTests(unittest.TestCase):
    text = "request id abcdefgh done"
    found = secret(11, 19)

    def test_a_harmless_secret_is_dropped_and_a_likely_one_stays(self) -> None:
        self.assertEqual(
            judge_that_says(0.05).drop_harmless(self.text, [self.found], []), []
        )
        self.assertEqual(
            judge_that_says(0.2).drop_harmless(self.text, [self.found], []),
            [self.found],
        )

    def test_a_finding_a_rule_also_made_is_never_judged(self) -> None:
        judge = judge_that_says(0.0)
        kept = judge.drop_harmless(self.text, [self.found], [secret(15, 22)])
        self.assertEqual(kept, [self.found])
        judge.session.run.assert_not_called()

    def test_other_labels_are_never_judged(self) -> None:
        judge = judge_that_says(0.0)
        number = secret(11, 19, "account_number")
        self.assertEqual(judge.drop_harmless(self.text, [number], []), [number])
        judge.session.run.assert_not_called()

    def test_a_judge_that_fails_keeps_the_finding_without_its_value(self) -> None:
        judge = judge_that_says(0.0)
        judge.session.run.side_effect = RuntimeError("bad graph")
        with patch("sys.stderr", new_callable=io.StringIO) as log:
            kept = judge.drop_harmless(self.text, [self.found], [])
        self.assertEqual(kept, [self.found])
        self.assertIn("bad graph", log.getvalue())
        self.assertNotIn("abcdefgh", log.getvalue())

    def test_a_value_past_the_window_stays(self) -> None:
        judge = judge_that_says(0.0, limit=5)
        self.assertEqual(judge.drop_harmless(self.text, [self.found], []), [self.found])

    def test_a_window_too_long_for_the_network_is_not_judged(self) -> None:
        text = self.text + "x" * 600
        judge = judge_that_says(0.0)
        found = secret(11, 11 + secret_judge.VALUE_CHARS)
        self.assertEqual(judge.drop_harmless(text, [found], []), [found])
        judge.session.run.assert_not_called()

    def test_findings_after_the_cap_stay(self) -> None:
        text = "ab " * (MAX_JUDGED + 3)
        spans = [secret(at * 3, at * 3 + 2) for at in range(MAX_JUDGED + 3)]
        judge = judge_that_says(0.0)
        self.assertEqual(judge.drop_harmless(text, spans, []), spans[MAX_JUDGED:])
        self.assertEqual(judge.session.run.call_count, MAX_JUDGED)

    def test_the_judge_is_pointed_at_the_value_in_its_window(self) -> None:
        judge = judge_that_says(0.5)
        text = "x" * 1000 + "SECRET" + "y" * 1000
        judge.chance(text, 1000, 1006)
        feed = judge.session.run.call_args.args[1]
        # 300 characters before the value, behind the one special token.
        self.assertEqual((feed["first"][0], feed["last"][0]), (301, 306))
        self.assertEqual(feed["input_ids"].shape, (1, 1 + 300 + 6 + 200))


class LoadJudgeTests(unittest.TestCase):
    def test_a_folder_without_a_judge_has_none(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(load_judge(Path(folder), FakeTokenizer()))

    def test_a_broken_judge_is_reported_and_left_out(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / secret_judge.JUDGE_GRAPH).write_bytes(b"not a graph")
            with patch("sys.stderr", new_callable=io.StringIO) as log:
                self.assertIsNone(load_judge(Path(folder), FakeTokenizer()))
        self.assertIn("failed to load", log.getvalue())


if __name__ == "__main__":
    unittest.main()
