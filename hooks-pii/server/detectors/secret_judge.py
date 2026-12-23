"""A second look at the secrets that only the tagger found.

The tagger flags a value by its shape, so a request id and an API key look the same to it.
The judge reads the text around the value and answers how likely the value is a secret. It
can only drop a finding, never add one, and it never sees a finding that a rule also made.

A tagger folder may hold the judge as `judge.int8.onnx`. Without that file nothing changes.
Every doubt keeps the finding: a judge that fails, a value past its window, and every
finding after the first MAX_JUDGED of a text.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # ty: ignore[import-not-found]
import onnxruntime  # ty: ignore[import-not-found]
from tokenizers import Tokenizer  # ty: ignore[import-not-found]

JUDGE_GRAPH = "judge.int8.onnx"
# Low on purpose: a missed secret costs more than a false warning. Chosen on public code and
# real tool output, then checked once on sentences that no choice had used.
KEEP_FROM = 0.05
BEFORE_CHARS = 300
AFTER_CHARS = 200
VALUE_CHARS = 400
# The network has no positions past this, and dense text can reach it inside the window.
MAX_TOKENS = 512
# A call takes about 3 ms, so this many add about 0.1 s to a text full of ids.
MAX_JUDGED = 32
THREADS = 2


class SecretJudge:
    def __init__(self, graph: Path, tokenizer: Tokenizer) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        self.session = onnxruntime.InferenceSession(
            str(graph), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = tokenizer

    def drop_harmless(
        self, text: str, spans: list[dict], rule_spans: list[dict]
    ) -> list[dict]:
        """The spans without the secrets the judge calls harmless."""
        judged = [
            span
            for span in spans
            if span["label"] == "secret" and not _touches(span, rule_spans)
        ][:MAX_JUDGED]
        harmless = [span for span in judged if self._is_harmless(text, span)]
        return [span for span in spans if span not in harmless]

    def _is_harmless(self, text: str, span: dict) -> bool:
        try:
            chance = self.chance(text, span["start"], span["end"])
        except Exception as error:  # onnxruntime raises many types
            print(
                f"[judge] failed ({type(error).__name__}: {error}); the finding stays",
                file=sys.stderr,
                flush=True,
            )
            return False
        return chance is not None and chance < KEEP_FROM

    def chance(self, text: str, start: int, end: int) -> float | None:
        """How likely the value is a secret, or None when the judge cannot read its window."""
        offset = max(0, start - BEFORE_CHARS)
        encoding = self.tokenizer.encode(text[offset : end + AFTER_CHARS])
        first, last = start - offset, min(end, start + VALUE_CHARS) - offset
        inside = [
            index
            for index, (left, right) in enumerate(encoding.offsets)
            if right > left and left < last and first < right
        ]
        if not inside or len(encoding.ids) > MAX_TOKENS:
            return None
        ids = np.array([encoding.ids], dtype=np.int64)
        feed = {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "first": np.array([inside[0]], dtype=np.int64),
            "last": np.array([inside[-1]], dtype=np.int64),
        }
        return float(self.session.run(None, feed)[0][0])


def load_judge(folder: Path, tokenizer: Tokenizer) -> SecretJudge | None:
    """The folder's judge, or None when it has none or the file does not load."""
    graph = folder / JUDGE_GRAPH
    if not graph.is_file():
        return None
    try:
        return SecretJudge(graph, tokenizer)
    except Exception as error:  # onnxruntime raises many types
        print(
            f"[judge] failed to load ({type(error).__name__}: {error}); running without it",
            file=sys.stderr,
            flush=True,
        )
        return None


def _touches(span: dict, others: list[dict]) -> bool:
    return any(
        span["start"] < other["end"] and other["start"] < span["end"]
        for other in others
    )
