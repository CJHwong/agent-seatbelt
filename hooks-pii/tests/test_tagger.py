"""Unit tests for the bilingual tagger backend.

The module imports numpy, onnxruntime and tokenizers at module scope, so every test here
needs those three installed. The windowing, the decoder and the folder checks run for
real. The end-to-end test runs only when PII_TAGGER_DIR names an exported tagger, so the suite
never downloads the release.
"""

from __future__ import annotations

import io
import os
import random
import string
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))

import numpy as np  # ty: ignore[import-not-found]
from detectors import tagger
from detectors.secret_judge import JUDGE_GRAPH
from detectors.tagger import (
    COREML_FILES,
    LABEL_MAP,
    REQUIRED_FILES,
    NeuralEngineForward,
    asset_dir,
    bioes_tables,
    chunk_text,
    decode_spans,
    join_touching,
    viterbi,
)
from rules.engine import SPAN_PRIORITY

TYPES = ["person", "secret"]
LABELS = ["O"] + [
    f"{prefix}-{entity_type}" for entity_type in TYPES for prefix in "BIES"
]


def log_probs_for(path: list[str], sure: float = 0.9) -> np.ndarray:
    """Rows whose argmax is the given tag path."""
    rest = (1 - sure) / (len(LABELS) - 1)
    rows = np.full((len(path), len(LABELS)), rest)
    for row, tag in enumerate(path):
        rows[row, LABELS.index(tag)] = sure
    return np.log(rows)


class ChunkTextTests(unittest.TestCase):
    def test_whole_sentences_pack_up_to_the_limit(self) -> None:
        text = "第一句。第二句。第三句很長很長。"
        self.assertEqual(
            chunk_text(text, 8), [(0, "第一句。第二句。"), (8, "第三句很長很長。")]
        )

    def test_a_sentence_longer_than_the_limit_is_cut_hard(self) -> None:
        self.assertEqual(
            chunk_text("abcdefghij", 4), [(0, "abcd"), (4, "efgh"), (8, "ij")]
        )


class DecoderTests(unittest.TestCase):
    def test_a_legal_greedy_path_is_kept(self) -> None:
        path = ["B-person", "E-person", "O"]
        found = viterbi(log_probs_for(path), bioes_tables(LABELS))
        self.assertEqual([LABELS[index] for index in found], path)

    def test_an_illegal_greedy_path_becomes_a_legal_one(self) -> None:
        found = viterbi(log_probs_for(["O", "I-person", "O"]), bioes_tables(LABELS))
        tags = [LABELS[index] for index in found]
        self.assertNotIn("I-person", tags[:1])
        self.assertTrue(
            all(tag == "O" or tag.startswith(("B", "I", "E", "S")) for tag in tags)
        )
        self.assertNotEqual(tags, ["O", "I-person", "O"])

    def test_a_span_scores_its_least_sure_token(self) -> None:
        spans = decode_spans(
            ["B-person", "E-person", "O", "S-secret"],
            [(0, 3), (4, 7), (8, 9), (10, 14)],
            [0.9, 0.6, 0.99, 0.8],
        )
        self.assertEqual(
            spans,
            [
                {"start": 0, "end": 7, "label": "person", "score": 0.6},
                {"start": 10, "end": 14, "label": "secret", "score": 0.8},
            ],
        )

    def test_touching_secrets_join_but_touching_names_do_not(self) -> None:
        spans = [
            {"start": 0, "end": 4, "label": "secret", "score": 0.9},
            {"start": 4, "end": 9, "label": "secret", "score": 0.7},
            {"start": 9, "end": 11, "label": "person", "score": 0.9},
            {"start": 11, "end": 13, "label": "person", "score": 0.9},
        ]
        self.assertEqual(
            [
                (span["start"], span["end"], span["label"], span["score"])
                for span in join_touching(spans)
            ],
            [(0, 9, "secret", 0.7), (9, 11, "person", 0.9), (11, 13, "person", 0.9)],
        )


class LabelMapTests(unittest.TestCase):
    def test_every_tagger_type_maps_to_a_label_the_merge_ranks(self) -> None:
        self.assertEqual(len(LABEL_MAP), 18)
        self.assertTrue(set(LABEL_MAP.values()) <= set(SPAN_PRIORITY))


def model_span(text: str, value: str, label: str) -> dict:
    start = text.index(value)
    return {"start": start, "end": start + len(value), "label": label}


class ModelNoiseTests(unittest.TestCase):
    """The tagger's secret and account_number spans that real warnings showed to be noise."""

    def kept(self, text: str, value: str, label: str) -> list[tuple[str, str]]:
        spans = tagger.drop_model_noise(text, [model_span(text, value, label)])
        return [(text[s["start"] : s["end"]], s["label"]) for s in spans]

    def test_a_short_bare_secret_is_kept_with_or_without_a_key_word(self) -> None:
        value = "aB3dE5fG7hJ9kL1m"
        for text in (
            f"client_key: {value}",
            f"密碼：{value}",
            f"ES_API_KEY_PROD={value}",
            f"use {value} until Friday",
            f"這是新的金鑰，先用這組測試：{value}，下週再換掉。",
            value,
        ):
            self.assertEqual(
                self.kept(text, value, "secret"), [(value, "secret")], text
            )

    def test_a_piece_of_file_data_is_dropped(self) -> None:
        piece = "iVBORw0KGgoAAAANSUhEUgAA"
        unbroken = "Qk1Z" * 40 + piece + "x9Tz" * 40
        wrapped = "\n".join(["Qk1Z" * 19, piece + "x9Tz" * 13, "Rm9v" * 19, "Zg=="])
        for text in (
            unbroken,
            f'{{"base64": "{unbroken}"}}',
            f"data:image/png;base64,{unbroken}==",
            wrapped,
            wrapped.replace("\n", "\\n"),
            wrapped.replace("\n", "\r\n"),
        ):
            self.assertEqual(self.kept(text, piece, "secret"), [], text[:40])

    def test_a_long_secret_after_a_key_word_is_kept(self) -> None:
        # An AWS session token is hundreds of characters with no break.
        value = "FwoGZXIvYXdzE" + "aB3dE5fG" * 40
        for text in (
            f"AWS_SESSION_TOKEN={value}",
            f'"SessionToken": "{value}"',
            f"Authorization: Bearer {value}",
        ):
            self.assertEqual(
                self.kept(text, value, "secret"), [(value, "secret")], text[:40]
            )

    def test_a_list_of_hex_keys_is_not_file_data(self) -> None:
        lines = [
            digit * 4 + "0123456789abcdef" * 3 + "0123456789ab" for digit in "abcd"
        ]
        self.assertEqual(
            self.kept("\n".join(lines), lines[1], "secret"), [(lines[1], "secret")]
        )

    def test_many_runs_of_file_data_are_scanned_once(self) -> None:
        text = "Qk1Zx9Tz" * 250_000
        spans = [
            {"start": at, "end": at + 24, "label": "secret"}
            for at in range(0, len(text) - 24, 1000)
        ]
        started = time.monotonic()
        self.assertEqual(tagger.drop_model_noise(text, spans), [])
        self.assertLess(time.monotonic() - started, 1.0)

    def test_other_secret_shapes_are_kept(self) -> None:
        for value in (
            "0123456789abcdef0123456789abcdef",
            "123456789012",
            "ab-12-cd-34-ef",
            "abcdefGHIJ",
        ):
            self.assertEqual(
                self.kept(f"value {value} end", value, "secret"), [(value, "secret")]
            )

    def test_a_model_account_number_is_dropped(self) -> None:
        self.assertEqual(
            self.kept("order 123456789012 shipped", "123456789012", "account_number"),
            [],
        )

    def test_a_phone_shaped_account_number_becomes_a_phone(self) -> None:
        for text, value in (
            ("call 0900-000-000 now", "0900-000-000"),
            ("mobile: 000000000000", "000000000000"),
        ):
            self.assertEqual(
                self.kept(text, value, "account_number"), [(value, "phone")]
            )

    def test_a_phone_key_name_makes_an_account_number_a_phone(self) -> None:
        for text in ("work_phone: 000000000000", '{"mobilePhone": "000000000000"}'):
            self.assertEqual(
                self.kept(text, "000000000000", "account_number"),
                [("000000000000", "phone")],
                text,
            )

    def test_tel_inside_a_longer_word_is_not_a_phone_word(self) -> None:
        self.assertEqual(
            self.kept("hotel 000000000000", "000000000000", "account_number"), []
        )

    def test_a_date_is_not_read_as_a_phone(self) -> None:
        self.assertEqual(
            self.kept("on 2024-01-15 run", "2024-01-15", "account_number"), []
        )

    def test_an_account_number_after_an_account_word_is_kept(self) -> None:
        for text in (
            "account no. 1234-5678-90",
            "帳號 1234-5678-90",
            "the routing number is 1234-5678-90",
            "bank: 1234-5678-90",
            "SWIFT 1234-5678-90",
            "sort code 1234-5678-90",
            "card ending 1234-5678-90",
            "銀行 1234-5678-90",
        ):
            self.assertEqual(
                self.kept(text, "1234-5678-90", "account_number"),
                [("1234-5678-90", "account_number")],
            )

    def test_an_account_number_after_a_key_name_or_another_language_is_kept(
        self,
    ) -> None:
        for text in (
            '{"account_no": "123456789012"}',
            '{"bank_account": "123456789012"}',
            "accountNumber=123456789012",
            "acct_no: 123456789012",
            "número de cuenta: 123456789012",
            "Kontonummer: 123456789012",
            "numéro de compte 123456789012",
            "conta 123456789012",
            "口座番号: 123456789012",
            "계좌번호: 123456789012",
        ):
            self.assertEqual(
                self.kept(text, "123456789012", "account_number"),
                [("123456789012", "account_number")],
                text,
            )

    def test_an_account_word_inside_a_longer_word_does_not_count(self) -> None:
        for text in (
            "database 123456789012",
            "discard 123456789012",
            "wildcard 123456789012",
            "cubic 123456789012",
        ):
            self.assertEqual(
                self.kept(text, "123456789012", "account_number"), [], text
            )

    def test_an_identity_number_with_nothing_that_marks_it_is_dropped(self) -> None:
        for text, value, label in (
            ("review 4500000001 COMMENTED", "4500000001", "national_id"),
            ("29000000001 completed success", "29000000001", "national_id"),
            (
                '<message author="Sam" id="U0AB12CD3EF">',
                "U0AB12CD3EF",
                "driver_license",
            ),
            ("lines 1200-1350", "1200-1350", "license_plate"),
            ("container ABCU1234567 sailed", "ABCU1234567", "passport"),
        ):
            self.assertEqual(self.kept(text, value, label), [], text)

    def test_an_identity_number_near_an_identity_word_is_kept(self) -> None:
        for text, value, label in (
            ("passport 000000000", "000000000", "passport"),
            ("plate ABC-0000", "ABC-0000", "license_plate"),
            ("X0000000 is my passport", "X0000000", "passport"),
            ('{"driverLicenseNumber": "D0000000"}', "D0000000", "driver_license"),
            ("driver_license_no=D0000000", "D0000000", "driver_license"),
            (
                "Employer identification number is 00-0000000",
                "00-0000000",
                "company_id",
            ),
            ("EIN 00-0000000", "00-0000000", "company_id"),
            ("NIN: 00000000000", "00000000000", "national_id"),
            ("Número de pasaporte: X0000000", "X0000000", "passport"),
            ("Führerschein: B000000", "B000000", "driver_license"),
            ("統一編號 00000000", "00000000", "company_id"),
            ("车辆号牌 ABC-0000", "ABC-0000", "license_plate"),
            ("戶 號 A0000000", "A0000000", "household_no"),
            ("passport" + " " * 100 + "X0000000", "X0000000", "passport"),
        ):
            self.assertEqual(self.kept(text, value, label), [(value, label)], text)

    def test_an_identity_number_in_a_national_form_needs_no_word(self) -> None:
        for value in (
            "A100000000",
            "100000190001010000",
            "123-45-6789",
            "AB 12 34 56 C",
        ):
            text = f"row 7, {value}, done"
            self.assertEqual(
                self.kept(text, value, "national_id"), [(value, "national_id")], value
            )

    def test_an_identity_word_inside_a_longer_word_does_not_count(self) -> None:
        for text in (
            "template 4500000001",
            "using 4500000001",
            "private 4500000001",
            "found in 4500000001",
        ):
            self.assertEqual(self.kept(text, "4500000001", "national_id"), [], text)

    def test_a_person_passes_untouched(self) -> None:
        self.assertEqual(
            self.kept("ask Wang Xiaoming", "Wang Xiaoming", "person"),
            [("Wang Xiaoming", "person")],
        )

    def test_predict_drops_model_noise_but_keeps_rule_spans(self) -> None:
        model = object.__new__(tagger.TaggerModel)
        model.tag = MagicMock(return_value=[])
        model.persons, model.places, model.thresholds = set(), set(), {}
        model.judge = None
        blob = "Qk1Zx9Tz" * 40
        text = f"data {blob} and 4111 1111 1111 1111"
        noise = model_span(text, blob, "secret")
        card = model_span(text, "4111 1111 1111 1111", "account_number")
        with (
            patch.object(tagger, "apply_chain", return_value=[noise]),
            patch.object(tagger, "deterministic_spans", return_value=[card]),
        ):
            spans = model.predict(text)
        self.assertEqual(
            [(s["start"], s["label"]) for s in spans],
            [(card["start"], "account_number")],
        )


class PredictJudgeTests(unittest.TestCase):
    def test_the_judge_sees_model_findings_and_the_rules_findings_beside_them(
        self,
    ) -> None:
        model = object.__new__(tagger.TaggerModel)
        model.tag = MagicMock(return_value=[])
        model.persons, model.places, model.thresholds = set(), set(), {}
        model.judge = MagicMock()
        model.judge.drop_harmless.return_value = []
        text = "request id abcdefgh and 4111 1111 1111 1111"
        found = model_span(text, "abcdefgh", "secret")
        card = model_span(text, "4111 1111 1111 1111", "account_number")
        with (
            patch.object(tagger, "apply_chain", return_value=[found]),
            patch.object(tagger, "deterministic_spans", return_value=[card]),
        ):
            spans = model.predict(text)
        _, judged, beside = model.judge.drop_harmless.call_args.args
        self.assertEqual([s["start"] for s in judged], [found["start"]])
        self.assertEqual(beside, [card])
        self.assertEqual([s["start"] for s in spans], [card["start"]])


class AssetDirTests(unittest.TestCase):
    def test_an_unset_folder_downloads_the_pinned_release(self) -> None:
        calls = []

        def download(**kwargs: str) -> str:
            calls.append(kwargs)
            path = Path(kwargs["local_dir"]) / kwargs["filename"]
            path.write_text("")
            return str(path)

        with tempfile.TemporaryDirectory() as folder:
            with (
                patch.dict(os.environ, {"PII_TAGGER_DIR": "", "PII_TAGGER_FP32": ""}),
                patch.object(tagger, "CACHE_DIR", Path(folder)),
                patch.object(tagger, "neural_engine_available", return_value=False),
                patch("huggingface_hub.hf_hub_download", download),
            ):
                self.assertEqual(asset_dir(), Path(folder))
        self.assertEqual(
            [call["filename"] for call in calls],
            ["model.int8.onnx", *REQUIRED_FILES, JUDGE_GRAPH],
        )
        self.assertTrue(
            all(
                call["repo_id"] == tagger.TAGGER_REPO
                and call["revision"] == tagger.TAGGER_REVISION
                for call in calls
            )
        )

    def test_apple_silicon_also_downloads_the_core_ml_package(self) -> None:
        names = []

        def download(**kwargs: str) -> str:
            names.append(kwargs["filename"])
            path = Path(kwargs["local_dir"]) / kwargs["filename"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
            return str(path)

        with tempfile.TemporaryDirectory() as folder:
            with (
                patch.dict(os.environ, {"PII_TAGGER_DIR": "", "PII_TAGGER_FP32": ""}),
                patch.object(tagger, "CACHE_DIR", Path(folder)),
                patch.object(tagger, "neural_engine_available", return_value=True),
                patch("huggingface_hub.hf_hub_download", download),
            ):
                asset_dir()
        self.assertEqual(
            names, ["model.int8.onnx", *REQUIRED_FILES, JUDGE_GRAPH, *COREML_FILES]
        )

    def test_a_folder_missing_files_names_them(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "tokenizer.json").write_text("{}")
            with patch.dict(
                os.environ, {"PII_TAGGER_DIR": folder, "PII_TAGGER_FP32": ""}
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "model.int8.onnx, labels.json"
                ):
                    asset_dir()

    def test_fp32_asks_for_the_fp32_graph(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for name in ("model.onnx", *REQUIRED_FILES):
                (Path(folder) / name).write_text("")
            with patch.dict(
                os.environ, {"PII_TAGGER_DIR": folder, "PII_TAGGER_FP32": "1"}
            ):
                self.assertEqual(asset_dir(), Path(folder))


class NeuralEngineAvailableTests(unittest.TestCase):
    def check(self, system: str, machine: str, fp32: str, installed: bool) -> bool:
        with (
            patch.object(tagger.platform, "system", return_value=system),
            patch.object(tagger.platform, "machine", return_value=machine),
            patch.object(
                tagger.importlib.util,
                "find_spec",
                return_value=object() if installed else None,
            ),
            patch.dict(os.environ, {"PII_TAGGER_FP32": fp32}),
        ):
            return tagger.neural_engine_available()

    def test_apple_silicon_with_coremltools_takes_it(self) -> None:
        self.assertTrue(self.check("Darwin", "arm64", "", True))

    def test_linux_intel_fp32_or_no_coremltools_do_not(self) -> None:
        self.assertFalse(self.check("Linux", "x86_64", "", True))
        self.assertFalse(self.check("Darwin", "x86_64", "", True))
        self.assertFalse(self.check("Darwin", "arm64", "1", True))
        self.assertFalse(self.check("Darwin", "arm64", "", False))


class FakeFunction:
    """A Core ML function of one length: records its input, returns ranked logits."""

    def __init__(self, length: int, seen: list) -> None:
        self.length, self.seen = length, seen

    def predict(self, feed: dict) -> dict:
        self.seen.append((self.length, feed["input_ids"], feed["attention_mask"]))
        rows = np.arange(self.length * 3, dtype=np.float16).reshape(1, self.length, 3)
        return {"logits": rows}


class NeuralEngineForwardTests(unittest.TestCase):
    def forward(self, seen: list) -> NeuralEngineForward:
        return NeuralEngineForward(
            {length: FakeFunction(length, seen) for length in (64, 128, 256, 512)}
        )

    def test_a_window_pads_to_the_shortest_length_that_holds_it(self) -> None:
        seen: list = []
        logits = self.forward(seen).logits(list(range(1, 71)))
        length, ids, mask = seen[0]
        self.assertEqual(length, 128)
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(ids[0, :70].tolist(), list(range(1, 71)))
        self.assertEqual(mask[0].tolist(), [1] * 70 + [0] * 58)
        self.assertEqual(logits.shape, (70, 3))
        self.assertEqual(logits.dtype, np.float32)

    def test_a_thread_reuses_one_kept_buffer_per_length(self) -> None:
        seen: list = []
        forward = self.forward(seen)
        forward.logits([5] * 70)
        forward.logits([6] * 90)
        self.assertIs(seen[0][1], seen[1][1])
        self.assertIs(seen[0][2], seen[1][2])
        self.assertIn(seen[0][1], [feed["input_ids"] for feed in forward.kept])

    def test_a_shorter_window_clears_the_longer_one_before_it(self) -> None:
        seen: list = []
        forward = self.forward(seen)
        forward.logits([5] * 90)
        forward.logits([6] * 70)
        _, ids, mask = seen[1]
        self.assertEqual(ids[0].tolist(), [6] * 70 + [0] * 58)
        self.assertEqual(mask[0].tolist(), [1] * 70 + [0] * 58)

    def test_a_window_longer_than_every_length_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "513 tokens"):
            self.forward([]).logits([1] * 513)


class NeuralEngineLoadTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.store = self.folder / "cache" / "compiled"
        cache = patch.object(tagger, "CACHE_DIR", self.folder / "cache")
        cache.start()
        self.addCleanup(cache.stop)
        self.package = self.folder / "export" / "model.mlpackage"
        self.package.mkdir(parents=True)
        (self.package / "weight.bin").write_text("release one")
        names = ["length_64", "length_128", "length_192"]
        self.coremltools = MagicMock()
        self.coremltools.utils.load_spec.return_value = SimpleNamespace(
            description=SimpleNamespace(
                functions=[SimpleNamespace(name=name) for name in names]
            )
        )
        self.compile = self.coremltools.models.utils.compile_model
        self.compile.side_effect = self.write_model
        self.open = self.coremltools.models.CompiledMLModel
        self.open.side_effect = lambda path, function_name, compute_units: function_name
        modules = patch.dict(sys.modules, {"coremltools": self.coremltools})
        modules.start()
        self.addCleanup(modules.stop)

    @staticmethod
    def write_model(package: str, built: str) -> None:
        Path(built).mkdir()
        (Path(built) / "model.mil").write_text("program")

    def compiled(self) -> list[Path]:
        return sorted(self.store.glob("*.mlmodelc"))

    def test_load_takes_every_length_the_package_holds(self) -> None:
        forward = NeuralEngineForward.load(self.package)
        self.assertEqual(
            forward.functions, {64: "length_64", 128: "length_128", 192: "length_192"}
        )

    def test_a_second_start_opens_the_same_compiled_copy(self) -> None:
        NeuralEngineForward.load(self.package)
        NeuralEngineForward.load(self.package)
        self.compile.assert_called_once()
        opened = {call.args[0] for call in self.open.call_args_list}
        self.assertEqual(opened, {str(path) for path in self.compiled()})
        self.assertEqual(len(opened), 1)

    def test_a_new_release_is_compiled_and_replaces_the_old_copy(self) -> None:
        NeuralEngineForward.load(self.package)
        before = self.compiled()
        (self.package / "weight.bin").write_text("release two")
        NeuralEngineForward.load(self.package)
        self.assertEqual(self.compile.call_count, 2)
        self.assertEqual(len(self.compiled()), 1)
        self.assertNotEqual(self.compiled(), before)

    def test_a_model_the_user_keeps_beside_the_package_is_not_touched(self) -> None:
        own = self.package.parent / "model-fp16-mine.mlmodelc"
        own.mkdir()
        self.package.parent.chmod(0o555)
        self.addCleanup(self.package.parent.chmod, 0o755)
        NeuralEngineForward.load(self.package)
        self.assertEqual(sorted(self.package.parent.iterdir()), [own, self.package])

    def test_the_model_reaches_the_disk_before_it_gets_its_name(self) -> None:
        renamed_when_flushed = []
        with patch.object(
            tagger.os,
            "fsync",
            side_effect=lambda _: renamed_when_flushed.append(bool(self.compiled())),
        ):
            NeuralEngineForward.load(self.package)
        self.assertEqual(renamed_when_flushed, [False])

    def test_a_failed_compile_leaves_nothing_behind(self) -> None:
        def stop_halfway(package: str, built: str) -> None:
            Path(built).mkdir()
            raise RuntimeError("disk full")

        self.compile.side_effect = stop_halfway
        with self.assertRaisesRegex(RuntimeError, "disk full"):
            NeuralEngineForward.load(self.package)
        self.assertEqual(list(self.store.iterdir()), [])

    def test_a_copy_that_does_not_load_is_compiled_again_next_time(self) -> None:
        self.open.side_effect = RuntimeError("damaged")
        with self.assertRaisesRegex(RuntimeError, "damaged"):
            NeuralEngineForward.load(self.package)
        self.assertEqual(self.compiled(), [])

    def test_a_copy_another_server_finished_first_is_used(self) -> None:
        def lose_the_race(package: str, built: str) -> None:
            Path(built).mkdir()
            winner = self.store / Path(built).name
            winner.mkdir()
            (winner / "model.mil").write_text("")

        self.compile.side_effect = lose_the_race
        NeuralEngineForward.load(self.package)
        self.assertTrue((self.compiled()[0] / "model.mil").is_file())

    def test_a_copy_that_cannot_be_put_in_place_is_an_error(self) -> None:
        with patch.object(Path, "rename", side_effect=PermissionError("read-only")):
            with self.assertRaisesRegex(PermissionError, "read-only"):
                NeuralEngineForward.load(self.package)


class WindowShortcutTests(unittest.TestCase):
    def model(self, logits: np.ndarray) -> tuple[tagger.TaggerModel, MagicMock]:
        model = object.__new__(tagger.TaggerModel)
        model.forward = cast(Any, SimpleNamespace(logits=lambda ids: logits))
        model.outside = 0
        decode = MagicMock(return_value=["decoded"])
        model.decode = decode
        return model, decode

    def test_a_window_with_no_tag_above_o_skips_decoding(self) -> None:
        model, decode = self.model(np.array([[5.0, 1.0, 0.0], [4.0, 3.0, 2.0]]))
        self.assertEqual(model.run(SimpleNamespace(ids=[1, 2])), [])
        decode.assert_not_called()

    def test_a_window_with_one_tag_above_o_is_decoded(self) -> None:
        model, _ = self.model(np.array([[5.0, 1.0, 0.0], [1.0, 3.0, 2.0]]))
        self.assertEqual(model.run(SimpleNamespace(ids=[1, 2])), ["decoded"])


class LoadForwardTests(unittest.TestCase):
    def test_a_core_ml_failure_falls_back_to_the_cpu_and_says_why(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "model.mlpackage").mkdir()
            with (
                patch.object(tagger, "neural_engine_available", return_value=True),
                patch.object(
                    tagger.NeuralEngineForward,
                    "load",
                    side_effect=RuntimeError("no Neural Engine"),
                ),
                patch.object(tagger, "OnnxForward", return_value="cpu forward"),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                forward = tagger.load_forward(Path(folder), "model.int8.onnx")
        self.assertEqual(forward, "cpu forward")
        self.assertIn("no Neural Engine", stderr.getvalue())

    def test_a_folder_without_the_package_uses_the_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch.object(tagger, "neural_engine_available", return_value=True),
                patch.object(tagger, "OnnxForward", return_value="cpu forward"),
            ):
                forward = tagger.load_forward(Path(folder), "model.int8.onnx")
        self.assertEqual(forward, "cpu forward")


SENTENCES_WITHOUT_A_NAME = [
    "I copied {} from the console yesterday.",
    "The admin page showed {} only once.",
    "I pasted {} into the terminal by mistake.",
    "She gave me {} for the staging account.",
    "{} is the one we use in production.",
    "先用 {} 測試看看",
]


@unittest.skipUnless(
    os.environ.get("PII_TAGGER_DIR"), "PII_TAGGER_DIR names no exported tagger"
)
class ExportedTaggerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = tagger.TaggerModel(asset_dir())

    def test_a_handle_and_a_key_are_found_and_a_docs_url_is_not(self) -> None:
        key = "AKIA" + "Q3EGRZ7MXN2PLW4T"
        text = f"author=mchen pushed with {key}; see https://docs.python.org/3/library/re.html"
        labels = {
            (text[cast(int, span["start"]) : cast(int, span["end"])], span["label"])
            for span in self.model.predict(text)
        }
        self.assertIn(("mchen", "private_username"), labels)
        self.assertIn((key, "secret"), labels)
        self.assertFalse(any(label == "private_url" for _, label in labels))

    def test_a_secret_in_a_sentence_is_found_when_no_word_names_it(self) -> None:
        """The first build of 2026.12 lost most of these: its models had only seen named secrets."""
        picker = random.Random(5)
        letters = string.ascii_letters + string.digits
        for sentence in SENTENCES_WITHOUT_A_NAME:
            values = ["".join(picker.choices(letters, k=38)) + "a7" for _ in range(10)]
            found = [
                any(
                    span["label"] == "secret"
                    for span in self.model.predict(sentence.format(value))
                )
                for value in values
            ]
            with self.subTest(sentence=sentence):
                self.assertGreaterEqual(sum(found), 9)

    def test_an_unnamed_commit_in_terminal_output_is_no_secret(self) -> None:
        picker = random.Random(6)
        commits = ["".join(picker.choices("0123456789abcdef", k=40)) for _ in range(20)]
        text = "".join(f"{commit}\trefs/heads/main\n" for commit in commits)
        labels = [span["label"] for span in self.model.predict(text)]
        self.assertNotIn("secret", labels)

    def test_a_long_text_spans_several_windows(self) -> None:
        text = "今天天氣很好。" * 200 + "聯絡王小明 0912-345-678。"
        spans = self.model.predict(text)
        self.assertTrue(any(span["label"] == "private_phone" for span in spans))

    def test_a_window_tags_the_same_beside_any_neighbour(self) -> None:
        window = (
            "author=mchen pushed with AKIA" + "Q3EGRZ7MXN2PLW4T, ask Wang Xiaoming.\n"
        )
        filler = "今天天氣很好。" * 57
        alone = self.model.tag(window)
        beside = [
            {
                **span,
                "start": span["start"] - len(filler),
                "end": span["end"] - len(filler),
            }
            for span in self.model.tag(filler + window)
            if span["start"] >= len(filler)
        ]
        self.assertTrue(alone)
        self.assertEqual(alone, beside)


if __name__ == "__main__":
    unittest.main()
