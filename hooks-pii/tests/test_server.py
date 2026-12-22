from __future__ import annotations

import contextlib
import http.client
import importlib.util
import io
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections.abc import Generator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar, cast
from unittest import TestCase
from unittest.mock import patch

SERVER_DIR = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER_DIR))

MODULE_PATH = SERVER_DIR / "server.py"
MODULE_SPEC = importlib.util.spec_from_file_location("pii_server", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise RuntimeError(f"cannot load server module: {MODULE_PATH}")
PII_SERVER = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(PII_SERVER)


class PiiServerModeTests(TestCase):
    def test_default_mode_is_tagger(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(PII_SERVER.resolve_mode(), "tagger")

    def test_environment_selects_openai_mode(self) -> None:
        with patch.dict(os.environ, {"PII_SERVER_MODE": "openai"}, clear=True):
            self.assertEqual(PII_SERVER.resolve_mode(), "openai")

    def test_argument_overrides_environment(self) -> None:
        with patch.dict(os.environ, {"PII_SERVER_MODE": "openai"}, clear=True):
            self.assertEqual(PII_SERVER.resolve_mode("redact"), "redact")

    def test_invalid_mode_fails_explicitly(self) -> None:
        with self.assertRaisesRegex(ValueError, "PII_SERVER_MODE"):
            PII_SERVER.resolve_mode("unknown")

    def test_health_payload_identifies_mode_and_device(self) -> None:
        model = type("Model", (), {"device": "mps"})()
        self.assertEqual(
            PII_SERVER.health_payload("redact", model),
            {
                "status": "ok",
                "mode": "redact",
                "device": "mps",
                "busy": False,
                "version": "",
            },
        )
        self.assertEqual(
            PII_SERVER.health_payload("openai", model),
            {
                "status": "ok",
                "mode": "openai",
                "device": "cpu",
                "busy": False,
                "version": "",
            },
        )
        tagger = type("Model", (), {"device": "neural_engine"})()
        self.assertEqual(
            PII_SERVER.health_payload("tagger", tagger)["device"], "neural_engine"
        )

    def test_health_payload_carries_the_busy_flag(self) -> None:
        self.assertEqual(
            PII_SERVER.health_payload("rules", PII_SERVER.RulesModel(), busy=True),
            {
                "status": "ok",
                "mode": "rules",
                "device": "cpu",
                "busy": True,
                "version": "",
            },
        )

    def test_health_payload_carries_the_code_version(self) -> None:
        payload = PII_SERVER.health_payload(
            "rules", PII_SERVER.RulesModel(), version="abc123"
        )

        self.assertEqual(payload["version"], "abc123")

    def test_environment_selects_rules_mode(self) -> None:
        with patch.dict(os.environ, {"PII_SERVER_MODE": "rules"}, clear=True):
            self.assertEqual(PII_SERVER.resolve_mode(), "rules")

    def test_rules_mode_reports_no_accelerator(self) -> None:
        self.assertEqual(
            PII_SERVER.health_payload("rules", PII_SERVER.RulesModel()),
            {
                "status": "ok",
                "mode": "rules",
                "device": "cpu",
                "busy": False,
                "version": "",
            },
        )


class BodyCapTests(TestCase):
    def test_default_cap_is_two_mebibytes(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(PII_SERVER.max_body_bytes(), 2 * 1024 * 1024)

    def test_environment_raises_the_cap(self) -> None:
        with patch.dict(os.environ, {"PII_MAX_BODY_BYTES": "4096"}):
            self.assertEqual(PII_SERVER.max_body_bytes(), 4096)

    def test_malformed_setting_falls_back_to_the_default(self) -> None:
        with patch.dict(os.environ, {"PII_MAX_BODY_BYTES": "not-a-number"}):
            self.assertEqual(PII_SERVER.max_body_bytes(), 2 * 1024 * 1024)

    def test_non_positive_setting_falls_back_to_the_default(self) -> None:
        with patch.dict(os.environ, {"PII_MAX_BODY_BYTES": "0"}):
            self.assertEqual(PII_SERVER.max_body_bytes(), 2 * 1024 * 1024)


class ScanCapTests(TestCase):
    def test_default_cap_is_256_kibibytes(self) -> None:
        """The model runs about 9 ms per KB and the hook waits 5 s, so the cap holds
        a scan inside that budget with one scan queued behind it."""
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(PII_SERVER.scan_max_chars(), 256 * 1024)

    def test_environment_raises_the_cap(self) -> None:
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "4096"}):
            self.assertEqual(PII_SERVER.scan_max_chars(), 4096)

    def test_malformed_setting_falls_back_to_the_default(self) -> None:
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "not-a-number"}):
            self.assertEqual(PII_SERVER.scan_max_chars(), 256 * 1024)

    def test_non_positive_setting_falls_back_to_the_default(self) -> None:
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "0"}):
            self.assertEqual(PII_SERVER.scan_max_chars(), 256 * 1024)

    def test_the_cap_counts_the_text_not_the_json_around_it(self) -> None:
        """A payload whose escaping inflates the body still scans when its text fits."""
        text = 'x"' * 50  # 100 characters, and the escaping makes the body longer
        payload = json.dumps({"prompt": text}).encode()
        self.assertGreater(len(payload), 100)
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "100"}):
            self.assertEqual(
                PII_SERVER.answer(
                    payload,
                    PII_SERVER.Policy(
                        mode="prompt",
                        level="standard",
                        allow_labels="",
                        action_mode="warn",
                        allow_bypass="1",
                        server_mode="rules",
                    ),
                    "rules",
                    PII_SERVER.scan_max_chars(),
                    lambda text: ([], 1),
                ),
                "\x1e\x1e",
            )

    def test_one_character_past_the_cap_is_refused(self) -> None:
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "100"}):
            with self.assertRaises(PII_SERVER.HookError) as raised:
                PII_SERVER.answer(
                    json.dumps({"prompt": "x" * 101}).encode(),
                    PII_SERVER.Policy(
                        mode="prompt",
                        level="standard",
                        allow_labels="",
                        action_mode="warn",
                        allow_bypass="1",
                        server_mode="rules",
                    ),
                    "rules",
                    PII_SERVER.scan_max_chars(),
                    lambda text: ([], 1),
                )
        self.assertEqual(raised.exception.status, 413)


class ScanQueueTests(TestCase):
    """The queue's own contract, with no socket and no model in the way."""

    def take(self, queue: Any, taken: list[str], name: str) -> None:
        with queue.hold():
            taken.append(name)

    def test_a_free_queue_hands_the_slot_straight_over(self) -> None:
        queue = PII_SERVER.ScanQueue()
        self.assertFalse(queue.busy)
        with queue.hold():
            self.assertTrue(queue.busy)
        self.assertFalse(queue.busy)

    def test_one_caller_waits_for_the_running_scan(self) -> None:
        queue = PII_SERVER.ScanQueue()
        taken: list[str] = []
        with queue.hold():
            waiter = threading.Thread(target=self.take, args=(queue, taken, "second"))
            waiter.start()
            self.assertTrue(wait_until(lambda: queue.waiting == 1))
            self.assertEqual(taken, [])
        waiter.join(timeout=5)
        self.assertEqual(taken, ["second"])
        self.assertFalse(queue.busy)

    def test_a_caller_past_the_depth_is_refused(self) -> None:
        queue = PII_SERVER.ScanQueue()
        taken: list[str] = []
        with queue.hold():
            waiter = threading.Thread(target=self.take, args=(queue, taken, "second"))
            waiter.start()
            self.assertTrue(wait_until(lambda: queue.waiting == 1))
            with self.assertRaises(PII_SERVER.HookError) as raised, queue.hold():
                taken.append("third")
            self.assertEqual(raised.exception.status, 503)
            self.assertIn("1 caller already waits", raised.exception.detail)
            self.assertEqual(queue.waiting, 1)
        waiter.join(timeout=5)
        self.assertEqual(taken, ["second"])

    def test_the_depth_is_the_only_knob_on_the_wait(self) -> None:
        queue = PII_SERVER.ScanQueue(depth=2)
        taken: list[str] = []
        with queue.hold():
            waiters = [
                threading.Thread(target=self.take, args=(queue, taken, name))
                for name in ("second", "third")
            ]
            for waiter in waiters:
                waiter.start()
            self.assertTrue(wait_until(lambda: queue.waiting == 2))
            with self.assertRaises(PII_SERVER.HookError) as raised, queue.hold():
                taken.append("fourth")
        self.assertIn("2 callers already wait", raised.exception.detail)
        for waiter in waiters:
            waiter.join(timeout=5)
        self.assertEqual(sorted(taken), ["second", "third"])

    def test_the_slot_survives_a_raising_body(self) -> None:
        queue = PII_SERVER.ScanQueue()
        with self.assertRaises(RuntimeError), queue.hold():
            raise RuntimeError("the scan exploded")
        self.assertFalse(queue.busy)
        taken: list[str] = []
        self.take(queue, taken, "after")
        self.assertEqual(taken, ["after"])


class RulesModelTests(TestCase):
    def test_empty_input_returns_no_spans(self) -> None:
        self.assertEqual(PII_SERVER.RulesModel().predict(""), [])

    def test_secret_is_found_without_a_checkpoint(self) -> None:
        spans = PII_SERVER.RulesModel().predict(
            "Staging key sk_live_9Kx3Lm2Qp7Yt4Nf8Rw1Zc6Vb sits in .env."
        )
        self.assertEqual([span["label"] for span in spans], ["secret"])

    def test_email_and_phone_are_found(self) -> None:
        spans = PII_SERVER.RulesModel().predict(
            "Ping dana.reyes@example.org or +1 (415) 555-0134."
        )
        self.assertEqual(
            sorted(span["label"] for span in spans),
            ["private_email", "private_phone"],
        )

    def test_person_name_is_not_found(self) -> None:
        self.assertEqual(
            PII_SERVER.RulesModel().predict("Add Avery Coleman to the invite."),
            [],
        )

    def test_rules_module_pulls_no_model_framework(self) -> None:
        probe = (
            "import sys; sys.path.insert(0, %r); from rules import engine; "
            "print(sorted(m for m in ('torch', 'numpy', 'onnxruntime', 'tokenizers') "
            "if m in sys.modules))" % str(SERVER_DIR)
        )
        result = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        )
        self.assertEqual(result.stdout.strip(), "[]")

    def test_server_module_pulls_no_model_framework(self) -> None:
        probe = (
            "import importlib.util, sys; sys.path.insert(0, %r); "
            "spec = importlib.util.spec_from_file_location('pii_server', %r); "
            "module = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(module); "
            "print(sorted(m for m in ('torch', 'numpy', 'onnxruntime', 'tokenizers') "
            "if m in sys.modules))" % (str(SERVER_DIR), str(MODULE_PATH))
        )
        result = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        )
        self.assertEqual(result.stdout.strip(), "[]")

    def test_rules_mode_stays_free_of_the_model_frameworks(self) -> None:
        probe = (
            "import importlib.util, sys; sys.path.insert(0, %r); "
            "spec = importlib.util.spec_from_file_location('pii_server', %r); "
            "module = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(module); "
            "module.load_selected_model('rules').predict('Ping dana@example.org.'); "
            "print(sorted(m for m in ('torch', 'numpy', 'onnxruntime', 'tokenizers') "
            "if m in sys.modules))" % (str(SERVER_DIR), str(MODULE_PATH))
        )
        result = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        )
        self.assertEqual(result.stdout.strip(), "[]")


class StubRedactModel:
    """Records what server.py forwards to the Redact constructor."""

    created: ClassVar[list[StubRedactModel]] = []

    def __init__(self, cache_dir: Path, requested_device: str | None) -> None:
        self.cache_dir = cache_dir
        self.requested_device = requested_device
        StubRedactModel.created.append(self)


ASSET_DIRECTORY = Path("/nonexistent/redact-assets")


@contextlib.contextmanager
def stubbed_redact_module() -> Generator[None]:
    """Swap in a Redact module, so the test needs no 88 MB checkpoint."""
    stub_module = types.ModuleType("detectors.redact_torch")
    setattr(stub_module, "RedactModel", StubRedactModel)
    setattr(stub_module, "ensure_assets", lambda: ASSET_DIRECTORY)
    StubRedactModel.created = []
    with patch.dict(sys.modules, {"detectors.redact_torch": stub_module}):
        yield


class StubLiteRedactModel:
    """Records what server.py forwards to the LiteRT constructor."""

    created: ClassVar[list[StubLiteRedactModel]] = []

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        StubLiteRedactModel.created.append(self)


@contextlib.contextmanager
def stubbed_lite_module() -> Generator[None]:
    """Swap in the LiteRT backend, so the test needs no 23 MB graph."""
    stub_module = types.ModuleType("detectors.redact")
    setattr(stub_module, "LitertRedactModel", StubLiteRedactModel)
    setattr(stub_module, "ensure_assets", lambda: ASSET_DIRECTORY)
    StubLiteRedactModel.created = []
    with patch.dict(sys.modules, {"detectors.redact": stub_module}):
        yield


class StubTaggerModel:
    """Records the folder server.py hands the bilingual tagger."""

    created: ClassVar[list[Path]] = []

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        StubTaggerModel.created.append(folder)


@contextlib.contextmanager
def stubbed_tagger_module() -> Generator[None]:
    """Swap in the tagger, so the test needs no 35M-parameter release."""
    stub_module = types.ModuleType("detectors.tagger")
    setattr(stub_module, "TaggerModel", StubTaggerModel)
    setattr(stub_module, "asset_dir", lambda: ASSET_DIRECTORY)
    StubTaggerModel.created = []
    with patch.dict(sys.modules, {"detectors.tagger": stub_module}):
        yield


class ModelSelectionTests(TestCase):
    def test_openai_mode_builds_the_model_from_the_asset_directory(self) -> None:
        stub_module = types.ModuleType("detectors.privacy_filter")
        built: list[Path] = []

        class StubModel:
            def __init__(self, cache_dir: Path) -> None:
                built.append(cache_dir)

        setattr(stub_module, "Model", StubModel)
        setattr(stub_module, "ensure_assets", lambda: ASSET_DIRECTORY)
        with patch.dict(sys.modules, {"detectors.privacy_filter": stub_module}):
            model = PII_SERVER.load_selected_model("openai")

        self.assertIsInstance(model, StubModel)
        self.assertEqual(built, [ASSET_DIRECTORY])

    def test_redact_mode_builds_the_litert_model_from_the_asset_directory(self) -> None:
        """`redact` is what a fresh install selects, so it has to be the backend
        that fetches its own assets rather than the one that needs a checkpoint."""
        with stubbed_lite_module():
            model = PII_SERVER.load_selected_model("redact")

        self.assertIsInstance(model, StubLiteRedactModel)
        self.assertEqual(StubLiteRedactModel.created[0].cache_dir, ASSET_DIRECTORY)

    def test_tagger_mode_builds_the_tagger_from_the_asset_directory(self) -> None:
        """The default mode, and the only one that reads the release's asset folder."""
        with stubbed_tagger_module():
            model = PII_SERVER.load_selected_model("tagger")

        self.assertIsInstance(model, StubTaggerModel)
        self.assertEqual(StubTaggerModel.created, [ASSET_DIRECTORY])

    def test_redact_torch_mode_defaults_the_requested_device_to_auto(self) -> None:
        with stubbed_redact_module(), patch.dict(os.environ, {}, clear=True):
            model = PII_SERVER.load_selected_model("redact-torch")

        self.assertIs(model, StubRedactModel.created[0])
        self.assertEqual(StubRedactModel.created[0].cache_dir, ASSET_DIRECTORY)
        self.assertEqual(StubRedactModel.created[0].requested_device, "auto")

    def test_redact_torch_mode_forwards_the_requested_device(self) -> None:
        with (
            stubbed_redact_module(),
            patch.dict(os.environ, {"REDACT_DEVICE": "cpu"}, clear=True),
        ):
            PII_SERVER.load_selected_model("redact-torch")

        self.assertEqual(StubRedactModel.created[0].requested_device, "cpu")

    def test_server_directory_is_added_to_the_import_path(self) -> None:
        server_directory = str(SERVER_DIR)
        without_server_directory = [
            entry for entry in sys.path if entry != server_directory
        ]
        self.assertNotIn(server_directory, without_server_directory)

        with patch.object(sys, "path", without_server_directory):
            model = PII_SERVER.load_selected_model("rules")
            self.assertIn(server_directory, sys.path)

        self.assertIsInstance(model, PII_SERVER.RulesModel)

    def test_server_directory_is_not_added_when_it_is_already_there(self) -> None:
        server_directory = str(SERVER_DIR)
        present_already = sys.path.count(server_directory)
        self.assertGreater(present_already, 0)

        with patch.object(sys, "path", [server_directory, *sys.path]):
            PII_SERVER.load_selected_model("rules")
            self.assertEqual(sys.path.count(server_directory), present_already + 1)


def free_port() -> int:
    """A port nothing is listening on. Racy by nature; adequate for a test."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def wait_until(predicate: Any, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def request_json(
    port: int, method: str, path: str, body: bytes | None = None
) -> tuple[int, Any]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        connection.request(method, path, body=body)
        response = connection.getresponse()
        return response.status, json.loads(response.read().decode("utf-8"))
    finally:
        connection.close()


def declared_length_request(
    port: int, content_length: str, path: str = "/"
) -> tuple[int, Any]:
    """Declare a Content-Length, send no body, and read the answer.

    A handler that reads the declared body before it answers blocks here, so any
    reply at all proves the status came back ahead of the read.
    """
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.putrequest("POST", path)
        connection.putheader("Content-Length", content_length)
        connection.endheaders()
        response = connection.getresponse()
        return response.status, json.loads(response.read().decode("utf-8"))
    finally:
        connection.close()


def wait_for_health(port: int, timeout: float = 20.0) -> tuple[int, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            status, payload = request_json(port, "GET", "/health")
        except OSError:
            time.sleep(0.05)
            continue
        if status == 200:
            return status, payload
        time.sleep(0.05)
    raise AssertionError(f"the server on port {port} never answered /health")


class HandlerRequestTests(TestCase):
    """Drive the real handler over a real socket on an ephemeral port."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), PII_SERVER.Handler)
        cls.port = int(cls.server.server_address[1])
        cls.serving_thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True
        )
        cls.serving_thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.serving_thread.join(timeout=2)

    def setUp(self) -> None:
        PII_SERVER.Handler.mode = "rules"
        PII_SERVER.Handler.model = PII_SERVER.RulesModel()
        PII_SERVER.Handler.version = "abc123"
        self.server_log = io.StringIO()
        redirect = contextlib.redirect_stderr(self.server_log)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def request(self, method: str, path: str, body: bytes | None = None):
        return request_json(self.port, method, path, body)

    def post_text(self, text: str):
        return self.request("POST", "/", json.dumps({"text": text}).encode("utf-8"))

    def test_health_endpoint_reports_the_rules_mode(self) -> None:
        self.assertEqual(
            self.request("GET", "/health"),
            (
                200,
                {
                    "status": "ok",
                    "mode": "rules",
                    "device": "cpu",
                    "busy": False,
                    "version": "abc123",
                },
            ),
        )

    def test_unknown_path_is_not_found(self) -> None:
        self.assertEqual(self.request("GET", "/spans"), (404, {"error": "not found"}))

    def test_each_request_is_logged_with_its_mode(self) -> None:
        self.request("GET", "/health")

        self.assertEqual(
            self.server_log.getvalue().strip(),
            '[rules] 127.0.0.1 "GET /health HTTP/1.1" 200 -',
        )

    def test_empty_body_is_rejected(self) -> None:
        self.assertEqual(self.request("POST", "/", b""), (400, {"error": "empty body"}))

    def test_malformed_json_is_rejected(self) -> None:
        status, payload = self.request("POST", "/", b"{not json")

        self.assertEqual(status, 400)
        self.assertTrue(payload["error"].startswith("bad request: "), payload)

    def test_missing_text_field_is_rejected(self) -> None:
        status, payload = self.request("POST", "/", b'{"other": "value"}')

        self.assertEqual(status, 400)
        self.assertEqual(payload["error"], "bad request: 'text'")

    def test_non_string_text_is_rejected(self) -> None:
        self.assertEqual(
            self.request("POST", "/", b'{"text": 42}'),
            (400, {"error": "bad request: text must be a string"}),
        )

    def test_non_object_json_body_is_rejected(self) -> None:
        for body in (b'"hello"', b"[1,2,3]", b"null", b"42", b"true"):
            with self.subTest(body=body):
                self.assertEqual(
                    self.request("POST", "/", body),
                    (400, {"error": "bad request: body must be a JSON object"}),
                )

    def test_non_numeric_content_length_is_rejected(self) -> None:
        self.assertEqual(
            declared_length_request(self.port, "abc"),
            (400, {"error": "invalid Content-Length"}),
        )

    def test_hook_drops_the_request_when_the_length_is_unreadable(self) -> None:
        """The status is the answer for both paths: /hook scans nothing and stops."""
        self.assertEqual(
            declared_length_request(self.port, "abc", "/hook"),
            (400, {"error": "invalid Content-Length"}),
        )

    def test_declared_body_above_the_cap_is_answered_before_the_read(self) -> None:
        with patch.dict(os.environ, {"PII_MAX_BODY_BYTES": "64"}):
            self.assertEqual(
                declared_length_request(self.port, "65"),
                (
                    413,
                    {"error": "request body of 65 bytes exceeds the 64 byte limit"},
                ),
            )

    def test_body_at_the_cap_is_read_and_judged_on_its_content(self) -> None:
        with patch.dict(os.environ, {"PII_MAX_BODY_BYTES": "64"}):
            status, payload = self.request("POST", "/", b"x" * 64)

        self.assertEqual(status, 400)
        self.assertTrue(payload["error"].startswith("bad request: "), payload)

    def test_health_reports_busy_while_a_request_holds_the_lock(self) -> None:
        holding = threading.Event()
        release = threading.Event()

        class BlockingModel:
            device = "cpu"

            def predict(self, text: str) -> list[dict]:
                holding.set()
                release.wait(timeout=10)
                return []

        PII_SERVER.Handler.model = BlockingModel()
        caller = threading.Thread(
            target=self.post_text, args=("anything",), daemon=True
        )
        caller.start()
        try:
            self.assertTrue(holding.wait(timeout=5))
            self.assertEqual(
                self.request("GET", "/health"),
                (
                    200,
                    {
                        "status": "ok",
                        "mode": "rules",
                        "device": "cpu",
                        "busy": True,
                        "version": "abc123",
                    },
                ),
            )
        finally:
            release.set()
            caller.join(timeout=10)

        self.assertFalse(self.request("GET", "/health")[1]["busy"])

    def test_a_stalled_connection_is_dropped_by_the_handler_timeout(self) -> None:
        with patch.object(PII_SERVER.Handler, "timeout", 0.3):
            connection = socket.create_connection(("127.0.0.1", self.port), timeout=10)
            try:
                connection.sendall(
                    b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 50\r\n\r\n"
                )
                started = time.monotonic()
                self.assertEqual(connection.recv(1024), b"")
                elapsed = time.monotonic() - started
            finally:
                connection.close()

        self.assertLess(elapsed, 5)

    def test_model_rejection_becomes_request_entity_too_large(self) -> None:
        class RejectingModel:
            device = "cpu"

            def predict(self, text: str) -> list[dict]:
                raise ValueError("input exceeds max 4 tokens")

        PII_SERVER.Handler.model = RejectingModel()
        self.assertEqual(
            self.post_text("a b c d e"),
            (413, {"error": "input exceeds max 4 tokens"}),
        )

    def test_empty_text_is_not_the_same_as_an_empty_body(self) -> None:
        status, payload = self.post_text("")

        self.assertEqual(status, 200)
        self.assertEqual(payload["spans"], [])

    def test_a_crowd_of_callers_shares_one_scan_slot(self) -> None:
        """One scan runs, four wait, the rest are refused. The model never runs two."""
        release = threading.Event()
        entered = threading.Event()

        class HeldModel:
            device = "cpu"

            def __init__(self) -> None:
                self.active = 0
                self.peak = 0
                self.guard = threading.Lock()

            def predict(self, text: str) -> list[dict]:
                with self.guard:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                entered.set()
                release.wait(timeout=5)
                with self.guard:
                    self.active -= 1
                return [{"start": 0, "end": len(text), "label": "echo", "text": text}]

        held_model = HeldModel()
        PII_SERVER.Handler.model = held_model
        answers: list[tuple[int, int, Any]] = []

        def ask(index: int) -> None:
            status, payload = self.post_text(f"request {index}")
            answers.append((index, status, payload))

        first = threading.Thread(target=ask, args=(0,))
        first.start()
        self.assertTrue(entered.wait(timeout=5), "the first scan never started")
        rest = [threading.Thread(target=ask, args=(index,)) for index in range(1, 6)]
        for caller in rest:
            caller.start()
        # The refusal answers without touching the model, so it lands while the
        # holder is still inside predict. The four waiters cannot: they wait.
        self.assertTrue(
            wait_until(lambda: len(answers) == 1), "the queue never refused anyone"
        )
        release.set()
        for caller in rest:
            caller.join(timeout=5)
        first.join(timeout=5)

        self.assertEqual(held_model.peak, 1)
        served = [item for item in answers if item[1] == 200]
        refused = [item for item in answers if item[1] == 503]
        self.assertEqual((len(served), len(refused)), (5, 1))
        self.assertEqual(
            sorted(
                (index, [span["text"] for span in payload["spans"]])
                for index, _, payload in served
            ),
            sorted((item[0], [f"request {item[0]}"]) for item in served),
        )
        for _, _, payload in refused:
            self.assertIn("4 callers already wait for it", payload["error"])

    def test_lock_is_released_when_the_model_raises(self) -> None:
        class ExplodingModel:
            device = "cpu"

            def predict(self, text: str) -> list[dict]:
                raise ValueError("model exploded")

        PII_SERVER.Handler.model = ExplodingModel()
        for _ in range(3):
            self.assertEqual(
                self.post_text("anything"),
                (413, {"error": "model exploded"}),
            )

        PII_SERVER.Handler.model = PII_SERVER.RulesModel()
        self.assertEqual(self.post_text("nothing sensitive here")[0], 200)
        self.assertFalse(PII_SERVER.Handler.scans.busy)

    def test_a_model_shape_failure_becomes_internal_server_error(self) -> None:
        shape_error = "model output shape (4, 13) does not match 13 labels"

        class BrokenModel:
            device = "cpu"

            def predict(self, text: str) -> list[dict]:
                raise RuntimeError(shape_error)

        PII_SERVER.Handler.model = BrokenModel()
        self.assertEqual(self.post_text("anything"), (500, {"error": shape_error}))
        self.assertIn(shape_error, self.server_log.getvalue())

        PII_SERVER.Handler.model = PII_SERVER.RulesModel()
        self.assertEqual(self.post_text("nothing sensitive here")[0], 200)

    def test_a_client_that_leaves_before_the_answer_is_logged_not_traced(self) -> None:
        """A swallowed disconnect handler fails silently, so drive a real one.

        The client hangs up between the request and the answer, which is the
        ordinary case the handler exists for.
        """
        reached_model = threading.Event()
        release_model = threading.Event()

        class SignallingModel:
            device = "cpu"

            def predict(self, text: str) -> list[dict]:
                reached_model.set()
                release_model.wait(timeout=10)
                return []

        PII_SERVER.Handler.model = SignallingModel()
        connection = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        try:
            body = json.dumps({"text": "nothing sensitive here"}).encode("utf-8")
            connection.sendall(
                b"POST / HTTP/1.0\r\nHost: 127.0.0.1\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            self.assertTrue(
                reached_model.wait(timeout=5), "the request never reached the model"
            )

            # Leave without reading the answer. SO_LINGER 0 sends a reset, so
            # the server's write fails rather than racing the close.
            connection.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
            connection.close()
            release_model.set()

            self.assertTrue(
                wait_until(
                    lambda: (
                        "client disconnected before the response"
                        in self.server_log.getvalue()
                    )
                ),
                self.server_log.getvalue(),
            )
        finally:
            release_model.set()
            with contextlib.suppress(OSError):
                connection.close()

        self.assertNotIn("Traceback", self.server_log.getvalue())
        self.assertEqual(self.post_text("nothing sensitive here")[0], 200)

    def test_post_returns_spans_and_processing_time(self) -> None:
        status, payload = self.post_text("Ping dana.reyes@example.org today.")

        self.assertEqual(status, 200)
        self.assertEqual(
            [span["label"] for span in payload["spans"]], ["private_email"]
        )
        self.assertIsInstance(payload["processing_ms"], int)
        self.assertGreaterEqual(payload["processing_ms"], 0)

    def post_hook(self, payload: bytes, **headers: str) -> tuple[int, str]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            connection.request("POST", "/hook", body=payload, headers=headers)
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            connection.close()

    def test_hook_answers_a_clean_payload_with_two_empty_outputs(self) -> None:
        self.assertEqual(
            self.post_hook(b'{"prompt": "nothing sensitive here"}'), (200, "\x1e\x1e")
        )

    def test_hook_reads_the_policy_from_the_headers(self) -> None:
        payload = b'{"prompt": "Ping dana.reyes@example.org today."}'

        status, body = self.post_hook(payload, **{"X-Pii-Mode": "prompt"})
        stdout, stderr, _ = body.split("\x1e")
        self.assertEqual(status, 200)
        self.assertIn(
            "private_email(moderate): da...rg", json.loads(stdout)["systemMessage"]
        )
        self.assertEqual(stderr, "")

        status, body = self.post_hook(payload, **{"X-Pii-Level": "relaxed"})
        self.assertEqual(
            (status, body),
            (200, "\x1ePII below level: [private_email(moderate)] da...rg\n\x1e"),
        )

    def test_hook_refuses_a_caller_that_wants_another_mode(self) -> None:
        self.assertEqual(
            self.post_hook(b'{"prompt": "x"}', **{"X-Pii-Server-Mode": "tagger"}),
            (409, "rules"),
        )

    def test_hook_refuses_an_unparsable_payload(self) -> None:
        self.assertEqual(self.post_hook(b"{not json"), (422, ""))

    def test_a_hook_scan_is_logged_without_its_text(self) -> None:
        payload = json.dumps(
            {
                "hook_event_name": "PostToolUse",
                "tool_name": "Bash",
                "tool_use_id": "toolu_01ABC",
                "tool_response": {"stdout": "nothing sensitive here"},
            }
        ).encode()
        self.assertEqual(self.post_hook(payload)[0], 200)

        log = self.server_log.getvalue()
        self.assertRegex(
            log,
            r"scan \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
            r" event=PostToolUse tool=Bash id=toolu_01ABC status=200",
        )
        self.assertNotIn("nothing sensitive here", log)

    def test_a_refused_hook_call_is_logged_with_its_status(self) -> None:
        payload = b'{"hook_event_name": "PostToolUse" broken'
        self.assertEqual(self.post_hook(payload)[0], 422)

        self.assertRegex(
            self.server_log.getvalue(),
            r"scan \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
            r" event=- tool=- id=- status=422",
        )

    def test_hook_refuses_a_payload_far_above_the_cap_before_the_read(self) -> None:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            with patch.dict(os.environ, {"PII_MAX_BODY_BYTES": "64"}):
                connection.putrequest("POST", "/hook")
                connection.putheader("Content-Length", "257")
                connection.endheaders()
                response = connection.getresponse()
            self.assertEqual((response.status, response.read()), (413, b""))
        finally:
            connection.close()

    def test_hook_refuses_a_text_above_the_scan_cap_for_a_model_without_rules(
        self,
    ) -> None:
        """The redact and openai backends carry no cheap layer, so the text is refused."""

        class NoRulesModel:
            device = "cpu"

            def predict(self, text: str) -> list[dict]:
                return []

        PII_SERVER.Handler.model = NoRulesModel()
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "64"}):
            self.assertEqual(
                self.post_hook(json.dumps({"prompt": "x" * 100}).encode()), (413, "")
            )

    def test_hook_reports_the_rules_over_a_text_above_the_scan_cap(self) -> None:
        """The rules cost nothing beside the model, so a long text still gets them."""
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "64"}):
            status, body = self.post_hook(json.dumps({"prompt": "x" * 100}).encode())

        self.assertEqual(status, 200)
        message = json.loads(body.split("\x1e")[0])["systemMessage"]
        self.assertIn("no secret or card was found", message)
        self.assertIn("The deep scan did not run", message)
        self.assertIn(
            "the scan cap is 64 characters and this text is 100 characters", message
        )

    def test_hook_blocks_on_a_rule_hit_inside_a_text_above_the_scan_cap(self) -> None:
        """A rule hit is complete coverage of its own label, so it can carry a block."""
        payload = json.dumps({"prompt": "key AKIA" + "Q3EGRZ7MXN2PLW4T " + "x" * 100})
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "64"}):
            status, body = self.post_hook(
                payload.encode(), **{"X-Pii-Action-Mode": "block"}
            )

        self.assertEqual(status, 200)
        decision = json.loads(body.split("\x1e")[0])
        self.assertIn("secret(critical)", decision["reason"])
        self.assertIn("The deep scan did not run", decision["reason"])

    def test_hook_refuses_a_clean_text_above_the_scan_cap_in_block_mode(self) -> None:
        """Block mode needs the whole text, and the deep scan never saw this one."""
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "64"}):
            self.assertEqual(
                self.post_hook(
                    json.dumps({"prompt": "x" * 100}).encode(),
                    **{"X-Pii-Action-Mode": "block"},
                ),
                (413, ""),
            )

    def test_detect_refuses_a_text_above_the_scan_cap(self) -> None:
        """The plain endpoint drives the same model, so it answers to the same cap."""
        with patch.dict(os.environ, {"PII_SCAN_MAX_CHARS": "64"}):
            status, body = self.post_text("x" * 100)
        self.assertEqual(status, 413)
        self.assertIn("character scan limit", body["error"])

    def test_hook_maps_model_failures_to_statuses(self) -> None:
        class FailingModel:
            device = "cpu"

            def __init__(self, error: Exception) -> None:
                self.error = error

            def predict(self, text: str) -> list[dict]:
                raise self.error

        for error, status in (
            (ValueError("too long"), 413),
            (RuntimeError("bad shape"), 500),
        ):
            with self.subTest(status=status):
                PII_SERVER.Handler.model = FailingModel(error)
                self.assertEqual(self.post_hook(b'{"prompt": "x"}'), (status, ""))
        self.assertIn("model failure: bad shape", self.server_log.getvalue())


class StubServer:
    """Stands in for NoLookupHTTPServer so main() never binds a socket."""

    def __init__(self, interrupt_on_serve: bool = False) -> None:
        self.interrupt_on_serve = interrupt_on_serve
        self.bound_address: tuple[str, int] | None = None
        self.handler: type | None = None
        self.serve_forever_called = False
        self.shutdown_called = False
        self.shutdown_thread: threading.Thread | None = None
        self.closed = False

    def build(self, address: tuple[str, int], handler: type) -> StubServer:
        self.bound_address = address
        self.handler = handler
        return self

    def serve_forever(self) -> None:
        self.serve_forever_called = True
        if self.interrupt_on_serve:
            raise KeyboardInterrupt

    def shutdown(self) -> None:
        self.shutdown_thread = threading.current_thread()
        self.shutdown_called = True

    def server_close(self) -> None:
        self.closed = True


class BindTests(TestCase):
    def test_binding_skips_the_reverse_lookup_of_the_host(self) -> None:
        # HTTPServer.server_bind names the server with socket.getfqdn(host). On a
        # macos-15 runner that lookup took 35 s, past the hook's wait for a cold start.
        with patch.object(socket, "getfqdn", side_effect=AssertionError("lookup")):
            server = PII_SERVER.NoLookupHTTPServer(("127.0.0.1", 0), PII_SERVER.Handler)
        self.addCleanup(server.server_close)

        self.assertEqual(server.server_name, "127.0.0.1")
        self.assertEqual(server.server_port, server.server_address[1])

    def test_private_socket_serves_health_and_limits_permissions(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            path = Path(directory) / "pii.sock"
            handler = type(
                "UnixTestHandler",
                (PII_SERVER.Handler,),
                {"mode": "rules", "model": None},
            )
            with PII_SERVER.PrivateSocketServer(str(path), handler) as server:
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                worker = threading.Thread(target=server.serve_forever)
                worker.start()
                try:
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(2)
                        client.connect(str(path))
                        client.sendall(b"GET /health HTTP/1.0\r\n\r\n")
                        with client.makefile("rb") as response:
                            self.assertIn(b'"status": "ok"', response.read())
                finally:
                    server.shutdown()
                    worker.join(timeout=2)


class MainWiringTests(TestCase):
    def test_termination_signals_are_wired_to_server_shutdown(self) -> None:
        stub = StubServer()
        with (
            patch.object(sys, "argv", ["server.py", "--mode", "rules"]),
            patch.object(PII_SERVER.signal, "signal") as install,
            patch.object(PII_SERVER, "NoLookupHTTPServer", stub.build),
        ):
            PII_SERVER.main()

        handlers = {call.args[0]: call.args[1] for call in install.call_args_list}
        self.assertEqual(set(handlers), {signal.SIGINT, signal.SIGTERM})
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        self.assertTrue(wait_until(lambda: stub.shutdown_called))
        self.assertIs(stub.handler, PII_SERVER.Handler)
        self.assertEqual(stub.bound_address, ("127.0.0.1", 9123))
        self.assertEqual(PII_SERVER.Handler.mode, "rules")

    def test_shutdown_runs_off_the_serving_thread(self) -> None:
        stub = StubServer()
        with (
            patch.object(sys, "argv", ["server.py", "--mode", "rules"]),
            patch.object(PII_SERVER.signal, "signal") as install,
            patch.object(PII_SERVER, "NoLookupHTTPServer", stub.build),
        ):
            PII_SERVER.main()

        handlers = {call.args[0]: call.args[1] for call in install.call_args_list}
        handlers[signal.SIGTERM](signal.SIGTERM, None)

        self.assertTrue(wait_until(lambda: stub.shutdown_called))
        shutdown_thread = cast(threading.Thread, stub.shutdown_thread)
        self.assertIsNot(shutdown_thread, threading.current_thread())
        self.assertTrue(shutdown_thread.daemon)

    def test_keyboard_interrupt_during_serve_closes_the_server(self) -> None:
        stub = StubServer(interrupt_on_serve=True)
        with (
            patch.object(sys, "argv", ["server.py", "--mode", "rules"]),
            patch.object(PII_SERVER.signal, "signal"),
            patch.object(PII_SERVER, "NoLookupHTTPServer", stub.build),
        ):
            PII_SERVER.main()

        self.assertTrue(stub.serve_forever_called)
        self.assertTrue(stub.closed)

    def test_a_mode_without_the_rules_engine_skips_its_startup_line(self) -> None:
        """Only a mode that loaded the rules reports which engine matched them."""
        stub = StubServer()
        startup_log = io.StringIO()
        with (
            patch.object(sys, "argv", ["server.py", "--mode", "openai"]),
            patch.object(PII_SERVER.signal, "signal"),
            patch.object(PII_SERVER, "NoLookupHTTPServer", stub.build),
            patch.object(
                PII_SERVER,
                "load_selected_model",
                lambda mode: types.SimpleNamespace(device="cpu"),
            ),
            # None rather than a missing key: that is how sys.modules reports a
            # module the import system has not loaded.
            patch.dict(sys.modules, {"rules.engine": None}),
            contextlib.redirect_stderr(startup_log),
        ):
            PII_SERVER.main()

        self.assertTrue(stub.serve_forever_called)
        self.assertIn("[openai] ready on", startup_log.getvalue())
        self.assertNotIn("rules engine:", startup_log.getvalue())


class ScriptEntryPointTests(TestCase):
    """Run the module as a script, the way the README starts it."""

    def start_server(self, port: int) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [
                sys.executable,
                str(MODULE_PATH),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--mode",
                "rules",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def stop_server(self, process: subprocess.Popen[str]) -> tuple[str, str]:
        """Leave nothing behind, and hand back what the process wrote."""
        if process.poll() is None:
            process.kill()
        return process.communicate(timeout=20)

    def test_script_serves_rules_mode_over_http(self) -> None:
        port = free_port()
        process = self.start_server(port)
        try:
            self.assertEqual(
                wait_for_health(port),
                (
                    200,
                    {
                        "status": "ok",
                        "mode": "rules",
                        "device": "cpu",
                        "busy": False,
                        "version": PII_SERVER.code_version(MODULE_PATH),
                    },
                ),
            )
            status, payload = request_json(
                port,
                "POST",
                "/",
                json.dumps({"text": "Ping dana.reyes@example.org today."}).encode(
                    "utf-8"
                ),
            )
            self.assertEqual(status, 200)
            self.assertEqual(
                [span["label"] for span in payload["spans"]], ["private_email"]
            )
        finally:
            _, stderr = self.stop_server(process)

        self.assertIn("[rules] loading model...", stderr)
        self.assertIn(f"[rules] ready on http://127.0.0.1:{port}", stderr)
        self.assertRegex(stderr, r"\[rules\] rules engine: (native|python \(.+\))\n")

    def test_sigterm_stops_the_server_process(self) -> None:
        """The regression test for the signal deadlock.

        The handler used to call shutdown() on the thread that was inside
        serve_forever(), so the process ignored SIGTERM, held the port, and
        answered nothing. Only a live process shows that.
        """
        port = free_port()
        process = self.start_server(port)
        try:
            wait_for_health(port)
            process.send_signal(signal.SIGTERM)

            self.assertEqual(process.wait(timeout=10), 0)
            with self.assertRaises(OSError):
                request_json(port, "GET", "/health")
        finally:
            self.stop_server(process)


class ListenBacklogTests(TestCase):
    """A burst of hook calls must wait in the listen queue, not get a reset.

    socketserver's default backlog is 5. A reset fails the hook's write, and the
    call then goes unscanned.
    """

    def test_a_burst_connects_before_the_server_accepts(self) -> None:
        listener = PII_SERVER.NoLookupHTTPServer(("127.0.0.1", 0), PII_SERVER.Handler)
        self.addCleanup(listener.server_close)
        connections = []
        self.addCleanup(lambda: [c.close() for c in connections])
        # Nothing accepts, so each connection has to fit in the listen queue.
        for _ in range(40):
            connections.append(
                socket.create_connection(listener.server_address, timeout=2)
            )
        self.assertEqual(len(connections), 40)
