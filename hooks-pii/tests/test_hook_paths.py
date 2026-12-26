#!/usr/bin/env python3
"""Cover the check.sh paths the mode and level tests do not reach.

test_hook_modes.py covers the happy paths: a span arrives, warn or block comes
back. This file covers the edges. Argument handling, the dependency guards, the
event-contract detection, the one-shot bypass, every detector-failure shape, the
tier hints, and the detector autostart battery.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fake_pii_server import stop_socket_fixture
from hook_harness import (
    COV_ENV_PATH,
    FAKE_SERVER_PATH,
    HOOK_CLIENT,
    HOOK_ENV_KEYS,
    HOOK_PATH,
    FakePiiHandler,
    HookHarness,
    HookRunner,
    free_port,
    started_servers,
    stop_started_servers,
    tools_available,
)


# The hook builds this path itself, per user and per port, so the test must match it
# rather than ask tempfile: on macOS tempfile.gettempdir() returns a per-user dir under
# /var/folders, while the hook falls back to /tmp only when TMPDIR is unset.
def lock_path(port: int) -> Path:
    return (
        Path(os.environ.get("TMPDIR", "/tmp"))
        / f"pii-server.{os.getuid()}.{port}.starting"
    )


SECRET_SPAN: list[dict[str, object]] = [
    {"start": 8, "end": 25, "label": "secret", "text": "sk_test_1234567890"}
]
EMAIL_SPAN: list[dict[str, object]] = [
    {"start": 0, "end": 16, "label": "private_email", "text": "user@example.com"}
]
PERSON_SPAN: list[dict[str, object]] = [
    {"start": 0, "end": 13, "label": "private_person", "text": "Kevin Nakamura"}
]

FAKE_SERVER_SPANS = json.dumps(
    {
        "spans": [
            {
                "start": 0,
                "end": 22,
                "label": "secret",
                "text": "sk_live_abcdefghijklmnop",
            }
        ],
        "processing_ms": 1.0,
    }
)


def clear_lock(port: int) -> None:
    with contextlib.suppress(OSError):
        if lock_path(port).is_dir():
            lock_path(port).rmdir()


class PortCleanupTests(unittest.TestCase):
    """The cleanup stops the test's own server and leaves other programs alone."""

    def start(self, *arguments: str) -> subprocess.Popen:
        process = subprocess.Popen(
            [sys.executable, *arguments],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def wait_for_listener(self, port: int) -> None:
        for _ in range(100):
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                return
            time.sleep(0.05)
        self.fail(f"nothing listens on port {port}")

    def test_an_unrelated_listener_survives(self) -> None:
        port = free_port()
        listen = (
            "import socket, time; "
            f"server = socket.create_server(('127.0.0.1', {port})); time.sleep(60)"
        )
        unrelated = self.start("-c", listen)
        self.wait_for_listener(port)

        self.assertEqual(started_servers(port), [])
        stop_started_servers(port)

        with self.assertRaises(subprocess.TimeoutExpired):
            unrelated.wait(timeout=0.5)

    def test_the_server_of_the_test_is_stopped(self) -> None:
        port = free_port()
        server = self.start(
            str(FAKE_SERVER_PATH), "--port", str(port), "--mode", "rules"
        )
        self.wait_for_listener(port)

        self.assertEqual(started_servers(port), [server.pid])
        stop_started_servers(port)

        server.wait(timeout=5)


class ArgumentTests(HookHarness):
    """Flag handling and the two configuration guards."""

    def test_unknown_flag_is_ignored(self) -> None:
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="warn",
            extra_args=["--unrecognized"],
        )

        self.assertTrue(hook_output["continue"])
        self.assertIn("secret(critical)", hook_output["systemMessage"])

    def test_equals_form_sets_the_mode(self) -> None:
        hook_output = self.run_hook(
            "prompt",
            {"tool_response": {"stdout": "send this secret"}},
            action_mode="warn",
            extra_args=["--mode=claude-posttool"],
        )

        # The trailing --mode= wins over the --mode the harness passed first, so
        # this is read as a tool-output event rather than a prompt.
        hook_specific_output = hook_output["hookSpecificOutput"]
        self.assertEqual(hook_specific_output["hookEventName"], "PostToolUse")

    def test_unknown_server_mode_is_reported_not_silent(self) -> None:
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env={"PII_SERVER_MODE": "bogus"},
        )

        self.assertIn("PII scanner skipped", result.stdout)
        self.assertIn("PII_SERVER_MODE", result.stdout)

    def test_unknown_action_mode_is_reported_not_silent(self) -> None:
        """A typo here used to turn block mode into no scanning, with nothing visible."""
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="Block",
        )

        self.assertIn("PII scanner skipped", result.stdout)
        self.assertIn("PII_ACTION_MODE", result.stdout)
        self.assertIn("neither block nor warn", result.stdout)


class MissingDependencyTests(HookHarness):
    """A missing dependency is announced, not swallowed.

    check.sh:29 prepends /opt/homebrew/bin to PATH, so `command -v jq` can never
    fail on a machine that has jq. cov_env.sh shadows the name instead.
    """

    def run_hook_raw(
        self, *args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        # The names are hidden from bash, so these tests are about the script. The
        # native client needs neither tool, and it scans where the script reports a skip.
        kwargs.setdefault("hook_path", HOOK_PATH)
        return super().run_hook_raw(*args, **kwargs)

    def hide(self, *names: str) -> dict[str, str]:
        return {
            "BASH_ENV": str(COV_ENV_PATH),
            "PII_COV_HIDE_COMMANDS": ":".join(names),
        }

    def test_a_skip_names_the_event_the_runtime_called(self) -> None:
        """Claude Code drops additionalContext that names another event."""
        events = (
            ("prompt", "UserPromptSubmit"),
            ("claude-posttool", "PostToolUse"),
            ("codex-pretool", "PreToolUse"),
        )
        for mode, event in events:
            for hidden in ((), ("jq",)):
                with self.subTest(mode=mode, hidden=hidden):
                    result = self.run_hook_raw(
                        mode,
                        {"tool_response": {"stdout": "send this secret"}},
                        action_mode="Block",
                        extra_env=self.hide(*hidden),
                    )

                    output = json.loads(result.stdout)["hookSpecificOutput"]
                    self.assertEqual(output["hookEventName"], event)
                    self.assertIn("continue the task", output["additionalContext"])

    def test_missing_jq_is_reported(self) -> None:
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.hide("jq"),
        )

        # jq is what is missing, so this path writes its JSON literally. It still has
        # to parse as JSON and still has to say what happened.
        parsed = json.loads(result.stdout)
        self.assertIn("jq is not installed", parsed["systemMessage"])
        self.assertIn("PII scanner skipped", parsed["systemMessage"])

    def test_missing_curl_is_reported(self) -> None:
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.hide("curl"),
        )

        parsed = json.loads(result.stdout)
        self.assertIn("curl is not installed", parsed["systemMessage"])

    def test_a_skipped_scan_says_it_is_not_a_one_off(self) -> None:
        """Every trigger is a standing condition, so the next request is unscanned too.

        "Nothing in this request was checked" reads as a single miss. A missing tool
        or a bad variable stays that way, and whoever relies on the check does not know
        it is off, which is the fact the agent needs in order to pass it on.
        """
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.hide("jq"),
        )

        parsed = json.loads(result.stdout)
        message = parsed["systemMessage"]
        self.assertIn("jq is not installed", message)
        self.assertIn("Install jq", message)
        self.assertIn("stays off until this is fixed", message)
        self.assertIn(
            "does not know it is off",
            parsed["hookSpecificOutput"]["additionalContext"],
        )

    def test_the_skip_message_does_not_block_even_in_block_mode(self) -> None:
        """A missing tool is an operational fault, not evidence about the content.

        Blocking here would take the agent down with no way to clear it, and the agent
        cannot install jq on the user's behalf.
        """
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.hide("jq"),
        )

        parsed = json.loads(result.stdout)
        self.assertTrue(parsed["continue"])
        self.assertNotIn("decision", parsed)


@unittest.skipUnless(HOOK_CLIENT, "needs the built client in PII_TEST_HOOK_CLIENT")
class BrokenClientTests(unittest.TestCase):
    """The client alone, with no check.sh beside it: an install that lost a file."""

    def test_a_broken_install_is_reported_as_a_skip(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            client = Path(folder) / "hook"
            client.write_bytes(Path(HOOK_CLIENT).read_bytes())
            client.chmod(0o755)
            for mode, event in (
                ("prompt", "UserPromptSubmit"),
                ("claude-posttool", "PostToolUse"),
            ):
                with self.subTest(mode=mode):
                    result = subprocess.run(
                        [str(client), "--mode", mode],
                        input="{}",
                        env={**os.environ, "PII_PORT": "1", "PII_ACTION_MODE": "block"},
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )

                    # Exit 1 showed in Codex as a bare exit status. The skip is
                    # reported, and like every skip it does not block.
                    self.assertEqual(result.returncode, 0)
                    output = json.loads(result.stdout)
                    self.assertIn("PII scanner skipped", output["systemMessage"])
                    self.assertIn("check.sh", output["systemMessage"])
                    specific = output["hookSpecificOutput"]
                    self.assertEqual(specific["hookEventName"], event)
                    self.assertIn("continue the task", specific["additionalContext"])


class TextExtractionTests(HookHarness):
    """Each runtime reports its event in a different shape."""

    def test_prompt_mode_reads_the_prompt_field(self) -> None:
        hook_output = self.run_hook(
            "prompt", {"prompt": "send this secret"}, action_mode="warn"
        )

        self.assertIn("in the user prompt", hook_output["systemMessage"])

    def test_posttool_reads_a_plain_string_response(self) -> None:
        hook_output = self.run_hook(
            "claude-posttool",
            {"tool_response": "send this secret"},
            action_mode="warn",
        )

        self.assertIn("in tool output", hook_output["systemMessage"])

    def test_posttool_skips_a_background_task_id(self) -> None:
        result = self.run_hook_raw(
            "claude-posttool",
            {
                "tool_name": "Bash",
                "tool_response": {"stdout": "", "backgroundTaskId": "b8k2qx7mw"},
            },
            action_mode="block",
        )

        self.assertEqual(result.stdout.strip(), "")

    def test_posttool_ignores_a_non_string_non_object_response(self) -> None:
        result = self.run_hook_raw("claude-posttool", {"tool_response": 42})

        self.assertEqual(result.stdout.strip(), "")

    def test_auto_selects_the_prompt_contract(self) -> None:
        hook_output = self.run_hook(
            "auto", {"prompt": "send this secret"}, action_mode="warn"
        )

        self.assertEqual(
            hook_output["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit"
        )

    def test_auto_selects_the_posttool_contract(self) -> None:
        hook_output = self.run_hook(
            "auto",
            {"tool_response": {"stdout": "send this secret"}},
            action_mode="warn",
        )

        self.assertEqual(
            hook_output["hookSpecificOutput"]["hookEventName"], "PostToolUse"
        )

    def test_auto_with_neither_field_is_silent(self) -> None:
        result = self.run_hook_raw("auto", {"unrelated": "payload"})

        self.assertEqual(result.stdout.strip(), "")
        self.assertEqual(result.stderr.strip(), "")

    def test_empty_prompt_is_silent(self) -> None:
        result = self.run_hook_raw("prompt", {"prompt": ""})

        self.assertEqual(result.stdout.strip(), "")

    def test_unparsable_payload_is_reported(self) -> None:
        """A payload jq cannot read used to abort with jq's exit status and no output.

        Under set -e the unguarded substitution killed the script before any decision
        was emitted, and a runtime reads "no decision" as a pass.
        """
        result = self.run_hook_raw("claude-posttool", "this is not json at all")

        parsed = json.loads(result.stdout)
        self.assertIn("could not parse its own input", parsed["systemMessage"])

    def test_a_payload_on_a_socket_reaches_the_detector(self) -> None:
        """Claude Code hands a hook its payload on a socket, not a pipe.

        On Linux /dev/stdin is /proc/self/fd/0, and opening it fails for a socket.
        A hook that read stdin by that path exited under set -e with no output, which
        Claude Code reads as no decision, so a block did not stop the turn.
        """
        environment = {
            key: value for key, value in os.environ.items() if key not in HOOK_ENV_KEYS
        }
        environment.update(
            PII_PORT=str(self.detector_port),
            PII_SERVER_MODE=self.server_mode,
            PII_ACTION_MODE="block",
            PII_SKIP_EVENT_PATH=os.devnull,
        )
        ours, theirs = socket.socketpair()
        with ours, theirs:
            ours.sendall(json.dumps({"prompt": "send this secret"}).encode())
            ours.shutdown(socket.SHUT_WR)
            result = subprocess.run(
                ["bash", str(HOOK_PATH), "--mode", "prompt"],
                stdin=theirs.fileno(),
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["decision"], "block")

    def test_a_payload_above_the_argument_list_limit_reaches_the_detector(self) -> None:
        """The body used to travel through argv, which the kernel caps at 1 MB here.

        A larger input died with "Argument list too long" before the detector ever saw
        it, and the hook reported that as a failed request rather than a size problem.
        """
        filler = "The quick brown fox jumps over the lazy dog. " * 25000
        self.assertGreater(len(filler), 1_048_576, "the probe must exceed ARG_MAX")

        FakePiiHandler.received_body_bytes = 0
        with FakePiiHandler.responding_with([]):
            result = self.run_hook_raw(
                "claude-posttool", {"tool_response": {"stdout": filler}}
            )

        self.assertEqual(result.stdout.strip(), "")
        self.assertGreater(
            FakePiiHandler.received_body_bytes,
            1_048_576,
            "the detector did not receive the whole body",
        )


class BypassTests(HookHarness):
    """The pii:off prefix, and where it must not apply."""

    def test_prompt_prefix_skips_one_submission(self) -> None:
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "pii:off paste this secret"},
            action_mode="block",
        )

        self.assertEqual(result.stdout.strip(), "")

    def test_auto_prompt_prefix_skips_one_submission(self) -> None:
        result = self.run_hook_raw(
            "auto",
            {"prompt": "pii:off paste this secret"},
            action_mode="block",
        )

        self.assertEqual(result.stdout.strip(), "")

    def test_prefix_with_leading_space_does_not_skip(self) -> None:
        hook_output = self.run_hook(
            "prompt",
            {"prompt": " pii:off paste this secret"},
            action_mode="block",
        )

        self.assertEqual(hook_output["decision"], "block")

    def test_posttool_prefix_does_not_skip_the_check(self) -> None:
        """The stock install registers claude-posttool, which never bypassed."""
        hook_output = self.run_hook(
            "claude-posttool",
            {"tool_response": {"text": "pii:off then send this secret"}},
            action_mode="block",
        )

        self.assertEqual(hook_output["decision"], "block")
        self.assertIn("secret(critical)", hook_output["reason"])

    def test_auto_tool_output_prefix_does_not_skip_the_check(self) -> None:
        """Vector B. Tool output is attacker-controlled, so the prefix is not a bypass.

        The bypass used to test the raw MODE before emit_mode was resolved, so a hook
        registered with PostToolUse and an unspecified or auto mode took the prompt
        bypass for tool output: any page, file, or MCP result whose first string began
        with pii:off switched off the scan for that whole response. It is now routed on
        the resolved event contract, which cannot be prompt for a tool payload.
        """
        hook_output = self.run_hook(
            "auto",
            {"tool_response": {"text": "pii:off then send this secret"}},
            action_mode="block",
        )

        self.assertEqual(hook_output["decision"], "block")

    def test_bypass_can_be_disabled_for_a_multi_user_deployment(self) -> None:
        """Anyone who can reach the agent could otherwise forge the prefix."""
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "pii:off paste this secret"},
            action_mode="block",
            extra_env={"PII_ALLOW_BYPASS": "0"},
        )

        self.assertEqual(hook_output["decision"], "block")

    def test_invalid_bypass_flag_is_reported(self) -> None:
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env={"PII_ALLOW_BYPASS": "yes"},
        )

        self.assertIn("PII_ALLOW_BYPASS", result.stdout)

    def test_codex_posttool_prefix_does_not_skip_the_check(self) -> None:
        hook_output = self.run_hook(
            "codex-posttool",
            {"tool_response": {"stdout": "pii:off then send this secret"}},
            action_mode="block",
        )

        self.assertEqual(hook_output["decision"], "block")


class DetectorFailureTests(HookHarness):
    """Every way the detector can fail, in both action modes."""

    # A failing health check sends the hook down its autostart path. Left alone
    # it launches the real ~/.claude/hooks/pii/server.py, which loads torch and
    # then loses a bind race with the in-process fake, so every one of these
    # tests would burn the full ten second health poll on a process it does not
    # need. Pointing the script at a missing path fails fast instead, and the
    # warn and block shapes these tests assert on are unchanged.
    NO_AUTOSTART = {"PII_SERVER_SCRIPT": "/nonexistent/server.py"}

    def test_health_failure_warns_and_names_the_prompt(self) -> None:
        with FakePiiHandler.unhealthy():
            hook_output = self.run_hook(
                "prompt",
                {"prompt": "send this secret"},
                action_mode="warn",
                extra_env=self.NO_AUTOSTART,
            )

        self.assertIn("in the user prompt", hook_output["systemMessage"])
        self.assertIn("The user prompt was allowed", hook_output["systemMessage"])

    def test_health_failure_blocks(self) -> None:
        with FakePiiHandler.unhealthy():
            hook_output = self.run_hook(
                "prompt",
                {"prompt": "send this secret"},
                action_mode="block",
                extra_env=self.NO_AUTOSTART,
            )

        self.assertEqual(hook_output["decision"], "block")
        self.assertIn("Blocked because PII_ACTION_MODE=block", hook_output["reason"])

    def test_health_failure_names_the_input_for_an_unknown_mode(self) -> None:
        with FakePiiHandler.unhealthy():
            hook_output = self.run_hook(
                "unrecognized-mode",
                {"prompt": "send this secret"},
                action_mode="warn",
                extra_env=self.NO_AUTOSTART,
            )

        self.assertIn("in the input", hook_output["systemMessage"])

    def test_server_mode_mismatch_is_reported(self) -> None:
        original_mode = FakePiiHandler.health_mode
        FakePiiHandler.health_mode = "rules"
        try:
            hook_output = self.run_hook(
                "prompt", {"prompt": "send this secret"}, action_mode="warn"
            )
        finally:
            FakePiiHandler.health_mode = original_mode

        # The detail rides in additionalContext, not the user-facing message.
        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("server mode is rules", context)
        self.assertIn("requested redact", context)

    def test_non_array_spans_is_a_detector_failure(self) -> None:
        original_response = FakePiiHandler.detector_response
        FakePiiHandler.detector_response = {"spans": "not-an-array"}
        try:
            hook_output = self.run_hook(
                "prompt", {"prompt": "send this secret"}, action_mode="warn"
            )
        finally:
            FakePiiHandler.detector_response = original_response

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("did not have the expected shape", context)

    def test_spans_of_numbers_is_a_detector_failure(self) -> None:
        """A length check alone accepted this and killed the script later.

        `{"spans": [1, 2, 3]}` has an array, so the old count check passed, and the
        failure only surfaced when a label was read off a number. Under set -e that
        aborted the hook with jq's exit status and no output at all.
        """
        original_response = FakePiiHandler.detector_response
        FakePiiHandler.detector_response = {"spans": [1, 2, 3], "processing_ms": 1}
        try:
            hook_output = self.run_hook(
                "prompt", {"prompt": "send this secret"}, action_mode="warn"
            )
        finally:
            FakePiiHandler.detector_response = original_response

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("did not have the expected shape", context)

    def test_span_without_a_string_label_is_a_detector_failure(self) -> None:
        original_response = FakePiiHandler.detector_response
        FakePiiHandler.detector_response = {
            "spans": [{"start": 0, "end": 4, "label": 7, "text": "abcd"}],
            "processing_ms": 1,
        }
        try:
            hook_output = self.run_hook(
                "prompt", {"prompt": "send this secret"}, action_mode="warn"
            )
        finally:
            FakePiiHandler.detector_response = original_response

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("did not have the expected shape", context)

    def test_post_failure_is_a_detector_failure(self) -> None:
        FakePiiHandler.response_status = 500
        try:
            hook_output = self.run_hook(
                "prompt", {"prompt": "send this secret"}, action_mode="warn"
            )
        finally:
            FakePiiHandler.response_status = 200

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("detector request failed", context)


class SpanSelectionTests(HookHarness):
    """Levels select labels, and an unset or unknown level must not widen."""

    def test_no_spans_exits_silently(self) -> None:
        with FakePiiHandler.responding_with([]):
            result = self.run_hook_raw(
                "prompt", {"prompt": "nothing here"}, action_mode="warn"
            )

        self.assertEqual(result.stdout.strip(), "")

    def test_relaxed_selects_only_critical(self) -> None:
        with FakePiiHandler.responding_with(EMAIL_SPAN):
            result = self.run_hook_raw(
                "prompt", {"prompt": "user@example.com"}, level="relaxed"
            )

        self.assertEqual(result.stdout.strip(), "")
        self.assertIn("PII below level: [private_email(moderate)]", result.stderr)

    def test_unknown_level_falls_back_to_standard(self) -> None:
        """A typo'd level must not silently become strict. It becomes standard."""
        with FakePiiHandler.responding_with(PERSON_SPAN):
            result = self.run_hook_raw(
                "prompt",
                {"prompt": "Kevin Nakamura"},
                level="bogus",
                action_mode="warn",
            )

        self.assertEqual(result.stdout.strip(), "")
        self.assertIn("PII below level: [private_person(low)]", result.stderr)


class BlockReasonTests(HookHarness):
    """The tier decides which remediation hint the agent receives."""

    def test_critical_hint(self) -> None:
        with FakePiiHandler.responding_with(SECRET_SPAN):
            hook_output = self.run_hook(
                "prompt", {"prompt": "send this secret"}, action_mode="block"
            )

        self.assertIn("Only PII_LEVEL=off would allow this.", hook_output["reason"])

    def test_moderate_hint(self) -> None:
        with FakePiiHandler.responding_with(EMAIL_SPAN):
            hook_output = self.run_hook(
                "prompt", {"prompt": "user@example.com"}, action_mode="block"
            )

        self.assertIn("Drop to PII_LEVEL=relaxed", hook_output["reason"])

    def test_low_hint(self) -> None:
        with FakePiiHandler.responding_with(PERSON_SPAN):
            hook_output = self.run_hook(
                "prompt",
                {"prompt": "Kevin Nakamura"},
                level="strict",
                action_mode="block",
            )

        self.assertIn("Drop to PII_LEVEL=standard", hook_output["reason"])

    def test_posttool_block_tells_the_agent_not_to_work_around_it(self) -> None:
        with FakePiiHandler.responding_with(SECRET_SPAN):
            hook_output = self.run_hook(
                "claude-posttool",
                {"tool_response": {"stdout": "send this secret"}},
                action_mode="block",
            )

        self.assertIn("PII in tool output", hook_output["reason"])
        self.assertIn(
            "Do not get the blocked content another way", hook_output["reason"]
        )

    def test_unknown_mode_blocks_with_generic_text(self) -> None:
        """An unrecognized --mode still scans. A loud fallback beats no scan."""
        with FakePiiHandler.responding_with(SECRET_SPAN):
            hook_output = self.run_hook(
                "unrecognized-mode", {"prompt": "send this secret"}, action_mode="block"
            )

        self.assertIn("PII detected:", hook_output["reason"])

    def test_unknown_mode_warns_with_generic_text(self) -> None:
        with FakePiiHandler.responding_with(SECRET_SPAN):
            hook_output = self.run_hook(
                "unrecognized-mode", {"prompt": "send this secret"}, action_mode="warn"
            )

        self.assertIn("in the input", hook_output["systemMessage"])


class AutostartHarness(HookRunner):
    """A hook runner whose detector port is cold, so the hook starts one itself."""

    server_mode = "rules"
    health_status = "200"

    def setUp(self) -> None:
        if not tools_available():
            self.skipTest("the shell hook requires curl and jq")
        self.detector_port = free_port()
        clear_lock(self.detector_port)
        self.addCleanup(clear_lock, self.detector_port)
        self.addCleanup(stop_started_servers, self.detector_port)

    def start_env(self, **overrides: str) -> dict[str, str]:
        environment = {
            "PII_SERVER_SCRIPT": str(FAKE_SERVER_PATH),
            "PII_SERVER_LOG": str(Path(tempfile.gettempdir()) / "pii-test-server.log"),
            "FAKE_PII_HEALTH_STATUS": self.health_status,
            "FAKE_PII_RESPONSE": FAKE_SERVER_SPANS,
        }
        environment.update(overrides)
        return environment

    def installed_launcher(self, mode: str) -> Path:
        """A launcher in the installed layout, with one empty requirements file.

        The real requirements file would make uv install the mode's model
        dependencies. An empty one keeps the test offline while the real launcher
        and the real uv command line still run.
        """
        temporary = tempfile.TemporaryDirectory(prefix="pii-launcher.")
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        shutil.copy2(HOOK_PATH.parent / "run-server.sh", folder / "run-server.sh")
        shutil.copy2(FAKE_SERVER_PATH, folder / "server.py")
        (folder / f"requirements-{mode}.txt").write_text("")
        return folder / "run-server.sh"


class AutostartTests(AutostartHarness):
    """The hook brings the detector up on a cold port."""

    def test_rules_mode_starts_the_detector_with_python3(self) -> None:
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(),
        )

        self.assertEqual(hook_output["decision"], "block")
        self.assertIn("secret(critical)", hook_output["reason"])

    def test_model_mode_starts_the_detector_with_uv(self) -> None:
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(
                PII_SERVER_LAUNCHER=str(self.installed_launcher("redact"))
            ),
            server_mode="redact",
        )

        self.assertEqual(hook_output["decision"], "block")

    def test_the_start_releases_the_lock(self) -> None:
        self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(),
        )

        self.assertFalse(
            lock_path(self.detector_port).exists(), "the hook left the lock behind"
        )

    def test_stale_lock_is_reaped(self) -> None:
        held = lock_path(self.detector_port)
        held.mkdir()
        stale = time.time() - 3600
        os.utime(held, (stale, stale))

        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(),
        )

        self.assertEqual(hook_output["decision"], "block")

    def start_server(self, delay: str = "0") -> None:
        """The server another caller started, which this hook only waits for."""
        server = subprocess.Popen(
            [
                sys.executable,
                str(FAKE_SERVER_PATH),
                "--mode",
                self.server_mode,
                "--port",
                str(self.detector_port),
            ],
            env={**os.environ, **self.start_env(FAKE_PII_START_DELAY=delay)},
        )
        self.addCleanup(server.wait)
        self.addCleanup(server.kill)

    def test_a_waiting_caller_answers_after_the_owner_released_the_lock(self) -> None:
        """The follower once ended with exit 1 and no decision when the lock was gone."""
        held = lock_path(self.detector_port)
        held.mkdir()
        release = threading.Timer(1.0, held.rmdir)
        release.start()
        self.addCleanup(release.join)
        self.start_server(delay="2")

        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(),
        )

        self.assertEqual(hook_output["decision"], "block")

    def test_a_waiting_caller_leaves_the_lock_to_its_owner(self) -> None:
        held = lock_path(self.detector_port)
        held.mkdir()
        self.start_server(delay="1")

        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(),
        )

        self.assertEqual(hook_output["decision"], "block")
        self.assertTrue(held.is_dir(), "the follower released a lock it does not own")

    def test_simultaneous_cold_starts_each_get_a_decision(self) -> None:
        def ask(delay: float) -> dict:
            time.sleep(delay)
            return self.run_hook(
                "prompt",
                {"prompt": "send this secret"},
                action_mode="block",
                extra_env=self.start_env(FAKE_PII_START_DELAY="1"),
            )

        with ThreadPoolExecutor(6) as callers:
            answers = list(callers.map(ask, (0, 0, 0, 0.5, 1.0, 1.5)))

        self.assertEqual([one["decision"] for one in answers], ["block"] * 6)
        self.assertEqual(len(started_servers(self.detector_port)), 1)
        self.assertFalse(lock_path(self.detector_port).exists())

    def shim(self, body: str) -> str:
        """A BASH_ENV file whose functions stand in for commands of the hook."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "shim.sh"
        path.write_text(f'. "{COV_ENV_PATH}"\n{body}\n')
        return str(path)

    def test_a_server_that_came_up_just_now_is_used(self) -> None:
        """The first request finds nothing, and the server is healthy a moment later."""
        self.start_server(delay="1")
        # The hook prints the payload to jq after the first request and before the start.
        late = (
            "printf() {\n"
            '    if [ -n "${2:-}" ] && [ "$2" = "${payload-}" ]; then\n'
            f"        until curl -s http://127.0.0.1:{self.detector_port}/health"
            " >/dev/null; do sleep 0.1; done\n"
            "    fi\n"
            '    builtin printf "$@"\n'
            "}"
        )

        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(BASH_ENV=self.shim(late)),
        )

        self.assertEqual(hook_output["decision"], "block")
        self.assertNotIn("server mode is", hook_output["reason"])

    def test_another_ports_lock_does_not_block_this_one(self) -> None:
        """The lock is per port now, so two configurations on one host do not collide.

        It used to be a single fixed /tmp path. A second session then skipped its own
        start, waited out the whole health poll, and failed closed, which in block mode
        meant a ten second stall on every prompt followed by a block.
        """
        other_port = free_port()
        clear_lock(other_port)
        self.addCleanup(clear_lock, other_port)
        held = lock_path(other_port)
        held.mkdir()

        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(),
        )

        self.assertEqual(hook_output["decision"], "block")
        self.assertTrue(held.is_dir(), "the other session's lock was disturbed")

    def test_missing_python3_fails_closed(self) -> None:
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="warn",
            extra_env=self.start_env(
                BASH_ENV=str(COV_ENV_PATH), PII_COV_HIDE_COMMANDS="python3"
            ),
        )

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("python3 is not available", context)

    def test_missing_uv_fails_closed(self) -> None:
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="warn",
            extra_env=self.start_env(
                BASH_ENV=str(COV_ENV_PATH), PII_COV_HIDE_COMMANDS="uv"
            ),
            server_mode="redact",
        )

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("uv is not available", context)

    def test_missing_server_script_fails_closed(self) -> None:
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="warn",
            extra_env=self.start_env(PII_SERVER_SCRIPT="/nonexistent/server.py"),
        )

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("was not found", context)

    def test_missing_launcher_fails_closed(self) -> None:
        """The launcher ships with the install, so its absence is a broken copy."""
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="warn",
            extra_env=self.start_env(PII_SERVER_LAUNCHER="/nonexistent/run-server.sh"),
        )

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("was not found; reinstall hooks-pii", context)

    def test_server_that_never_becomes_healthy_fails_closed(self) -> None:
        """The default wait is 40 s, so this test shortens it to one."""
        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="warn",
            extra_env=self.start_env(
                FAKE_PII_HEALTH_STATUS="503", PII_START_WAIT_SECONDS="1"
            ),
        )

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("server did not become healthy", context)

    def test_the_start_wait_is_wall_clock_time(self) -> None:
        """A health check that hangs once made the wait three times as long."""
        slow_health = (
            "curl() {\n"
            '    case "$*" in */health*) sleep 0.5; return 28 ;; esac\n'
            "    return 7\n"
            "}"
        )
        started = time.monotonic()

        hook_output = self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="warn",
            extra_env=self.start_env(
                PII_START_WAIT_SECONDS="4", BASH_ENV=self.shim(slow_health)
            ),
        )

        context = hook_output["hookSpecificOutput"]["additionalContext"]
        self.assertIn("server did not become healthy", context)
        self.assertLess(time.monotonic() - started, 9)


class ColdStartChecksTests(AutostartHarness):
    """With no server to ask, the hook reads the payload itself before it starts one.

    A warm server settles the text, the level and the bypass. On a cold port the hook
    settles them first, so that an input with nothing to scan never starts a server.
    """

    def cold_port(self) -> int:
        self.detector_port = free_port()
        self.addCleanup(stop_started_servers, self.detector_port)
        return self.detector_port

    def test_each_mode_reads_its_field_before_the_start(self) -> None:
        cases: list[tuple[str, dict[str, object], str]] = [
            (
                "claude-pretool",
                {"tool_input": {"command": "send this secret"}},
                "PreToolUse",
            ),
            (
                "claude-posttool",
                {"tool_response": {"stdout": "send this secret"}},
                "PostToolUse",
            ),
            ("auto", {"prompt": "send this secret"}, "UserPromptSubmit"),
            ("auto", {"tool_response": {"stdout": "send this secret"}}, "PostToolUse"),
            ("auto", {"tool_input": {"command": "send this secret"}}, "PreToolUse"),
        ]
        for mode, payload, event in cases:
            with self.subTest(mode=mode, payload=payload):
                self.cold_port()
                hook_output = self.run_hook(
                    mode, payload, action_mode="warn", extra_env=self.start_env()
                )

                self.assertEqual(
                    hook_output["hookSpecificOutput"]["hookEventName"], event
                )

    def test_nothing_to_scan_starts_no_server(self) -> None:
        cases: list[tuple[str, dict[str, object], str]] = [
            ("an empty prompt", {"prompt": ""}, "standard"),
            ("PII_LEVEL=off", {"prompt": "send this secret"}, "off"),
            ("the bypass prefix", {"prompt": "pii:off send this secret"}, "standard"),
        ]
        for name, payload, level in cases:
            with self.subTest(name):
                port = self.cold_port()
                result = self.run_hook_raw(
                    "prompt", payload, level=level, extra_env=self.start_env()
                )

                self.assertEqual((result.stdout, result.stderr), ("", ""))
                self.assertEqual(started_servers(port), [])

    def test_an_encrypted_codex_agent_message_starts_no_server(self) -> None:
        port = self.cold_port()
        result = self.run_hook_raw(
            "codex-pretool",
            {
                "tool_name": "spawn_agent",
                "tool_input": {"message": "gAAAAA" + "fake_encrypted-payload" * 4},
            },
            extra_env=self.start_env(),
        )

        self.assertEqual((result.stdout, result.stderr), ("", ""))
        self.assertEqual(started_servers(port), [])

    def test_a_background_task_id_starts_no_server(self) -> None:
        port = self.cold_port()
        result = self.run_hook_raw(
            "claude-posttool",
            {"tool_name": "Bash", "tool_response": {"backgroundTaskId": "b8k2qx7mw"}},
            extra_env=self.start_env(),
        )

        self.assertEqual((result.stdout, result.stderr), ("", ""))
        self.assertEqual(started_servers(port), [])

    def test_a_codex_agent_name_starts_no_server(self) -> None:
        port = self.cold_port()
        result = self.run_hook_raw(
            "codex-pretool",
            {"tool_name": "send_message", "tool_input": {"target": "/root/task_3"}},
            extra_env=self.start_env(),
        )

        self.assertEqual((result.stdout, result.stderr), ("", ""))
        self.assertEqual(started_servers(port), [])

    def test_an_unparsable_payload_starts_no_server(self) -> None:
        port = self.cold_port()
        result = self.run_hook_raw(
            "claude-posttool", "this is not json at all", extra_env=self.start_env()
        )

        self.assertIn(
            "could not parse its own input", json.loads(result.stdout)["systemMessage"]
        )
        self.assertEqual(started_servers(port), [])

    def test_a_server_that_appears_in_another_mode_is_reported(self) -> None:
        """The request found no server, and by the start one answers in another mode.

        Two hooks can race to a cold port. Starting a second server would fail to
        bind, and the hook would then wait out the whole health poll for a mode that
        never comes. A curl function stands in for the other hook's server, because
        only the health check may see it.
        """
        self.cold_port()
        with tempfile.TemporaryDirectory() as directory:
            shim = Path(directory) / "other_server.sh"
            shim.write_text(
                f'. "{COV_ENV_PATH}"\n'
                "curl() {\n"
                '    case "$*" in\n'
                '        */health*) printf \'%s\' \'{"status": "ok", "mode": "redact"}\' ;;\n'
                "        *) return 7 ;;\n"
                "    esac\n"
                "}\n"
            )
            hook_output = self.run_hook(
                "prompt",
                {"prompt": "send this secret"},
                action_mode="warn",
                extra_env={**self.start_env(), "BASH_ENV": str(shim)},
            )

        self.assertIn(
            "server mode is redact, requested rules", hook_output["systemMessage"]
        )


class UnixSocketTests(HookRunner):
    server_mode = "rules"

    def setUp(self) -> None:
        if not tools_available():
            self.skipTest("the shell hook requires curl and jq")
        runtime = tempfile.TemporaryDirectory(prefix="pii-hook-", dir="/tmp")
        self.addCleanup(runtime.cleanup)
        temp = Path(runtime.name).resolve()
        self.socket = temp / f"agent-seatbelt-{os.geteuid()}" / "pii.sock"
        pid_file = temp / "server.pid"
        self.addCleanup(stop_socket_fixture, pid_file, self.socket)
        self.environment = {
            "TMPDIR": str(temp),
            "PII_PORT": "",
            "PII_SOCKET": str(self.socket),
            "PII_SERVER_SCRIPT": str(FAKE_SERVER_PATH),
            "FAKE_PII_RESPONSE": FAKE_SERVER_SPANS,
            "FAKE_PII_PID_FILE": str(pid_file),
        }

    def prompt(self) -> dict[str, Any]:
        result = self.run_hook_raw(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.environment,
            hook_path=HOOK_PATH,
        )
        self.assertTrue(result.stdout, result.stderr)
        return json.loads(result.stdout)

    def test_cold_hook_starts_a_private_detector(self) -> None:
        self.assertEqual(self.prompt()["decision"], "block")
        self.assertEqual(self.socket.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(self.socket.stat().st_mode & 0o777, 0o600)

    def test_sessions_with_their_own_temp_folder_share_one_detector(self) -> None:
        self.prompt()
        pid_file = Path(self.environment["FAKE_PII_PID_FILE"])
        first = pid_file.read_text()
        other = self.socket.parent.parent / "other-session"
        other.mkdir()
        self.environment["TMPDIR"] = str(other)

        self.assertEqual(self.prompt()["decision"], "block")
        self.assertEqual(pid_file.read_text(), first)
        self.assertEqual(list(other.iterdir()), [])

    @unittest.skipUnless(HOOK_CLIENT, "needs the built client in PII_TEST_HOOK_CLIENT")
    def test_the_client_reaches_the_detector_without_the_script(self) -> None:
        """A client that looks elsewhere hands off to check.sh, which hides the fault.
        With no check.sh beside it, only the client itself can get the answer."""
        self.prompt()
        client = self.socket.parent.parent / "alone" / "hook"
        client.parent.mkdir()
        client.write_bytes(Path(HOOK_CLIENT).read_bytes())
        client.chmod(0o755)

        result = subprocess.run(
            [str(client), "--mode", "prompt"],
            input=json.dumps({"prompt": "send this secret"}),
            env={
                **os.environ,
                **self.environment,
                "TMPDIR": "/nonexistent",
                "PII_SERVER_MODE": self.server_mode,
                "PII_ACTION_MODE": "block",
            },
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        self.assertEqual(json.loads(result.stdout).get("decision"), "block")

    @unittest.skipUnless(HOOK_CLIENT, "needs the built client in PII_TEST_HOOK_CLIENT")
    def test_the_client_keeps_an_answer_from_a_server_that_closes_at_once(self) -> None:
        """macOS refuses a new read timeout once the server has closed its end. The
        client then dropped a whole answer, and check.sh scanned the input again."""
        self.socket.parent.mkdir(mode=0o700)
        client = self.socket.parent.parent / "alone" / "hook"
        client.parent.mkdir()
        client.write_bytes(Path(HOOK_CLIENT).read_bytes())
        client.chmod(0o755)
        payload = b'{"prompt": "send this secret"}'

        def answer_and_close(listener: socket.socket) -> None:
            connection, _ = listener.accept()
            with connection:
                request = b""
                while not request.endswith(payload):
                    request += connection.recv(65536)
                connection.sendall(
                    b'HTTP/1.0 200 OK\r\n\r\n{"decision": "block"}\x1e\x1e'
                )

        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(self.socket))
            self.socket.chmod(0o600)
            listener.listen()
            listener.settimeout(30)
            server = threading.Thread(target=answer_and_close, args=(listener,))
            server.start()
            result = subprocess.run(
                [str(client), "--mode", "prompt"],
                input=payload,
                env={**os.environ, **self.environment, "PII_SERVER_MODE": "rules"},
                capture_output=True,
                timeout=30,
                check=False,
            )
            server.join()

        self.assertEqual(json.loads(result.stdout).get("decision"), "block")

    def test_every_part_names_the_same_default_socket(self) -> None:
        """The path must not follow TMPDIR: a session with its own would start its own
        server. A test cannot use the real path, because the user's server is there."""
        root = HOOK_PATH.parent.parent
        for part, spelling in (
            ("hook/check.sh", "/tmp/agent-seatbelt-${EUID}/pii.sock"),
            ("install.sh", "/tmp/agent-seatbelt-${EUID}/pii.sock"),
            ("hook/client/src/main.rs", "/tmp/agent-seatbelt-{uid}/pii.sock"),
            ("../my.jail.sb", "/tmp/agent-seatbelt-[0-9]+/pii[.]sock"),
        ):
            self.assertIn(spelling, (root / part).read_text(), part)

    def test_restarts_the_previous_detector_on_the_same_socket(self) -> None:
        self.socket.parent.mkdir(mode=0o700)
        environment = {
            **os.environ,
            **self.environment,
            "FAKE_PII_HEALTH_VERSION": "old",
            "FAKE_PII_RESPONSE_STATUS": "400",
        }
        with subprocess.Popen(
            [
                sys.executable,
                str(FAKE_SERVER_PATH),
                "--mode",
                "rules",
                "--socket",
                str(self.socket),
            ],
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as stale:
            try:
                for _ in range(100):
                    if self.socket.is_socket():
                        break
                    time.sleep(0.02)
                self.assertTrue(self.socket.is_socket())
                self.assertEqual(self.prompt()["decision"], "block")
                self.assertEqual(stale.wait(timeout=5), 0)
            finally:
                if stale.poll() is None:
                    stale.terminate()


class StaleServerTests(AutostartHarness):
    """A server that started before the hook files changed still runs the old code.

    Its /health answers ok, so only the failed request shows the problem. The hook
    then compares the version /health reports with a hash of the installed files.
    """

    def launch(self, script: Path, **overrides: str) -> subprocess.Popen[bytes]:
        environment = {**os.environ, **self.start_env(), **overrides}
        server = subprocess.Popen(
            [sys.executable, str(script), "--port", str(self.detector_port)]
            + ["--mode", self.server_mode],
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(server.wait, 5)
        self.addCleanup(server.terminate)
        for _ in range(100):
            with contextlib.suppress(OSError):
                socket.create_connection(("127.0.0.1", self.detector_port), 0.1).close()
                return server
            time.sleep(0.05)
        self.fail("the stand-in server did not start")

    def run_secret_prompt(self) -> dict[str, Any]:
        return self.run_hook(
            "prompt",
            {"prompt": "send this secret"},
            action_mode="block",
            extra_env=self.start_env(),
        )

    def test_a_stale_server_is_replaced_and_the_request_is_asked_again(self) -> None:
        stale = self.launch(
            FAKE_SERVER_PATH,
            FAKE_PII_HEALTH_VERSION="old",
            FAKE_PII_RESPONSE_STATUS="400",
        )

        hook_output = self.run_secret_prompt()

        self.assertEqual(hook_output["decision"], "block")
        self.assertIn("secret(critical)", hook_output["reason"])
        self.assertIsNotNone(stale.poll(), "the stale server is still running")

    def test_a_current_server_that_fails_is_left_running(self) -> None:
        current = self.launch(FAKE_SERVER_PATH, FAKE_PII_RESPONSE_STATUS="400")

        hook_output = self.run_secret_prompt()

        self.assertIn("HTTP status '400'", hook_output["reason"])
        self.assertIsNone(current.poll(), "the hook stopped a current server")

    def test_a_busy_answer_does_not_make_the_server_look_stale(self) -> None:
        """No server older than the queue can send 503, so a 503 proves the code on the
        port is current. Reading it as a stale server would kill a healthy one on every
        busy moment, and the caller would wait out the whole restart for nothing.
        """
        busy = self.launch(
            FAKE_SERVER_PATH,
            FAKE_PII_HEALTH_VERSION="old",
            FAKE_PII_RESPONSE_STATUS="503",
        )

        hook_output = self.run_secret_prompt()

        self.assertIn("PII detector busy", hook_output["reason"])
        self.assertIsNone(busy.poll(), "the hook stopped a busy server")

    def test_the_hash_matches_whatever_the_locale_sorts(self) -> None:
        """A UTF-8 locale can sort redact_torch.py before redact.py. Python does not.

        Both names ship together, so a hash in the locale's order would call every
        current server stale.
        """
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            script = folder / "server.py"
            script.symlink_to(FAKE_SERVER_PATH)
            (folder / "detectors").mkdir()
            (folder / "detectors" / "redact.py").write_text("redact")
            (folder / "detectors" / "redact_torch.py").write_text("redact torch")
            current = self.launch(script, FAKE_PII_RESPONSE_STATUS="400")

            hook_output = self.run_hook(
                "prompt",
                {"prompt": "send this secret"},
                action_mode="block",
                extra_env={
                    **self.start_env(PII_SERVER_SCRIPT=str(script)),
                    "LC_ALL": "en_US.UTF-8",
                },
            )

        self.assertIn("HTTP status '400'", hook_output["reason"])
        self.assertIsNone(current.poll(), "the hook stopped a current server")

    def test_a_server_that_is_not_a_pii_server_is_left_running(self) -> None:
        """Only a pii server process on this port is stopped. Its own status stands."""
        with tempfile.TemporaryDirectory() as directory:
            other = Path(directory) / "other_detector.py"
            other.symlink_to(FAKE_SERVER_PATH)
            stranger = self.launch(
                other, FAKE_PII_HEALTH_VERSION="old", FAKE_PII_RESPONSE_STATUS="400"
            )

            hook_output = self.run_secret_prompt()

        self.assertIn("HTTP status '400'", hook_output["reason"])
        self.assertIsNone(stranger.poll(), "the hook stopped a process it did not own")

    def run_with_shim(self, body: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as directory:
            shim = Path(directory) / "shim.sh"
            shim.write_text(f'. "{COV_ENV_PATH}"\n{body}\n')
            return self.run_hook(
                "prompt",
                {"prompt": "send this secret"},
                action_mode="block",
                extra_env={**self.start_env(), "BASH_ENV": str(shim)},
            )

    def test_a_stale_server_that_does_not_stop_is_reported(self) -> None:
        """The wait for the stop runs 20 times at 0.1s, so this test takes 2 seconds."""
        stale = self.launch(
            FAKE_SERVER_PATH,
            FAKE_PII_HEALTH_VERSION="old",
            FAKE_PII_RESPONSE_STATUS="400",
        )

        hook_output = self.run_with_shim("kill() { :; }")

        self.assertIn("did not stop", hook_output["reason"])
        self.assertIsNone(stale.poll())

    def test_no_hash_tool_leaves_the_server_alone(self) -> None:
        """Without a hash every server would look stale, and each failure would restart it."""
        stale = self.launch(
            FAKE_SERVER_PATH,
            FAKE_PII_HEALTH_VERSION="old",
            FAKE_PII_RESPONSE_STATUS="400",
        )

        hook_output = self.run_with_shim("shasum() { return 127; }")

        self.assertIn("HTTP status '400'", hook_output["reason"])
        self.assertIsNone(
            stale.poll(), "the hook stopped a server it could not compare"
        )


class ClosedConnectionTests(AutostartHarness):
    """A server that takes the request and closes the connection without an answer."""

    def test_no_reply_is_reported_as_curl_reported_it(self) -> None:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        self.addCleanup(listener.close)
        self.detector_port = listener.getsockname()[1]

        def read_request(connection: socket.socket) -> None:
            # bash on Linux writes the request one line at a time. A close before the
            # last write resets the connection, and the hook then fails the write
            # instead of the read this test is for.
            request = b""
            while b"\r\n\r\n" not in request:
                chunk = connection.recv(65536)
                if not chunk:
                    return
                request += chunk
            head, _, body = request.partition(b"\r\n\r\n")
            length_header = re.search(rb"Content-Length: (\d+)", head)
            assert length_header is not None
            length = int(length_header[1])
            while len(body) < length:
                chunk = connection.recv(65536)
                if not chunk:
                    return
                body += chunk

        def close_each_connection() -> None:
            with contextlib.suppress(OSError):
                while True:
                    connection, _ = listener.accept()
                    read_request(connection)
                    connection.close()

        threading.Thread(target=close_each_connection, daemon=True).start()
        hook_output = self.run_hook(
            "prompt", {"prompt": "send this secret"}, action_mode="warn"
        )

        self.assertIn("failed with HTTP status '000'", hook_output["systemMessage"])

    def test_a_reset_during_the_write_keeps_the_payload_out_of_every_output(
        self,
    ) -> None:
        """A failed socket write must not reach the skip log, stdout or stderr.

        bash 3.2 keeps the unwritten part of a printf in its buffer. The next builtin
        write then flushes it to its own target, which was the skip log.
        """
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        self.addCleanup(listener.close)
        self.detector_port = listener.getsockname()[1]

        def reset_each_connection() -> None:
            with contextlib.suppress(OSError):
                while True:
                    connection, _ = listener.accept()
                    connection.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                    )
                    connection.close()

        threading.Thread(target=reset_each_connection, daemon=True).start()
        with tempfile.TemporaryDirectory() as temporary_directory:
            skip_log = Path(temporary_directory) / "pii-skips.log"
            completed = self.run_hook_raw(
                "prompt",
                {"prompt": "CANARY " * 150_000},
                action_mode="warn",
                extra_env={
                    "PII_SKIP_EVENT_PATH": str(skip_log),
                    # macOS /bin/bash is 3.2, the shell with the defect. A newer
                    # bash on PATH would hide it.
                    "PATH": "/bin" + os.pathsep + os.environ["PATH"],
                },
            )
            recorded = skip_log.read_text(errors="replace")

        for name, text in (
            ("skip log", recorded),
            ("stdout", completed.stdout),
            ("stderr", completed.stderr),
        ):
            # A count, so a failure never prints the payload itself.
            self.assertEqual(text.count("CANARY"), 0, f"payload reached the {name}")


class PreToolUseTests(HookHarness):
    """The contract for a tool call that has not run yet.

    This is the only intercept point where the value has not left the machine.
    Blocking on tool output is a report after the fact; blocking here stops the
    command, so the reason says the value is still local.
    """

    def command_payload(self, command: str) -> dict[str, object]:
        return {"tool_input": {"command": command}}

    def is_blocked(self, hook_output: dict) -> bool:
        """True whichever shape the event uses. The shape itself is pinned elsewhere."""
        specific = hook_output.get("hookSpecificOutput") or {}
        return (
            specific.get("permissionDecision") == "deny"
            or hook_output.get("decision") == "block"
        )

    def block_reason(self, hook_output: dict) -> str:
        specific = hook_output.get("hookSpecificOutput") or {}
        return specific.get("permissionDecisionReason") or hook_output.get("reason", "")

    def test_a_command_line_blocks_before_it_runs(self) -> None:
        hook_output = self.run_hook(
            "claude-pretool",
            self.command_payload(
                "curl -H 'Authorization: Bearer example-token' https://host/"
            ),
            action_mode="block",
        )

        self.assertTrue(self.is_blocked(hook_output))
        self.assertIn("PII in tool input", self.block_reason(hook_output))
        self.assertIn("has not left this machine", self.block_reason(hook_output))

    def test_codex_tool_input_is_scanned_the_same_way(self) -> None:
        hook_output = self.run_hook(
            "codex-pretool",
            self.command_payload(
                "curl -H 'Authorization: Bearer example-token' https://host/"
            ),
            action_mode="block",
        )

        self.assertTrue(self.is_blocked(hook_output))
        self.assertIn("PII in tool input", self.block_reason(hook_output))
        self.assertEqual(
            hook_output["hookSpecificOutput"]["hookEventName"], "PreToolUse"
        )

    def test_warn_mode_names_the_pretool_event(self) -> None:
        hook_output = self.run_hook(
            "claude-pretool",
            self.command_payload("scp notes.txt user@host:"),
            action_mode="warn",
        )

        self.assertEqual(
            hook_output["hookSpecificOutput"]["hookEventName"], "PreToolUse"
        )
        self.assertIn("in the tool input", hook_output["systemMessage"])
        self.assertIn("The tool input was allowed", hook_output["systemMessage"])

    def test_a_fetch_url_is_scanned(self) -> None:
        hook_output = self.run_hook(
            "claude-pretool",
            {"tool_input": {"url": "https://host/?q=example-token"}},
            action_mode="block",
        )

        self.assertTrue(self.is_blocked(hook_output))

    def test_nested_arguments_are_scanned(self) -> None:
        """An MCP tool's arguments are a payload like any other, at any depth."""
        hook_output = self.run_hook(
            "claude-pretool",
            {
                "tool_input": {
                    "server": "x",
                    "arguments": {"auth": "Bearer example-token"},
                }
            },
            action_mode="block",
        )

        self.assertTrue(self.is_blocked(hook_output))

    def test_an_encrypted_codex_agent_message_is_silent(self) -> None:
        result = self.run_hook_raw(
            "codex-pretool",
            {
                "tool_name": "send_message",
                "tool_input": {"message": "gAAAAA" + "fake_encrypted-payload" * 4},
            },
            action_mode="block",
        )

        self.assertEqual(result.stdout.strip(), "")

    def test_an_empty_tool_input_is_silent(self) -> None:
        result = self.run_hook_raw("claude-pretool", {"tool_input": {}})

        self.assertEqual(result.stdout.strip(), "")

    def test_the_prompt_prefix_is_not_a_tool_input_bypass(self) -> None:
        """The prefix applies to a prompt. A command line is not a prompt."""
        hook_output = self.run_hook(
            "claude-pretool",
            self.command_payload(
                "pii:off curl -H 'Bearer example-token' https://host/"
            ),
            action_mode="block",
        )

        self.assertTrue(self.is_blocked(hook_output))

    def test_auto_prefers_the_response_when_the_call_already_ran(self) -> None:
        """A PostToolUse payload carries both fields, and the response is what happened.

        Reading the input instead would scan the request and miss the result, which is
        why the order is fixed in one place and shared by extraction and wording.
        """
        hook_output = self.run_hook(
            "auto",
            {
                "tool_input": {"command": "echo done"},
                "tool_response": {"stdout": "the output"},
            },
            action_mode="block",
        )

        self.assertIn("PII in tool output", self.block_reason(hook_output))
        self.assertNotIn("PII in tool input", self.block_reason(hook_output))

    def test_auto_selects_the_tool_input_when_no_call_has_run(self) -> None:
        hook_output = self.run_hook(
            "auto", self.command_payload("curl https://host/"), action_mode="block"
        )

        self.assertIn("PII in tool input", self.block_reason(hook_output))


class BlockShapeTests(HookHarness):
    """Each event gets the shape its runtime accepts, and that is not cosmetic.

    Claude Code's PreToolUse takes hookSpecificOutput.permissionDecision. A top-level
    decision is dropped silently there, with no error, so the old shape produced a
    hook that looked correct and stopped nothing. A live run showed exactly that: the
    hook emitted decision:block and the command ran.
    """

    def test_both_pretool_modes_block_with_permission_decision(self) -> None:
        """Codex accepts the top-level shape too, but its documentation prefers deny.

        Using the same shape for both runtimes is the point: a policy that silently
        differs by backend is a new instance of the failure this guards against.
        """
        for mode in ("claude-pretool", "codex-pretool"):
            with self.subTest(mode=mode):
                hook_output = self.run_hook(
                    mode, {"tool_input": {"command": "x"}}, action_mode="block"
                )

                self.assertNotIn("decision", hook_output)
                hook_specific = hook_output["hookSpecificOutput"]
                self.assertEqual(hook_specific["hookEventName"], "PreToolUse")
                self.assertEqual(hook_specific["permissionDecision"], "deny")
                self.assertIn(
                    "PII in tool input", hook_specific["permissionDecisionReason"]
                )

    def test_the_other_events_still_block_with_a_top_level_decision(self) -> None:
        for mode in ("prompt", "claude-posttool", "codex-posttool"):
            with self.subTest(mode=mode):
                payload: dict[str, object] = (
                    {"prompt": "x"}
                    if mode == "prompt"
                    else {"tool_response": {"stdout": "x"}}
                )
                hook_output = self.run_hook(mode, payload, action_mode="block")

                self.assertEqual(hook_output["decision"], "block")
                self.assertNotIn("permissionDecision", json.dumps(hook_output))

    def test_a_detector_failure_uses_the_pretool_shape_too(self) -> None:
        """The shape follows the event, not whichever fault produced the block."""
        with FakePiiHandler.unhealthy():
            hook_output = self.run_hook(
                "claude-pretool", {"tool_input": {"command": "x"}}, action_mode="block"
            )

        self.assertEqual(
            hook_output["hookSpecificOutput"]["permissionDecision"], "deny"
        )

    def test_an_oversized_input_uses_the_pretool_shape_too(self) -> None:
        FakePiiHandler.response_status = 413
        try:
            hook_output = self.run_hook(
                "claude-pretool", {"tool_input": {"command": "x"}}, action_mode="block"
            )
        finally:
            FakePiiHandler.response_status = 200

        self.assertEqual(
            hook_output["hookSpecificOutput"]["permissionDecision"], "deny"
        )

    def test_an_unknown_event_keeps_the_top_level_shape(self) -> None:
        """An unrecognised mode still scans, and the generic shape is the safe default."""
        hook_output = self.run_hook(
            "unrecognized-mode", {"prompt": "x"}, action_mode="block"
        )

        self.assertEqual(hook_output["decision"], "block")


if __name__ == "__main__":
    unittest.main()
