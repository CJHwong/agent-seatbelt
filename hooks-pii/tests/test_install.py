#!/usr/bin/env python3
"""Tests for install.sh, run against a throwaway HOME.

install.sh is the only thing that writes the agent configuration, and it is the one
place where a mistake is silent: a hook entry with the wrong command or matcher
never runs, and nothing tells anyone. So these tests assert on the configuration
that comes out, not on the fact that the script exited zero.

Every test runs the real script with three things pinned, which is all the
isolation it needs:

  HOME                 a temporary directory, so every write lands there and the
                       real ~/.claude and ~/.codex are never referenced
  HOOKS_PII_BASE_URL   file:// pointing at this checkout, so nothing reaches the
                       network and the installed files are this repo's
  HOOKS_PII_NATIVE_BASE_URL
                       file:// pointing at stand-in release assets, and a stand-in
                       uname that names the platform, so every platform branch
                       runs on any machine
  --no-pilot           so no model is resolved, downloaded, or left running

No test starts a server, downloads anything, or needs a model dependency.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pty
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from fake_pii_server import stop_socket_fixture
from hook_harness import free_port, started_servers, stop_started_servers


TESTS_DIR = Path(__file__).resolve().parent
HOOKS_DIR = TESTS_DIR.parent
INSTALL = HOOKS_DIR / "install.sh"
SOURCE_URL = f"file://{HOOKS_DIR}"
FAKE_SERVER = TESTS_DIR / "fake_pii_server.py"

# Pin the interpreter by absolute path. subprocess resolves a bare name against the
# CHILD's PATH (os.get_exec_path(env)), so the test that strips PATH to hide jq
# would otherwise swap in the system bash 3.2: that shell has no BASH_XTRACEFD, so
# cov_env.sh points stderr at the trace file and the refusal message vanishes from
# the stderr the test is asserting on.
BASH = shutil.which("bash") or "/bin/bash"

# The files the installer copies, by their path under ~/.claude/hooks/pii, then their
# path in the checkout. They are the only files it should ever create under a HOME
# apart from the two agent configuration files.
SERVER_FILES = (
    "server.py",
    "answer.py",
    "detectors/__init__.py",
    "detectors/redact.py",
    "detectors/redact_torch.py",
    "detectors/privacy_filter.py",
    "detectors/tagger.py",
    "detectors/secret_judge.py",
    "rules/__init__.py",
    "rules/engine.py",
    "rules/harmless.py",
    "rules/tagger_rules.py",
    "rules/secrets.py",
    "rules/cl100k_base.tokens.gz",
    "requirements-tagger.txt",
    "requirements-openai.txt",
    "requirements-redact.txt",
    "requirements-redact-torch.txt",
)
HOOK_FILES = {
    **{name: f"server/{name}" for name in SERVER_FILES},
    "run-server.sh": "hook/run-server.sh",
    "check.sh": "hook/check.sh",
}


# The platforms the release carries a native build for, by uname -s and -m.
NATIVE_ASSETS = {
    ("Linux", "x86_64"): "pii_rules_native-linux-x86_64.abi3.so",
    ("Darwin", "arm64"): "pii_rules_native-darwin-arm64.abi3.so",
}
NATIVE_FILE = "rules/pii_rules_native.abi3.so"
CLIENT_FILE = "hook"
# Stands in for the native hook command. It runs, which is all the installer checks.
# Hands every call to check.sh in its own folder, as the real build does with a
# call it cannot settle.
RUNNABLE_CLIENT = (
    "#!/bin/sh\n"
    'if [ "$1" = --transport-version ]; then echo unix-v2; exit 0; fi\n'
    'exec "$(dirname "$0")/check.sh" "$@"\n'
)
# A release from before the hook folder, with a server up: it answers a call it can
# settle, and hands any other to pii-check.sh, which an install of these files no
# longer has.
OLDER_RELEASE_CLIENT = """#!/bin/sh
case "${PII_SERVER_MODE:-redact}" in
    redact|redact-torch|openai|rules|tagger) cat >/dev/null; exit 0 ;;
esac
exec "$(dirname "$0")/pii-check.sh" "$@"
"""

# Answers -s and -m from the environment and defers everything else. The shell
# only reads these two, so the stand-in needs nothing more.
FAKE_UNAME = """#!/bin/sh
case "$1" in
    -s) echo "$FAKE_UNAME_S" ;;
    -m) echo "$FAKE_UNAME_M" ;;
    *) exec /usr/bin/uname "$@" ;;
esac
"""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_on_terminal(
    command: list[str], environment: dict[str, str], answer: str
) -> subprocess.CompletedProcess[str]:
    """Run `command` on a fresh pseudo-terminal and type `answer` at the risk prompt.

    The installer reads its answer from /dev/tty, not stdin, so a pipe cannot
    answer it. pty.fork makes the child a session leader whose controlling
    terminal is the pty, which is what /dev/tty opens. stdout and stderr both
    land on the terminal, so the output comes back as one stream in stdout.
    """
    pid, terminal = pty.fork()
    if pid == 0:
        os.execve(command[0], command, environment)
    output = b""
    answered = False
    deadline = time.monotonic() + 120
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([terminal], [], [], 1)
            if not ready:
                continue
            try:
                chunk = os.read(terminal, 4096)
            except OSError:  # EIO once the child closes the terminal
                break
            if not chunk:
                break
            output += chunk
            if not answered and b"Proceed? [Y/n]" in output:
                os.write(terminal, answer.encode())
                answered = True
    finally:
        os.close(terminal)
    _, status = os.waitpid(pid, 0)
    return subprocess.CompletedProcess(
        command, os.waitstatus_to_exitcode(status), output.decode(errors="replace"), ""
    )


class InstallerHarness(unittest.TestCase):
    """Runs install.sh in an isolated HOME. Holds no tests."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="opf-install-test.")
        self.addCleanup(self._temporary.cleanup)
        self.home = Path(self._temporary.name)
        # Outside HOME, so the files the installer writes stay the only files
        # under it.
        fixtures = tempfile.TemporaryDirectory(prefix="opf-install-fixtures.")
        self.addCleanup(fixtures.cleanup)
        self.release = Path(fixtures.name) / "release"
        self.release.mkdir()
        for asset in NATIVE_ASSETS.values():
            (self.release / asset).write_text(f"stand-in {asset}\n")
        self.fake_bin = Path(fixtures.name) / "bin"
        self.fake_bin.mkdir()
        (self.fake_bin / "uname").write_text(FAKE_UNAME)
        (self.fake_bin / "uname").chmod(0o755)

    def add_agent(self, name: str) -> None:
        (self.home / f".{name}").mkdir(parents=True, exist_ok=True)

    def run_installer(
        self,
        *args: str,
        extra_env: dict[str, str] | None = None,
        source: Path | None = None,
        pilot: bool = False,
        piped: bool = False,
        platform: tuple[str, str] = ("Linux", "x86_64"),
        confirm: bool = False,
        terminal_input: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run the real installer against the temporary HOME.

        `source` overrides where the scripts are fetched from, which is how the
        cold-start pilot test substitutes a fake server. `pilot` enables the pilot
        run, which is off by default because it resolves model dependencies and
        leaves a listening process behind. `piped` feeds the script on stdin the way
        a `curl | bash` install does, which leaves `$0` as "bash" instead of a path.
        `platform` is what uname reports, as (-s, -m). `confirm` leaves out --yes,
        so the run reaches the risk prompt. It also starts a new session, which
        drops the controlling terminal, so the prompt finds no /dev/tty to ask
        on even when the suite runs from a shell. `terminal_input` runs the
        installer on a pseudo-terminal instead and types that answer at the
        prompt; it implies `confirm`.
        """
        environment = os.environ.copy()
        # Cleared first so an inherited one cannot decide the test.
        environment.pop("HOOKS_PII_BASE_URL", None)
        environment.update(
            {
                "HOME": str(self.home),
                "HOOKS_PII_BASE_URL": f"file://{source or HOOKS_DIR}",
                "HOOKS_PII_NATIVE_BASE_URL": f"file://{self.release}",
                "FAKE_UNAME_S": platform[0],
                "FAKE_UNAME_M": platform[1],
                "PATH": f"{self.fake_bin}{os.pathsep}{environment.get('PATH', '')}",
                "PII_PORT": str(free_port()),
                # Never the default path: the user's own server listens there.
                "PII_SOCKET": str(self.home / "run" / "pii.sock"),
                "PII_SERVER_LOG": str(self.home / "server.log"),
            }
        )
        for key in (
            "PII_SERVER_MODE",
            "PII_ACTION_MODE",
            "PII_LEVEL",
            "PII_SERVER_LOG",
        ):
            if extra_env is None or key not in extra_env:
                environment.pop(key, None)
        if extra_env:
            environment.update(extra_env)
        command = [BASH, "-s", "--"] if piped else [BASH, str(INSTALL)]
        if not confirm and terminal_input is None:
            command.append("--yes")
        if not pilot:
            command.append("--no-pilot")
        command.extend(args)
        if terminal_input is not None:
            return run_on_terminal(command, environment, terminal_input)
        return subprocess.run(
            command,
            env=environment,
            input=INSTALL.read_text() if piped else None,
            text=True,
            capture_output=True,
            check=False,
            start_new_session=confirm,
        )

    def fake_source(self, server_script: Path | None = None) -> Path:
        """A copy of this checkout whose server.py is a stand-in.

        The installer downloads whatever the base URL serves and then runs it as
        the server, so pointing the base URL here lets the pilot start something
        that answers /health in milliseconds instead of loading a model.
        """
        source = self.home / "source"
        for checkout_path in HOOK_FILES.values():
            (source / checkout_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(HOOKS_DIR / checkout_path, source / checkout_path)
        shutil.copy2(server_script or FAKE_SERVER, source / "server" / "server.py")
        return source

    def reap(self, port: int) -> None:
        """Stop the server that the pilot leaves running."""
        stop_started_servers(port)

    def write_fake_uv(self, record: Path) -> None:
        """A uv that records each call, and builds the venv the launcher execs.

        The launcher creates a per-mode venv and installs that mode's
        requirements before it starts the server. The record keeps each call so
        the pilot test can assert both, and the venv python runs the server the
        installer staged.
        """
        uv = self.fake_bin / "uv"
        uv.write_text(
            f"""#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
path = os.environ["FAKE_UV_RECORD"]
try:
    with open(path) as handle:
        calls = json.load(handle)
except (OSError, ValueError):
    calls = []
calls.append(args)
with open(path, "w") as handle:
    json.dump(calls, handle)
if args[:1] == ["venv"]:
    venv = args[-1]
    os.makedirs(os.path.join(venv, "bin"), exist_ok=True)
    python = os.path.join(venv, "bin", "python")
    with open(python, "w") as handle:
        handle.write("#!" + "/bin/sh" + chr(10))
        handle.write("exec " + sys.executable + ' "$@"' + chr(10))
    os.chmod(python, 0o755)
sys.exit(0)
"""
        )
        uv.chmod(0o755)

    def installed_dir(self) -> Path:
        return self.home / ".claude" / "hooks" / "pii"

    def settings(self) -> dict:
        return json.loads((self.home / ".claude" / "settings.json").read_text())

    def entries(self, document: dict, event: str) -> list[dict]:
        return document["hooks"][event]

    def commands(self, document: dict, event: str) -> list[str]:
        return [
            hook["command"]
            for group in self.entries(document, event)
            for hook in group["hooks"]
        ]

    def files_under_home(self) -> set[str]:
        return {
            str(path.relative_to(self.home))
            for path in self.home.rglob("*")
            if path.is_file()
        }


class InstalledFileTests(InstallerHarness):
    """The scripts land where both agents look for them."""

    def test_every_file_is_installed(self) -> None:
        self.add_agent("claude")
        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 0, result.stderr)
        for name in HOOK_FILES:
            self.assertTrue((self.installed_dir() / name).is_file(), f"{name} missing")

    def test_the_hook_is_executable(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex")

        self.assertTrue(os.access(self.installed_dir() / "check.sh", os.X_OK))

    def test_the_launcher_is_executable(self) -> None:
        """check.sh invokes it with bash, but a direct start should work too."""
        self.add_agent("claude")
        self.run_installer("--no-codex")

        self.assertTrue(os.access(self.installed_dir() / "run-server.sh", os.X_OK))

    def test_the_installed_files_are_this_checkout(self) -> None:
        """A copy that silently differs from the source is the failure to catch."""
        self.add_agent("claude")
        self.run_installer("--no-codex")

        for name, checkout_path in HOOK_FILES.items():
            self.assertEqual(
                digest(self.installed_dir() / name),
                digest(HOOKS_DIR / checkout_path),
                f"{name} was installed with different content",
            )


class NativeEngineTests(InstallerHarness):
    """The native rules engine is optional: its absence must never fail an install."""

    def test_each_supported_platform_gets_its_own_build(self) -> None:
        for platform, asset in NATIVE_ASSETS.items():
            with self.subTest(platform=platform):
                self.add_agent("claude")
                result = self.run_installer("--no-codex", platform=platform)

                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    digest(self.installed_dir() / NATIVE_FILE),
                    digest(self.release / asset),
                )
                self.assertIn(
                    f"Installed: {self.installed_dir() / NATIVE_FILE}", result.stdout
                )

    def test_another_platform_keeps_the_python_engine(self) -> None:
        self.add_agent("claude")
        # A build left from an earlier install must not outlive this one.
        (self.installed_dir() / NATIVE_FILE).parent.mkdir(parents=True)
        (self.installed_dir() / NATIVE_FILE).write_text("stale")
        result = self.run_installer("--no-codex", platform=("Linux", "aarch64"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.installed_dir() / NATIVE_FILE).exists())
        self.assertIn(
            "No native rules engine is built for Linux aarch64", result.stdout
        )

    def test_a_failed_download_keeps_the_python_engine(self) -> None:
        self.add_agent("claude")
        (self.installed_dir() / NATIVE_FILE).parent.mkdir(parents=True)
        (self.installed_dir() / NATIVE_FILE).write_text("stale")
        for asset in NATIVE_ASSETS.values():
            (self.release / asset).unlink()
        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.installed_dir() / NATIVE_FILE).exists())
        self.assertFalse((self.installed_dir() / f"{NATIVE_FILE}.part").exists())
        self.assertIn(
            "Could not download the native rules engine for linux-x86_64", result.stderr
        )


class NativeHookCommandTests(InstallerHarness):
    """Claude Code runs the native hook command when one is built and runs here."""

    def release_client(self, content: str = RUNNABLE_CLIENT) -> None:
        (self.release / "pii-hook-linux-x86_64").write_text(content)

    def wired(self, document: dict) -> list[str]:
        return [
            command
            for event in ("UserPromptSubmit", "PreToolUse", "PostToolUse")
            for command in self.commands(document, event)
        ]

    def codex_hooks(self) -> dict:
        return json.loads((self.home / ".codex" / "hooks.json").read_text())

    def test_a_build_that_runs_becomes_the_command_of_both_agents(self) -> None:
        self.add_agent("claude")
        self.add_agent("codex")
        self.release_client()
        result = self.run_installer()

        self.assertEqual(result.returncode, 0, result.stderr)
        client = self.installed_dir() / CLIENT_FILE
        self.assertTrue(os.access(client, os.X_OK))
        self.assertIn(f"Installed: {client}", result.stdout)
        self.assertEqual(
            self.wired(self.settings()),
            [
                f"{client} --mode prompt",
                f"{client} --mode claude-pretool",
                f"{client} --mode claude-posttool",
            ],
        )
        self.assertEqual(
            self.wired(self.codex_hooks()),
            [
                f"{client} --mode prompt",
                f"{client} --mode codex-pretool",
                f"{client} --mode codex-posttool",
            ],
        )

    def test_a_new_codex_command_warns_that_codex_scans_nothing_until_trusted(
        self,
    ) -> None:
        """Codex binds trust to the command string, so the move stops its scan."""
        self.add_agent("codex")
        self.run_installer()
        self.release_client()

        result = self.run_installer()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Codex scans nothing until you trust", result.stdout)

    def test_a_new_name_warns_that_codex_scans_nothing_until_trusted(self) -> None:
        """Codex hashes the whole entry, so an install from before the names needs trust."""
        self.add_agent("codex")
        self.release_client()
        self.run_installer()
        path = self.home / ".codex" / "hooks.json"
        document = self.codex_hooks()
        for groups in document["hooks"].values():
            for hook in groups[0]["hooks"]:
                del hook["statusMessage"]
        path.write_text(json.dumps(document))

        result = self.run_installer()

        self.assertIn("Codex scans nothing until you trust", result.stdout)
        for event in ("UserPromptSubmit", "PreToolUse", "PostToolUse"):
            self.assertEqual(len(self.commands(self.codex_hooks(), event)), 1)

    def test_the_same_codex_command_does_not_warn(self) -> None:
        self.add_agent("codex")
        self.release_client()
        self.run_installer()

        result = self.run_installer()

        self.assertNotIn("Codex scans nothing until you trust", result.stdout)

    def test_a_build_that_hands_off_to_another_script_leaves_the_script(
        self,
    ) -> None:
        """Until a release is cut from these files, the latest one is older than them."""
        self.add_agent("claude")
        self.release_client(OLDER_RELEASE_CLIENT)
        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.installed_dir() / CLIENT_FILE).exists())
        self.assertIn(
            "Could not install the native hook command for linux-x86_64", result.stderr
        )
        script = self.installed_dir() / "check.sh"
        self.assertEqual(
            self.commands(self.settings(), "UserPromptSubmit"),
            [f"{script} --mode prompt"],
        )

    def test_a_tcp_only_build_leaves_the_private_socket_script(self) -> None:
        self.add_agent("claude")
        self.release_client('#!/bin/sh\nexec "$(dirname "$0")/check.sh" "$@"\n')

        result = self.run_installer("--no-codex", extra_env={"PII_PORT": ""})

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.installed_dir() / CLIENT_FILE).exists())
        script = self.installed_dir() / "check.sh"
        self.assertEqual(
            self.commands(self.settings(), "UserPromptSubmit"),
            [f"{script} --mode prompt"],
        )

    def test_the_probe_of_a_build_leaves_no_skip_event(self) -> None:
        self.add_agent("claude")
        self.release_client()
        self.run_installer("--no-codex")

        self.assertFalse((self.home / ".cache" / "pii" / "pii-skips.log").exists())

    def test_a_build_that_cannot_run_leaves_the_script(self) -> None:
        self.add_agent("claude")
        self.release_client("#!/bin/sh\nexit 126\n")
        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.installed_dir() / CLIENT_FILE).exists())
        self.assertFalse((self.installed_dir() / f"{CLIENT_FILE}.part").exists())
        self.assertIn(
            "Could not install the native hook command for linux-x86_64", result.stderr
        )
        script = self.installed_dir() / "check.sh"
        self.assertEqual(
            self.commands(self.settings(), "UserPromptSubmit"),
            [f"{script} --mode prompt"],
        )

    def test_another_platform_removes_an_earlier_build(self) -> None:
        self.add_agent("claude")
        self.installed_dir().mkdir(parents=True)
        (self.installed_dir() / CLIENT_FILE).write_text("stale")
        result = self.run_installer("--no-codex", platform=("Linux", "aarch64"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.installed_dir() / CLIENT_FILE).exists())
        self.assertIn(
            "No native hook command is built for Linux aarch64", result.stdout
        )

    def test_moving_between_the_script_and_the_build_keeps_one_entry_per_event(
        self,
    ) -> None:
        self.add_agent("claude")
        client = self.installed_dir() / CLIENT_FILE
        script = self.installed_dir() / "check.sh"

        self.run_installer("--no-codex")
        self.release_client()
        self.run_installer("--no-codex")
        self.assertEqual(
            self.commands(self.settings(), "PreToolUse"),
            [f"{client} --mode claude-pretool"],
        )

        (self.release / "pii-hook-linux-x86_64").unlink()
        self.run_installer("--no-codex")
        self.assertEqual(
            self.commands(self.settings(), "PreToolUse"),
            [f"{script} --mode claude-pretool"],
        )


class MigrationTests(InstallerHarness):
    """An install from before ~/.claude/hooks/pii moves into it and leaves nothing behind."""

    LEGACY_FILES = (
        "pii-server.py",
        "pii_hook.py",
        "pii_redact_lite.py",
        "pii_redact_torch.py",
        "pii_opf.py",
        "pii_tagger.py",
        "pii_rules.py",
        "pii_tagger_rules.py",
        "pii_secret_patterns.py",
        "cl100k_base.tokens.gz",
        "pii_rules_native.abi3.so",
    )
    # The paths an agent session from before the move may still run.
    LEGACY_ENTRIES = ("pii-check.sh", "pii-hook")

    def legacy_install(self, command: str, prefix: str = "") -> None:
        """The files and the entries an older installer left, wired to `command`.

        `prefix` goes before the path in each entry, as a hand edit puts it there.
        """
        hooks = self.home / ".claude" / "hooks"
        hooks.mkdir(parents=True)
        for name in self.LEGACY_FILES + self.LEGACY_ENTRIES:
            (hooks / name).write_text("old")
        legacy = prefix + str(hooks / command)
        document = {
            "hooks": {
                "UserPromptSubmit": [
                    {
                        "hooks": [
                            {"type": "command", "command": f"{legacy} --mode prompt"}
                        ]
                    }
                ],
                "PreToolUse": [
                    {
                        "matcher": "Bash",
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"{legacy} --mode claude-pretool",
                            }
                        ],
                    }
                ],
            }
        }
        (self.home / ".claude" / "settings.json").write_text(json.dumps(document))
        codex = {
            "hooks": {
                "UserPromptSubmit": [
                    {
                        "hooks": [
                            {"type": "command", "command": f"{legacy} --mode prompt"}
                        ]
                    }
                ]
            }
        }
        (self.home / ".codex").mkdir(exist_ok=True)
        (self.home / ".codex" / "hooks.json").write_text(json.dumps(codex))

    def test_the_old_files_are_removed_and_others_are_kept(self) -> None:
        self.add_agent("claude")
        self.legacy_install("pii-check.sh")
        foreign = self.home / ".claude" / "hooks" / "another-tool.sh"
        foreign.write_text("not ours")

        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 0, result.stderr)
        hooks = self.home / ".claude" / "hooks"
        self.assertEqual(
            [name for name in self.LEGACY_FILES if (hooks / name).exists()], []
        )
        self.assertEqual(foreign.read_text(), "not ours")
        self.assertIn(f"Removed the old {hooks / 'pii_hook.py'}", result.stdout)

    def test_an_old_entry_point_runs_the_current_command(self) -> None:
        """A session that started before the move keeps calling the old path."""
        self.add_agent("claude")
        self.legacy_install("pii-check.sh")

        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 0, result.stderr)
        hooks = self.home / ".claude" / "hooks"
        script = self.installed_dir() / "check.sh"
        for name in self.LEGACY_ENTRIES:
            self.assertIn(f"Pointed {hooks / name} at {script}", result.stdout)
        called = subprocess.run(
            [str(hooks / "pii-check.sh"), "--mode", "prompt"],
            input="",
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "HOME": str(self.home),
                "PII_SERVER_MODE": "handoff-probe",
                "PII_SKIP_EVENT_PATH": os.devnull,
            },
            check=False,
        )
        self.assertEqual(called.returncode, 0, called.stderr)
        self.assertIn("PII scanner skipped", called.stdout)

    def test_an_old_entry_point_follows_the_build(self) -> None:
        self.add_agent("claude")
        self.legacy_install("pii-hook")
        (self.release / "pii-hook-linux-x86_64").write_text(RUNNABLE_CLIENT)

        self.run_installer("--no-codex")

        client = self.installed_dir() / CLIENT_FILE
        entry = self.home / ".claude" / "hooks" / "pii-hook"
        self.assertIn(f'exec "{client}" "$@"', entry.read_text())
        self.assertTrue(os.access(entry, os.X_OK))

    def test_a_fresh_install_writes_no_old_entry_point(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex")

        hooks = self.home / ".claude" / "hooks"
        self.assertEqual(
            [name for name in self.LEGACY_ENTRIES if (hooks / name).exists()], []
        )

    def test_the_old_bytecode_goes_and_another_hooks_stays(self) -> None:
        """Python wrote bytecode for the old modules beside them, in a shared folder."""
        self.add_agent("claude")
        self.legacy_install("pii-check.sh")
        cache = self.home / ".claude" / "hooks" / "__pycache__"
        cache.mkdir()
        (cache / "pii_rules.cpython-311.pyc").write_text("old")
        (cache / "another_tool.cpython-311.pyc").write_text("not ours")

        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            sorted(path.name for path in cache.iterdir()),
            ["another_tool.cpython-311.pyc"],
        )

    def test_a_bytecode_folder_left_empty_is_removed(self) -> None:
        self.add_agent("claude")
        self.legacy_install("pii-check.sh")
        cache = self.home / ".claude" / "hooks" / "__pycache__"
        cache.mkdir()
        (cache / "pii_hook.cpython-311.pyc").write_text("old")

        self.run_installer("--no-codex")

        self.assertFalse(cache.exists())

    def test_entries_through_the_old_script_move_to_the_new_command(self) -> None:
        self.add_agent("claude")
        self.add_agent("codex")
        self.legacy_install("pii-check.sh")
        (self.release / "pii-hook-linux-x86_64").write_text(RUNNABLE_CLIENT)

        result = self.run_installer()

        self.assertEqual(result.returncode, 0, result.stderr)
        client = self.installed_dir() / CLIENT_FILE
        self.assertEqual(
            self.commands(self.settings(), "UserPromptSubmit"),
            [f"{client} --mode prompt"],
        )
        self.assertEqual(
            self.commands(self.settings(), "PreToolUse"),
            [f"{client} --mode claude-pretool"],
        )
        codex = json.loads((self.home / ".codex" / "hooks.json").read_text())
        self.assertEqual(
            self.commands(codex, "UserPromptSubmit"), [f"{client} --mode prompt"]
        )
        self.assertIn("Codex scans nothing until you trust", result.stdout)

    def test_entries_through_the_old_native_command_move_to_the_new_script(
        self,
    ) -> None:
        self.add_agent("claude")
        self.legacy_install("pii-hook")

        result = self.run_installer("--no-codex", platform=("Linux", "aarch64"))

        self.assertEqual(result.returncode, 0, result.stderr)
        script = self.installed_dir() / "check.sh"
        self.assertEqual(
            self.commands(self.settings(), "UserPromptSubmit"),
            [f"{script} --mode prompt"],
        )

    def test_an_old_entry_with_a_command_prefix_moves_to_the_new_command(
        self,
    ) -> None:
        """A hand edit can put `env PII_SERVER_MODE=tagger` before the old path.

        The entry stayed beside the new one, so each call ran both, and the old one
        failed with exit 127 once its file was gone.
        """
        self.add_agent("claude")
        self.add_agent("codex")
        self.legacy_install("pii-hook", prefix="env PII_SERVER_MODE=tagger ")
        (self.release / "pii-hook-linux-x86_64").write_text(RUNNABLE_CLIENT)

        result = self.run_installer()

        self.assertEqual(result.returncode, 0, result.stderr)
        client = self.installed_dir() / CLIENT_FILE
        self.assertEqual(
            self.commands(self.settings(), "UserPromptSubmit"),
            [f"{client} --mode prompt"],
        )
        self.assertEqual(
            self.commands(self.settings(), "PreToolUse"),
            [f"{client} --mode claude-pretool"],
        )
        codex = json.loads((self.home / ".codex" / "hooks.json").read_text())
        self.assertEqual(
            self.commands(codex, "UserPromptSubmit"), [f"{client} --mode prompt"]
        )

    def test_an_old_entry_beside_the_new_one_leaves_one_entry(self) -> None:
        """An upgrade that missed the old entry left it before the new one.

        Replacing the old entry alone made two copies of the new one. Codex binds trust
        to an entry's place, so the copy that remains has moved and needs a re-trust.
        """
        self.add_agent("claude")
        self.add_agent("codex")
        self.legacy_install("pii-hook", prefix="env PII_SERVER_MODE=tagger ")
        (self.release / "pii-hook-linux-x86_64").write_text(RUNNABLE_CLIENT)
        client = self.installed_dir() / CLIENT_FILE
        current = {"hooks": [{"type": "command", "command": f"{client} --mode prompt"}]}
        for path in (
            self.home / ".claude" / "settings.json",
            self.home / ".codex" / "hooks.json",
        ):
            document = json.loads(path.read_text())
            document["hooks"]["UserPromptSubmit"].append(current)
            path.write_text(json.dumps(document))

        result = self.run_installer()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.commands(self.settings(), "UserPromptSubmit"),
            [f"{client} --mode prompt"],
        )
        codex = json.loads((self.home / ".codex" / "hooks.json").read_text())
        self.assertEqual(
            self.commands(codex, "UserPromptSubmit"), [f"{client} --mode prompt"]
        )
        self.assertIn("Codex scans nothing until you trust", result.stdout)


class ClaudeWiringTests(InstallerHarness):
    """The entries Claude Code reads."""

    def test_prompt_and_tool_use_are_both_wired(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex")

        document = self.settings()
        hook = str(self.installed_dir() / "check.sh")
        self.assertEqual(
            self.commands(document, "UserPromptSubmit"), [f"{hook} --mode prompt"]
        )
        self.assertEqual(
            self.commands(document, "PostToolUse"), [f"{hook} --mode claude-posttool"]
        )

    def test_each_entry_carries_a_timeout(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex")

        for event in ("UserPromptSubmit", "PostToolUse"):
            for group in self.entries(self.settings(), event):
                for hook in group["hooks"]:
                    self.assertEqual(hook["type"], "command")
                    self.assertIsInstance(hook["timeout"], int)

    def test_the_matcher_scans_reads_and_leaves_writes_alone(self) -> None:
        """The matcher is the whole decision about which tool output gets scanned.

        Read-capable tools carry external content, so a leaked secret can arrive
        through them. Edit and Write only carry what the agent already wrote, so
        scanning them is wasted work.
        """
        self.add_agent("claude")
        self.run_installer("--no-codex")

        pattern = self.entries(self.settings(), "PostToolUse")[0]["matcher"]
        for scanned in (
            "Bash",
            "Read",
            "NotebookRead",
            "WebFetch",
            "WebSearch",
            "mcp__jira__get",
        ):
            self.assertRegex(scanned, pattern, f"{scanned} should be scanned")
        for skipped in ("Edit", "Write", "Glob", "LS", "apply_patch"):
            self.assertIsNone(
                re.fullmatch(pattern, skipped), f"{skipped} should be skipped"
            )

    def test_prompt_only_skips_the_tool_use_entry(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex", "--prompt-only")

        document = self.settings()
        self.assertEqual(len(self.commands(document, "UserPromptSubmit")), 1)
        self.assertNotIn("PostToolUse", document["hooks"])

    def test_the_tool_input_entry_is_wired(self) -> None:
        """The one intercept point where the value has not left yet."""
        self.add_agent("claude")
        self.run_installer("--no-codex")

        hook = str(self.installed_dir() / "check.sh")
        self.assertEqual(
            self.commands(self.settings(), "PreToolUse"),
            [f"{hook} --mode claude-pretool"],
        )

    def test_the_tool_input_matcher_covers_commands_not_paths(self) -> None:
        """The matcher names tools, so one Bash entry covers wget, curl and scp.

        Read's input is a path and Write's is the agent's own content, so neither is
        worth scanning before it runs. This is the same reasoning the post-tool
        matcher uses to leave Edit and Write out.
        """
        self.add_agent("claude")
        self.run_installer("--no-codex")

        pattern = self.entries(self.settings(), "PreToolUse")[0]["matcher"]
        for scanned in (
            "Bash",
            "exec_command",
            "WebFetch",
            "WebSearch",
            "Agent",
            "Task",
            "mcp__github__push",
        ):
            self.assertRegex(scanned, pattern, f"{scanned} should be scanned")
        for skipped in ("Read", "NotebookRead", "Edit", "Write", "Glob", "LS"):
            self.assertIsNone(
                re.fullmatch(pattern, skipped), f"{skipped} should not be scanned"
            )

    def test_prompt_only_skips_the_tool_input_entry_too(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex", "--prompt-only")

        document = self.settings()
        self.assertNotIn("PreToolUse", document["hooks"])
        self.assertNotIn("PostToolUse", document["hooks"])


class CodexWiringTests(InstallerHarness):
    """Codex reads a different file and needs a different matcher."""

    def codex_settings(self) -> dict:
        return json.loads((self.home / ".codex" / "hooks.json").read_text())

    def test_codex_is_wired_when_present(self) -> None:
        self.add_agent("claude")
        self.add_agent("codex")
        self.run_installer()

        document = self.codex_settings()
        hook = str(self.installed_dir() / "check.sh")
        self.assertEqual(
            self.commands(document, "UserPromptSubmit"), [f"{hook} --mode prompt"]
        )
        self.assertEqual(
            self.commands(document, "PostToolUse"), [f"{hook} --mode codex-posttool"]
        )

    def test_codex_uses_a_wildcard_matcher(self) -> None:
        """Codex tool identifiers vary by runtime, so the hook filters the text itself."""
        self.add_agent("codex")
        self.run_installer()

        self.assertEqual(
            self.entries(self.codex_settings(), "PostToolUse")[0]["matcher"], "*"
        )

    def test_no_codex_skips_a_present_codex(self) -> None:
        self.add_agent("claude")
        self.add_agent("codex")
        self.run_installer("--no-codex")

        self.assertFalse((self.home / ".codex" / "hooks.json").exists())

    def test_codex_gets_a_tool_input_entry_with_a_wildcard_matcher(self) -> None:
        """Codex resolves Edit, Write and apply_patch to one name and renames its shell
        tool across versions, so the wildcard is the stable choice, as for its post-tool
        entry. The hook filters the text itself."""
        self.add_agent("codex")
        self.run_installer()

        hook = str(self.installed_dir() / "check.sh")
        self.assertEqual(
            self.commands(self.codex_settings(), "PreToolUse"),
            [f"{hook} --mode codex-pretool"],
        )
        self.assertEqual(
            self.entries(self.codex_settings(), "PreToolUse")[0]["matcher"], "*"
        )

    def test_both_agents_share_one_installed_script(self) -> None:
        self.add_agent("claude")
        self.add_agent("codex")
        self.run_installer()

        codex_hook = str(self.installed_dir() / "check.sh")
        self.assertIn(
            f"{codex_hook} --mode prompt",
            self.commands(self.codex_settings(), "UserPromptSubmit"),
        )
        self.assertIn(
            f"{codex_hook} --mode prompt",
            self.commands(self.settings(), "UserPromptSubmit"),
        )


class HookNameTests(InstallerHarness):
    """Codex lists a hook by its statusMessage, and shows "Unnamed hook" without one."""

    def test_each_entry_has_a_name_in_both_agents(self) -> None:
        self.add_agent("claude")
        self.add_agent("codex")
        self.run_installer()

        for agent, file in ((".claude", "settings.json"), (".codex", "hooks.json")):
            document = json.loads((self.home / agent / file).read_text())
            names = {
                event: [
                    hook["statusMessage"]
                    for group in self.entries(document, event)
                    for hook in group["hooks"]
                ]
                for event in ("UserPromptSubmit", "PreToolUse", "PostToolUse")
            }
            self.assertEqual(
                names,
                {
                    "UserPromptSubmit": ["PII detector: check the prompt"],
                    "PreToolUse": ["PII detector: check the tool input"],
                    "PostToolUse": ["PII detector: check the tool output"],
                },
            )


class IdempotencyTests(InstallerHarness):
    """Re-running is documented as safe, and it is how a matcher change propagates."""

    def test_running_twice_does_not_duplicate_an_entry(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex")
        self.run_installer("--no-codex")

        document = self.settings()
        self.assertEqual(len(self.commands(document, "UserPromptSubmit")), 1)
        self.assertEqual(len(self.entries(document, "PostToolUse")), 1)

    def test_a_timeout_the_user_set_is_kept(self) -> None:
        """A slower machine raises it. A reset would also make Codex ask for trust again."""
        self.add_agent("claude")
        self.add_agent("codex")
        self.run_installer()
        files = (
            self.home / ".claude" / "settings.json",
            self.home / ".codex" / "hooks.json",
        )
        events = ("UserPromptSubmit", "PreToolUse", "PostToolUse")
        for file in files:
            document = json.loads(file.read_text())
            for event in events:
                document["hooks"][event][0]["hooks"][0]["timeout"] = 30
            file.write_text(json.dumps(document))

        result = self.run_installer()

        self.assertNotIn("Codex scans nothing until you trust", result.stdout)
        for file in files:
            document = json.loads(file.read_text())
            for event in events:
                hook = self.entries(document, event)[0]["hooks"][0]
                self.assertEqual(hook["timeout"], 30)

    def test_an_entry_without_a_timeout_gets_the_default(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex")
        file = self.home / ".claude" / "settings.json"
        document = self.settings()
        del document["hooks"]["PreToolUse"][0]["hooks"][0]["timeout"]
        file.write_text(json.dumps(document))

        self.run_installer("--no-codex")

        hook = self.entries(self.settings(), "PreToolUse")[0]["hooks"][0]
        self.assertEqual(hook["timeout"], 60)

    def test_the_old_default_timeout_is_raised(self) -> None:
        """20 seconds ends before a cold start does, and a timed-out hook decides nothing."""
        self.add_agent("codex")
        self.run_installer()
        file = self.home / ".codex" / "hooks.json"
        document = json.loads(file.read_text())
        document["hooks"]["PreToolUse"][0]["hooks"][0]["timeout"] = 20
        file.write_text(json.dumps(document))

        result = self.run_installer()

        hook = json.loads(file.read_text())["hooks"]["PreToolUse"][0]["hooks"][0]
        self.assertEqual(hook["timeout"], 60)
        self.assertIn("Codex scans nothing until you trust", result.stdout)

    def test_the_timeout_leaves_room_for_a_cold_start(self) -> None:
        """The host must not stop the hook before the hook can say what happened."""
        script = (HOOKS_DIR / "hook" / "check.sh").read_text()
        start_wait = re.search(r"PII_START_WAIT_SECONDS:-(\d+)", script)
        request = re.search(r"^request_timeout_seconds=(\d+)", script, re.MULTILINE)
        assert start_wait and request
        self.add_agent("claude")
        self.run_installer("--no-codex")

        hook = self.entries(self.settings(), "PreToolUse")[0]["hooks"][0]
        self.assertGreaterEqual(
            hook["timeout"], int(start_wait[1]) + int(request[1]) + 10
        )

    def with_shared_groups(self, *groups: dict) -> dict:
        """Install, put these PreToolUse groups in place, install twice more."""
        self.add_agent("claude")
        self.run_installer("--no-codex")
        file = self.home / ".claude" / "settings.json"
        document = self.settings()
        self.ours = document["hooks"]["PreToolUse"][0]["hooks"][0]
        for group in groups:
            group["hooks"] = [
                {**self.ours, "timeout": 55} if hook == "ours" else hook
                for hook in group["hooks"]
            ]
        document["hooks"]["PreToolUse"] = list(groups)
        file.write_text(json.dumps(document))
        self.run_installer("--no-codex")
        once = self.settings()
        self.run_installer("--no-codex")
        self.assertEqual(self.settings(), once)
        return once

    def test_an_upgrade_keeps_the_other_hooks_of_a_shared_group(self) -> None:
        """A matcher the installer does not own stays, and only our hook moves out."""
        audit = {"type": "command", "command": "existing-audit", "timeout": 9}
        prompt = {"type": "prompt", "prompt": "Is this call safe?"}
        document = self.with_shared_groups(
            {"matcher": "Bash", "note": "mine", "hooks": [audit, "ours", prompt]}
        )

        shared, moved = self.entries(document, "PreToolUse")
        self.assertEqual(
            shared, {"matcher": "Bash", "note": "mine", "hooks": [audit, prompt]}
        )
        self.assertEqual(moved["hooks"], [{**self.ours, "timeout": 55}])
        self.assertIn("WebFetch", moved["matcher"])

    def test_an_upgrade_edits_our_hook_in_place_under_the_same_matcher(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex")
        matcher = self.entries(self.settings(), "PreToolUse")[0]["matcher"]
        audit = {"type": "command", "command": "existing-audit"}
        document = self.with_shared_groups(
            {"matcher": matcher, "hooks": [audit, "ours", "ours"]}
        )

        self.assertEqual(
            self.entries(document, "PreToolUse"),
            [{"matcher": matcher, "hooks": [audit, {**self.ours, "timeout": 55}]}],
        )

    def test_a_duplicate_group_loses_only_our_hook(self) -> None:
        audit = {"type": "command", "command": "existing-audit"}
        document = self.with_shared_groups(
            {"matcher": "Bash", "note": "mine", "hooks": ["ours"]},
            {"matcher": "Read", "hooks": ["ours", audit]},
            {"matcher": "Edit", "hooks": ["ours"]},
        )

        first, second = self.entries(document, "PreToolUse")
        self.assertEqual(first["hooks"], [{**self.ours, "timeout": 55}])
        self.assertEqual(first["note"], "mine")
        self.assertEqual(second, {"matcher": "Read", "hooks": [audit]})

    def test_a_group_without_a_command_does_not_stop_the_installer(self) -> None:
        prompt = {"matcher": "Bash", "hooks": [{"type": "prompt", "prompt": "Safe?"}]}
        empty = {"matcher": "Read", "hooks": []}
        document = self.with_shared_groups(prompt, empty)

        kept = self.entries(document, "PreToolUse")
        self.assertEqual(kept[:2], [prompt, empty])
        self.assertEqual(len(kept), 3)

    def test_a_new_matcher_replaces_the_existing_entry(self) -> None:
        """The documented upgrade path: an existing install picks up a matcher change."""
        self.add_agent("claude")
        self.run_installer("--no-codex")

        stale = self.home / ".claude" / "settings.json"
        document = json.loads(stale.read_text())
        document["hooks"]["PostToolUse"][0]["matcher"] = "old-matcher"
        stale.write_text(json.dumps(document))

        self.run_installer("--no-codex")

        self.assertEqual(len(self.entries(self.settings(), "PostToolUse")), 1)
        self.assertNotEqual(
            self.entries(self.settings(), "PostToolUse")[0]["matcher"], "old-matcher"
        )


class RefusalTests(InstallerHarness):
    """Everything the installer refuses, and what it leaves behind when it does."""

    def test_no_agent_is_refused(self) -> None:
        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 1)
        self.assertIn("Neither ~/.claude/ nor ~/.codex/ found", result.stderr)

    def test_a_refusal_writes_nothing(self) -> None:
        """A refusal that leaves half an install behind is worse than no installer.

        The agent check used to run after mkdir of ~/.claude/hooks, which created
        the very directory the check looked for, so on a machine with no agent the
        installer wired hooks anyway and reported success.
        """
        result = self.run_installer("--no-codex")

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            self.files_under_home(), set(), "a refused install wrote files"
        )

    def test_an_invalid_server_mode_is_refused_before_writing(self) -> None:
        self.add_agent("claude")
        result = self.run_installer(
            "--no-codex", extra_env={"PII_SERVER_MODE": "bogus"}
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn("PII_SERVER_MODE must be", result.stderr)
        self.assertEqual(self.files_under_home(), set())

    def test_an_invalid_action_mode_is_refused_before_writing(self) -> None:
        self.add_agent("claude")
        result = self.run_installer(
            "--no-codex", extra_env={"PII_ACTION_MODE": "Block"}
        )

        self.assertEqual(result.returncode, 1)
        self.assertIn("PII_ACTION_MODE must be", result.stderr)
        self.assertEqual(self.files_under_home(), set())

    def test_an_unknown_argument_is_refused(self) -> None:
        self.add_agent("claude")
        result = self.run_installer("--no-codex", "--not-a-flag")

        self.assertEqual(result.returncode, 1)
        self.assertIn("unknown arg", result.stderr)
        self.assertEqual(self.files_under_home(), set())

    def test_no_terminal_and_no_yes_is_refused_before_writing(self) -> None:
        """The risk prompt cannot ask without a terminal, so it must not proceed."""
        self.add_agent("claude")
        result = self.run_installer("--no-codex", confirm=True)

        self.assertEqual(result.returncode, 1)
        self.assertIn("WARNING: this installer downloads code", result.stderr)
        self.assertIn("re-run with -y", result.stderr)
        self.assertEqual(self.files_under_home(), set())

    def test_no_terminal_and_no_yes_is_refused_when_piped(self) -> None:
        self.add_agent("claude")
        result = self.run_installer("--no-codex", confirm=True, piped=True)

        self.assertEqual(result.returncode, 1)
        self.assertIn("re-run with -y", result.stderr)
        self.assertEqual(self.files_under_home(), set())

    def test_a_missing_tool_is_refused(self) -> None:
        """need_cmd runs before anything is written, so this refusal is also clean."""
        self.add_agent("claude")
        # Drop every PATH entry that holds jq, whatever it is on this machine.
        stripped = os.pathsep.join(
            part
            for part in os.environ.get("PATH", "").split(os.pathsep)
            if part and not (Path(part) / "jq").exists()
        )
        result = self.run_installer("--no-codex", extra_env={"PATH": stripped})

        self.assertEqual(result.returncode, 1)
        self.assertIn("is required but not on PATH", result.stderr)
        self.assertEqual(self.files_under_home(), set())


class RiskPromptTests(InstallerHarness):
    """The answer typed at the risk prompt decides whether anything is written."""

    def test_answering_no_aborts_before_writing(self) -> None:
        self.add_agent("claude")
        result = self.run_installer("--no-codex", terminal_input="n\n")

        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("Proceed? [Y/n]", result.stdout)
        self.assertIn("install.sh: aborted", result.stdout)
        self.assertEqual(self.files_under_home(), set())

    def test_pressing_enter_installs(self) -> None:
        """Yes is the default, so an empty answer proceeds."""
        self.add_agent("claude")
        result = self.run_installer("--no-codex", terminal_input="\n")

        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Proceed? [Y/n]", result.stdout)
        self.assertTrue((self.home / ".claude/hooks/pii/check.sh").exists())


class PilotTests(InstallerHarness):
    """The pilot run, which is the part that starts a process.

    The pilot exists so the first agent turn does not pay a cold model load. Only
    /health and one POST matter to it, so a stand-in server answers both in
    milliseconds: no model is resolved, downloaded, or loaded, and every server
    this class starts is reaped.
    """

    SPAN_RESPONSE = json.dumps(
        {
            "spans": [
                {
                    "start": 0,
                    "end": 16,
                    "label": "private_email",
                    "text": "pilot@example.com",
                }
            ],
            "processing_ms": 1.0,
        }
    )

    def start_fake(
        self,
        port: int,
        mode: str = "rules",
        response: str | None = None,
        relative: bool = False,
    ) -> subprocess.Popen:
        """Start the stand-in. `relative` runs it by its bare name from its own
        directory, as a server started by hand from the hooks directory runs."""
        environment = os.environ.copy()
        if response is not None:
            environment["FAKE_PII_RESPONSE"] = response
        script = FAKE_SERVER.name if relative else str(FAKE_SERVER)
        server = subprocess.Popen(
            [sys.executable, script, "--port", str(port), "--mode", mode],
            cwd=FAKE_SERVER.parent,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Terminate AND wait: terminating alone leaves the process alive long enough
        # to be garbage collected still running, which surfaces as a ResourceWarning
        # and can outlive the test process.
        self.addCleanup(self.stop, server)
        self.addCleanup(self.reap, port)
        for _ in range(200):
            probe = subprocess.run(
                ["curl", "-sSf", "--max-time", "1", f"http://127.0.0.1:{port}/health"],
                capture_output=True,
                check=False,
            )
            if probe.returncode == 0:
                return server
            time.sleep(0.05)
        self.fail("the stand-in server never became healthy")

    @staticmethod
    def stop(server: subprocess.Popen) -> None:
        if server.poll() is not None:
            return
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)

    def install_over(self, port: int, *args: str, mode: str = "rules"):
        return self.run_installer(
            "--no-codex",
            *args,
            pilot="--no-pilot" not in args,
            source=self.fake_source(),
            extra_env={
                "PII_PORT": str(port),
                "PII_SERVER_MODE": mode,
                "FAKE_PII_RESPONSE": self.SPAN_RESPONSE,
            },
        )

    def health_mode(self, port: int) -> str:
        probe = subprocess.run(
            ["curl", "-sSf", "--max-time", "1", f"http://127.0.0.1:{port}/health"],
            text=True,
            capture_output=True,
            check=False,
        )
        return json.loads(probe.stdout)["mode"] if probe.returncode == 0 else ""

    def private_pilot(self, *, public_directory: bool = False):
        self.add_agent("claude")
        runtime = tempfile.TemporaryDirectory(prefix="pii-pilot-", dir="/tmp")
        self.addCleanup(runtime.cleanup)
        temp = Path(runtime.name).resolve()
        socket_path = temp / f"agent-seatbelt-{os.geteuid()}" / "pii.sock"
        if public_directory:
            socket_path.parent.mkdir()
            socket_path.parent.chmod(0o755)
        pid_file = temp / "server.pid"
        self.addCleanup(stop_socket_fixture, pid_file, socket_path)
        result = self.run_installer(
            "--no-codex",
            pilot=True,
            source=self.fake_source(),
            extra_env={
                "TMPDIR": str(temp),
                "PII_PORT": "",
                "PII_SOCKET": str(socket_path),
                "PII_SERVER_MODE": "rules",
                "FAKE_PII_RESPONSE": self.SPAN_RESPONSE,
                "FAKE_PII_PID_FILE": str(pid_file),
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result, socket_path

    def test_pilot_starts_a_private_detector_by_default(self) -> None:
        result, socket_path = self.private_pilot()

        self.assertIn("rules server warm, smoke test flagged 1 span(s)", result.stdout)
        self.assertEqual(socket_path.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(socket_path.stat().st_mode & 0o777, 0o600)

    def test_a_client_that_looks_for_the_old_socket_is_declined(self) -> None:
        self.add_agent("claude")
        (self.release / "pii-hook-linux-x86_64").write_text(
            RUNNABLE_CLIENT.replace("unix-v2", "unix-v1")
        )

        result = self.run_installer("--no-codex")

        self.assertIn("Could not install the native hook command", result.stderr)
        self.assertFalse((self.installed_dir() / CLIENT_FILE).exists())

    def test_the_default_install_finds_servers_in_every_temp_folder(self) -> None:
        """v1.2.0 put one server in each temp folder. Runs the finder alone, on a made-up
        process list, so no real server is touched."""
        text = INSTALL.read_text()
        finder = text[text.index("server_pids() {") :]
        finder = finder[: finder.index("\n}\n") + 3]
        uid = os.geteuid()
        listing = "\n".join(
            (
                f"{uid} 11 python /h/pii/server.py --mode tagger --socket /tmp/agent-seatbelt-{uid}/pii.sock",
                f"{uid} 12 python /h/pii/server.py --mode tagger --socket /var/T//agent-seatbelt-{uid}/pii.sock",
                f"{uid} 13 python /h/pii/server.py --mode tagger --socket /tmp/chosen/pii.sock",
                f"{uid + 1} 14 python /h/pii/server.py --mode tagger --socket /tmp/agent-seatbelt-{uid}/pii.sock",
                f"{uid} 15 vim /h/notes --socket /tmp/agent-seatbelt-{uid}/pii.sock",
            )
        )
        for chosen, expected in (("", ["11", "12"]), ("/tmp/chosen/pii.sock", ["13"])):
            found = subprocess.run(
                [
                    BASH,
                    "-c",
                    f'ps() {{ printf "%s\\n" "$LISTING"; }}\n{finder}\nserver_pids',
                ],
                env={
                    **os.environ,
                    "LISTING": listing,
                    "PORT": "",
                    "PII_SOCKET": chosen,
                    "SOCKET": chosen or f"/tmp/agent-seatbelt-{uid}/pii.sock",
                },
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(found.stdout.split(), expected, chosen or "default")

    def test_pilot_declines_a_shared_runtime_directory(self) -> None:
        result, socket_path = self.private_pilot(public_directory=True)

        self.assertIn("the detector runtime directory is not owner-only", result.stderr)
        self.assertFalse(socket_path.exists())

    def test_pilot_restarts_a_running_server(self) -> None:
        """A running server keeps the code it started with, so it must stop."""
        self.add_agent("claude")
        port = free_port()
        old = self.start_fake(port, mode="rules")

        result = self.install_over(port)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"stopping the running server on 127.0.0.1:{port}", result.stdout)
        self.assertIsNotNone(old.wait(timeout=5), "the old server is still running")
        self.assertIn("server warm, smoke test flagged 1 span(s)", result.stdout)
        self.assertEqual(self.health_mode(port), "rules")

    def test_pilot_replaces_a_server_in_another_mode(self) -> None:
        self.add_agent("claude")
        port = free_port()
        old = self.start_fake(port, mode="redact")

        result = self.install_over(port, mode="rules")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(old.wait(timeout=5), "the old server is still running")
        self.assertEqual(self.health_mode(port), "rules")

    def test_a_server_started_by_a_relative_path_is_stopped(self) -> None:
        self.add_agent("claude")
        port = free_port()
        old = self.start_fake(port, relative=True)

        result = self.install_over(port, "--no-pilot")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(old.wait(timeout=5), "the old server is still running")

    def test_no_pilot_still_stops_the_running_server(self) -> None:
        """The next hook call then starts a server on the new code."""
        self.add_agent("claude")
        port = free_port()
        old = self.start_fake(port)

        result = self.install_over(port, "--no-pilot")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(old.wait(timeout=5), "the old server is still running")
        self.assertEqual(self.health_mode(port), "", "a server still answers")

    def test_a_server_from_the_pii_folder_is_stopped(self) -> None:
        """The folder layout shows pii/server.py, not pii-server.py, in the command."""
        self.add_agent("claude")
        port = free_port()
        folder = self.home / "elsewhere" / "pii"
        folder.mkdir(parents=True)
        (folder / "server.py").symlink_to(FAKE_SERVER)
        old = subprocess.Popen(
            [sys.executable, str(folder / "server.py"), "--port", str(port)]
            + ["--mode", "rules"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self.stop, old)
        for _ in range(200):
            if self.health_mode(port):
                break
            time.sleep(0.05)

        result = self.install_over(port, "--no-pilot")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("stopping the running server", result.stdout)
        old.wait(5)

    def test_a_server_on_another_port_is_left_alone(self) -> None:
        self.add_agent("claude")
        other = self.start_fake(free_port())

        result = self.install_over(free_port(), "--no-pilot")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(other.poll(), "the server on the other port was stopped")

    def test_a_server_the_installer_cannot_find_is_reported(self) -> None:
        """Something else answers on the port. It is named, not killed."""
        self.add_agent("claude")
        port = free_port()
        other = self.home / "detector.py"
        shutil.copy2(FAKE_SERVER, other)
        shutil.copy2(HOOKS_DIR / "server" / "answer.py", self.home / "answer.py")
        server = subprocess.Popen(
            [sys.executable, str(other), "--port", str(port), "--mode", "rules"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self.stop, server)
        for _ in range(200):
            if self.health_mode(port):
                break
            time.sleep(0.05)

        result = self.install_over(port)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("a server the installer cannot find still answers", result.stderr)
        self.assertIsNone(
            server.poll(), "the installer stopped a server it cannot name"
        )

    def test_a_server_that_will_not_stop_is_reported(self) -> None:
        """The wait is 20 tries at half a second, so a stub stands in for sleep."""
        self.add_agent("claude")
        port = free_port()
        stubborn = self.home / "stubborn_pii-server.py"
        stubborn.write_text(
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "time.sleep(60)\n"
        )
        server = subprocess.Popen(
            [sys.executable, str(stubborn), "--port", str(port), "--mode", "rules"]
        )
        self.addCleanup(server.wait, 5)
        self.addCleanup(server.kill)
        # Let the interpreter install the handler before the installer signals it.
        time.sleep(0.5)
        stub_dir = self.home / "stubs"
        stub_dir.mkdir()
        (stub_dir / "sleep").write_text("#!/bin/sh\nexit 0\n")
        (stub_dir / "sleep").chmod(0o755)

        result = self.run_installer(
            "--no-codex",
            pilot=True,
            source=self.fake_source(),
            extra_env={
                "PII_PORT": str(port),
                "PII_SERVER_MODE": "rules",
                "PATH": f"{stub_dir}{os.pathsep}{os.environ['PATH']}",
            },
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"server pid {server.pid} did not stop", result.stderr)
        self.assertNotIn("server warm", result.stdout)
        self.assertIsNone(server.poll())

    def test_pilot_starts_a_cold_server_and_smoke_tests_it(self) -> None:
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)

        result = self.run_installer(
            "--no-codex",
            pilot=True,
            source=self.fake_source(),
            extra_env={
                "PII_PORT": str(port),
                "PII_SERVER_MODE": "rules",
                "FAKE_PII_RESPONSE": self.SPAN_RESPONSE,
            },
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("server warm, smoke test flagged 1 span(s)", result.stdout)
        self.assertIn("Model is warm", result.stdout)

    def start_lock(self, port: int) -> Path:
        """The lock check.sh takes for this port, under a TMPDIR of the test's own."""
        return self.home / "tmp" / f"pii-server.{os.geteuid()}.{port}.starting"

    def install_cold(self, port: int, *, sleep_stub: bool = False):
        (self.home / "tmp").mkdir(exist_ok=True)
        environment = {
            "PII_PORT": str(port),
            "PII_SERVER_MODE": "rules",
            "FAKE_PII_RESPONSE": self.SPAN_RESPONSE,
            "TMPDIR": str(self.home / "tmp"),
        }
        if sleep_stub:
            stub_dir = self.home / "stubs"
            stub_dir.mkdir()
            (stub_dir / "sleep").write_text("#!/bin/sh\nexit 0\n")
            (stub_dir / "sleep").chmod(0o755)
            environment["PATH"] = f"{stub_dir}{os.pathsep}{os.environ['PATH']}"
        return self.run_installer(
            "--no-codex", pilot=True, source=self.fake_source(), extra_env=environment
        )

    def test_pilot_releases_the_start_lock_it_took(self) -> None:
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)

        result = self.install_cold(port)

        self.assertIn("server warm", result.stdout)
        self.assertFalse(self.start_lock(port).exists())

    def test_pilot_leaves_the_start_to_a_hook_that_holds_the_lock(self) -> None:
        """A hook that fired during the install starts the server; a second start
        would only lose the port to the first."""
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)
        lock = self.start_lock(port)
        lock.mkdir(parents=True)

        result = self.install_cold(port, sleep_stub=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("a hook is already starting the server", result.stdout)
        self.assertNotIn("starting the rules server", result.stdout)
        self.assertEqual(self.health_mode(port), "")
        self.assertTrue(lock.exists())

    def test_pilot_takes_over_a_start_lock_older_than_a_minute(self) -> None:
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)
        lock = self.start_lock(port)
        lock.mkdir(parents=True)
        stale = time.time() - 120
        os.utime(lock, (stale, stale))

        result = self.install_cold(port)

        self.assertIn("server warm", result.stdout)
        self.assertFalse(lock.exists())

    # Reports code older than the installed files on its first start only, as a server
    # that an old hook started before the pilot's would.
    OLDER_FIRST = """import os
import runpy
from pathlib import Path

from answer import code_version

marker = Path(os.environ["FAKE_FIRST_START_MARKER"])
if marker.exists():
    os.environ["FAKE_PII_HEALTH_VERSION"] = code_version(Path(__file__))
else:
    marker.write_text("started")
    os.environ["FAKE_PII_HEALTH_VERSION"] = "older-code"
runpy.run_path(os.environ["FAKE_SERVER_PATH"], run_name="__main__")
"""

    def install_with_server(self, port: int, server: Path, **environment: str):
        return self.run_installer(
            "--no-codex",
            pilot=True,
            source=self.fake_source(server_script=server),
            extra_env={
                "PII_PORT": str(port),
                "PII_SERVER_MODE": "rules",
                "FAKE_PII_RESPONSE": self.SPAN_RESPONSE,
                **environment,
            },
        )

    def test_pilot_replaces_a_server_that_runs_other_code(self) -> None:
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)
        server = self.home / "older_first.py"
        server.write_text(self.OLDER_FIRST)

        result = self.install_with_server(
            port,
            server,
            FAKE_FIRST_START_MARKER=str(self.home / "first-start"),
            FAKE_SERVER_PATH=str(FAKE_SERVER),
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("runs other code than these files", result.stderr)
        self.assertIn("server warm, smoke test flagged 1 span(s)", result.stdout)

    def test_pilot_reports_a_server_that_keeps_running_other_code(self) -> None:
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)

        result = self.install_with_server(
            port, FAKE_SERVER, FAKE_PII_HEALTH_VERSION="older-code"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr.count("runs other code than these files"), 2)
        self.assertIn("the next hook call starts the installed server", result.stderr)
        self.assertNotIn("server warm", result.stdout)

    def test_pilot_skips_the_version_check_without_shasum(self) -> None:
        """check.sh skips its own check then; the two agree on what they can see."""
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)
        stub_dir = self.home / "stubs"
        stub_dir.mkdir()
        (stub_dir / "shasum").write_text("#!/bin/sh\nexit 1\n")
        (stub_dir / "shasum").chmod(0o755)

        result = self.install_with_server(
            port,
            FAKE_SERVER,
            FAKE_PII_HEALTH_VERSION="older-code",
            PATH=f"{stub_dir}{os.pathsep}{os.environ['PATH']}",
        )

        self.assertNotIn("runs other code", result.stderr)
        self.assertIn("server warm", result.stdout)

    # On its first SIGTERM it hands the port to a copy of itself and exits, as a server
    # replaced by a hook between the installer's stop and its pilot would look.
    HANDS_OVER = """import importlib.util
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from answer import code_version

os.environ["FAKE_PII_HEALTH_VERSION"] = code_version(Path(__file__))
spec = importlib.util.spec_from_file_location("fake", os.environ["FAKE_SERVER_PATH"])
fake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake)
bound = []
original_bind = fake.NoLookupHTTPServer.server_bind


def recording_bind(server):
    bound.append(server)
    original_bind(server)


def hand_over(*_):
    marker = Path(os.environ["FAKE_REPLACED_MARKER"])
    if marker.exists():
        os._exit(0)
    marker.write_text("replaced")
    bound[0].socket.close()
    subprocess.Popen([sys.executable, *sys.argv], start_new_session=True)
    port = sys.argv[sys.argv.index("--port") + 1]
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            break
        except OSError:
            time.sleep(0.05)
    os._exit(0)


fake.NoLookupHTTPServer.server_bind = recording_bind
signal.signal(signal.SIGTERM, hand_over)
sys.exit(fake.main())
"""

    def test_pilot_checks_a_server_a_hook_started_after_the_stop(self) -> None:
        """An older session's hook runs the new files once the stop frees the port."""
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)
        wrapper = self.home / "hands_over.py"
        wrapper.write_text(self.HANDS_OVER)
        environment = {
            "FAKE_REPLACED_MARKER": str(self.home / "replaced"),
            "FAKE_SERVER_PATH": str(FAKE_SERVER),
        }
        # The first install's pilot starts the wrapper from the installed folder.
        first = self.install_with_server(port, wrapper, **environment)
        self.assertIn("server warm", first.stdout)

        result = self.install_with_server(port, wrapper, **environment)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"stopping the running server on 127.0.0.1:{port}", result.stdout)
        self.assertNotIn("did not stop", result.stderr)
        self.assertIn("a hook already started the server; checking it", result.stdout)
        self.assertIn("server warm, smoke test flagged 1 span(s)", result.stdout)

    def test_pilot_starts_a_cold_server_with_uv_for_a_model_mode(self) -> None:
        """The non-rules branch resolves dependencies through uv before starting."""
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)
        record = self.home / "uv-args.json"
        self.write_fake_uv(record)

        result = self.run_installer(
            "--no-codex",
            pilot=True,
            source=self.fake_source(),
            extra_env={
                "PII_PORT": str(port),
                "PII_SERVER_MODE": "redact",
                "FAKE_PII_RESPONSE": self.SPAN_RESPONSE,
                "FAKE_UV_RECORD": str(record),
            },
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("resolving deps + loading the redact model", result.stdout)
        self.assertIn("server warm, smoke test flagged 1 span(s)", result.stdout)
        calls = json.loads(record.read_text())
        self.assertEqual(len(calls), 2, calls)
        venv = calls[0]
        self.assertEqual(venv[:3], ["venv", "--python", ">=3.11,<3.14"])
        install = calls[1]
        self.assertEqual(install[:2], ["pip", "install"])
        python = install[install.index("--python") + 1]
        self.assertEqual(python, str(Path(venv[-1]) / "bin" / "python"))
        self.assertEqual(
            Path(install[install.index("-r") + 1]).name, "requirements-redact.txt"
        )

    def test_pilot_reports_a_server_that_flagged_nothing(self) -> None:
        """A server that answers but finds nothing is a misconfiguration, not a pass."""
        self.add_agent("claude")
        port = free_port()
        self.addCleanup(self.reap, port)

        result = self.run_installer(
            "--no-codex",
            pilot=True,
            source=self.fake_source(),
            extra_env={
                "PII_PORT": str(port),
                "PII_SERVER_MODE": "rules",
                "FAKE_PII_RESPONSE": '{"spans": [], "processing_ms": 1}',
            },
        )

        self.assertIn("smoke test flagged nothing", result.stderr)
        self.assertIn("First matching prompt may be slow", result.stdout)

    def test_pilot_gives_up_when_the_server_never_answers(self) -> None:
        """The poll is 120 tries at half a second, so this test stands in for sleep.

        What is under test is the loop's logic, which is that a server that never
        answers is reported and the install continues rather than failing.
        """
        self.add_agent("claude")
        dead = self.home / "dead_server.py"
        dead.write_text("import sys\nsys.exit(0)\n")

        stub_dir = self.home / "stubs"
        stub_dir.mkdir()
        stub = stub_dir / "sleep"
        stub.write_text("#!/bin/sh\nexit 0\n")
        stub.chmod(0o755)

        result = self.run_installer(
            "--no-codex",
            pilot=True,
            source=self.fake_source(server_script=dead),
            extra_env={
                "PII_SERVER_MODE": "rules",
                "PATH": f"{stub_dir}{os.pathsep}{os.environ['PATH']}",
            },
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("server not up after ~60s", result.stderr)
        self.assertIn("First matching prompt may be slow", result.stdout)


class SideEffectTests(InstallerHarness):
    """What the installer writes, and what it must not."""

    def test_it_writes_only_inside_the_home_it_was_given(self) -> None:
        self.add_agent("claude")
        self.run_installer("--no-codex")

        self.assertEqual(
            self.files_under_home(),
            {
                ".claude/settings.json",
                *{f".claude/hooks/pii/{name}" for name in HOOK_FILES},
                f".claude/hooks/pii/{NATIVE_FILE}",
            },
        )

    def test_the_real_agent_configuration_is_untouched(self) -> None:
        """A tripwire for a future hardcoded path.

        The installer must reach the real ~/.claude only when HOME points at it.
        This runs it with a temporary HOME and checks the real file's bytes.
        """
        real_settings = Path(os.environ["HOME"]) / ".claude" / "settings.json"
        if not real_settings.is_file():
            self.skipTest("this machine has no real ~/.claude/settings.json to protect")
        before = digest(real_settings)

        self.add_agent("claude")
        self.run_installer("--no-codex")

        self.assertEqual(
            digest(real_settings), before, "the real settings.json changed"
        )

    def test_no_server_is_started(self) -> None:
        self.add_agent("claude")
        port = free_port()
        self.run_installer("--no-codex", extra_env={"PII_PORT": str(port)})

        self.assertEqual(
            started_servers(port), [], "the installer left a server running"
        )

    def test_rules_mode_installs_without_a_model_toolchain(self) -> None:
        """Rules mode is the one path that must work with no uv and no accelerator."""
        self.add_agent("claude")
        result = self.run_installer(
            "--no-codex", extra_env={"PII_SERVER_MODE": "rules"}
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.commands(self.settings(), "UserPromptSubmit")), 1)


class HelpTests(InstallerHarness):
    """--help is the one path that must work before anything is written."""

    def test_help_prints_the_header_and_writes_nothing(self) -> None:
        self.add_agent("claude")
        result = self.run_installer("--help")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Installs hooks-pii", result.stdout)
        self.assertEqual(self.files_under_home(), set())

    def test_help_works_when_piped(self) -> None:
        """Piped from curl, `$0` is "bash", so there is no file to dump the header from.

        This path printed a sed error instead of usage.
        """
        self.add_agent("claude")
        result = self.run_installer("--help", piped=True)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Usage: install.sh", result.stdout)
        self.assertEqual(self.files_under_home(), set())


if __name__ == "__main__":
    unittest.main()
