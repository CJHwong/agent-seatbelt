#!/usr/bin/env python3
"""Tests for run-server.sh, the one launcher both startup paths call.

The launcher decides two things that must not drift: rules mode runs on the
system python3, and every model mode resolves only its own requirements file
through uv. A stand-in python3 and uv record the command line, so the tests
need neither a model nor the network.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HOOKS_DIR = Path(__file__).resolve().parents[1]
LAUNCHER = HOOKS_DIR / "hook" / "run-server.sh"
SERVER_DIR = HOOKS_DIR / "server"


class LauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="pii-launcher-test.")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.server = self.root / "server.py"
        self.server.write_text("")
        self.record = self.root / "argv"
        self.environment = os.environ.copy()
        self.environment["PATH"] = (
            f"{self.bin}{os.pathsep}{self.environment.get('PATH', '')}"
        )
        self.environment["LAUNCHER_RECORD"] = str(self.record)
        self.environment.pop("PII_SERVER_SCRIPT", None)

    def fake_command(self, name: str) -> Path:
        path = self.bin / name
        path.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$LAUNCHER_RECORD"\n')
        path.chmod(0o755)
        return path

    def run_launcher(
        self, *args: str, launcher: Path = LAUNCHER, **environment: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(launcher), *args],
            env={**self.environment, **environment},
            text=True,
            capture_output=True,
            check=False,
        )

    def recorded(self) -> list[str]:
        return self.record.read_text().splitlines()

    def installed_layout(self, *requirements: str) -> Path:
        """A copy laid out as an install: server.py and requirements beside it.

        The copy keeps `/hooks-pii/hook/` in its path so coverage.sh attributes
        the lines it runs to the launcher in the checkout.
        """
        installed = self.root / "hooks-pii" / "hook"
        installed.mkdir(parents=True)
        launcher = installed / "run-server.sh"
        launcher.write_text(LAUNCHER.read_text())
        (installed / "server.py").write_text("")
        for mode in requirements:
            (installed / f"requirements-{mode}.txt").write_text("")
        return launcher

    def test_no_mode_prints_usage(self) -> None:
        result = self.run_launcher()

        self.assertEqual(result.returncode, 2)
        self.assertIn("usage: run-server.sh", result.stderr)

    def test_rules_mode_runs_the_system_python3(self) -> None:
        self.fake_command("python3")

        result = self.run_launcher("rules", str(self.server), "--port", "9123")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.recorded(),
            [str(self.server), "--mode", "rules", "--port", "9123"],
        )

    def test_each_model_mode_resolves_only_its_own_requirements(self) -> None:
        self.fake_command("uv")

        for mode in ("tagger", "openai", "redact", "redact-torch"):
            with self.subTest(mode=mode):
                result = self.run_launcher(mode, str(self.server), "--port", "9123")

                self.assertEqual(result.returncode, 0, result.stderr)
                recorded = self.recorded()
                self.assertEqual(
                    recorded[:5],
                    [
                        "run",
                        "--no-project",
                        "--python",
                        ">=3.11,<3.14",
                        "--with-requirements",
                    ],
                )
                self.assertEqual(
                    Path(recorded[5]).resolve(),
                    (SERVER_DIR / f"requirements-{mode}.txt").resolve(),
                )
                self.assertEqual(
                    recorded[6:],
                    [str(self.server), "--mode", mode, "--port", "9123"],
                )

    def test_an_installed_launcher_uses_the_files_beside_it(self) -> None:
        self.fake_command("uv")
        launcher = self.installed_layout("tagger")

        result = self.run_launcher("tagger", "--port", "9123", launcher=launcher)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.recorded(),
            [
                "run",
                "--no-project",
                "--python",
                ">=3.11,<3.14",
                "--with-requirements",
                str(self.root / "hooks-pii" / "hook" / "requirements-tagger.txt"),
                str(self.root / "hooks-pii" / "hook" / "server.py"),
                "--mode",
                "tagger",
                "--port",
                "9123",
            ],
        )

    def test_the_environment_can_name_the_server_script(self) -> None:
        self.fake_command("uv")

        result = self.run_launcher(
            "tagger",
            "--port",
            "9123",
            PII_SERVER_SCRIPT="/custom/server.py",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.recorded()[6], "/custom/server.py")

    def test_a_missing_requirements_file_is_an_error(self) -> None:
        self.fake_command("uv")
        launcher = self.installed_layout()

        result = self.run_launcher("openai", "--port", "9123", launcher=launcher)

        self.assertEqual(result.returncode, 1)
        self.assertIn("requirements file not found", result.stderr)
        self.assertFalse(self.record.exists(), "uv ran without a requirements file")

    def test_an_unknown_mode_is_refused(self) -> None:
        result = self.run_launcher("bogus")

        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown mode 'bogus'", result.stderr)


if __name__ == "__main__":
    unittest.main()
